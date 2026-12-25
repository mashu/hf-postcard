//! postcard-train: trains the network that decodes SSTV cards.
//!
//!     postcard-train cards --photos DIR --out DIR [--count 2000] [--seed 1]
//!                          [--noise DIR] [--renew yes]
//!     postcard-train train --data DIR --val DIR --out postcard.net
//!                          [--from postcard.net] [--ears 32,8] [--widths 32,56,96,128] [--fine 32]
//!                          [--steps 60000] [--minutes 0] [--batch 16] [--rate 0.0008]
//!                          [--every 1000] [--readers N] [--device cpu|cuda|wgpu]
//!     postcard-train score --net postcard.net --val DIR
//!
//! `cards` takes photographs, writes on them as operators do, sends them over
//! made-up HF paths and receives them with Postcard's own receiver. With
//! `--noise` half of them get the noise of a real band, from recordings (WAV)
//! with no picture on them. With `--renew yes` it goes on replacing cards until
//! it is stopped, so that a long training does not learn them by heart.
//!
//! The network kept is the one that did best on the held-out cards; make those
//! with photographs that are not in the training set. `score` runs the very code
//! that the page runs. `train.sh` does all of it.

mod cards;
mod file;
mod net;

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};
use net::{Heard, Net, PLANES, Weights, Widths};
use postcard_core::hear::EARS;
use postcard_core::mend::scaled;
use postcard_core::{Evidence, Mender};

const W: usize = 320;
const H: usize = 256;
/// Bytes in a card's file.
const SIZE: usize = (12 + 3 * EARS) * W * H + 4;

pub struct Rng(pub u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// From nought up to one.
    pub fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn between(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.unit() }
    pub fn normal(&mut self) -> f64 { (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos() }
    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T { &from[self.below(from.len())] }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n.max(1) as u64) as usize }
}

fn cores() -> usize { std::thread::available_parallelism().map_or(1, usize::from) }

/// The cards in a folder.
fn cards(dir: &str) -> Result<Vec<PathBuf>, String> {
    let found = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?.flatten();
    let mut paths: Vec<PathBuf> = found.filter(|f| f.metadata().is_ok_and(|m| m.len() == SIZE as u64)).map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "card")).collect();
    paths.sort();
    if paths.is_empty() { return Err(format!("no cards in {dir}: make some with `postcard-train cards`")); }
    Ok(paths)
}

/// Pieces of cards, as numbers.
#[derive(Default)]
struct Pieces { count: usize, h: usize, w: usize, sent: Vec<f32>, pictures: Vec<f32>, sound: Vec<f32>, dot: Vec<f32> }
impl Pieces {
    fn new(h: usize, w: usize) -> Self { Self { h, w, ..Self::default() } }
    /// Reads no more of the card than it needs: they are too large to keep all of them at hand.
    fn add(&mut self, path: &Path, top: usize, left: usize) -> std::io::Result<()> {
        let (file, h, w) = (File::open(path)?, self.h, self.w);
        let mut bytes = vec![0u8; h * 3 * EARS * W];
        for plane in 0..12 {
            let some = &mut bytes[..h * W];
            file.read_exact_at(some, ((plane * H + top) * W) as u64)?;
            let into = if plane < 3 { &mut self.sent } else { &mut self.pictures };
            for row in some.chunks_exact(W) { into.extend(row[left..left + w].iter().map(|&v| f32::from(v) / 127.5 - 1.0)); }
        }
        file.read_exact_at(&mut bytes, (12 * W * H + top * 3 * EARS * W) as u64)?;
        for ear in 0..3 * EARS {
            for row in bytes.chunks_exact(3 * EARS * W) { self.sound.extend(row[ear * W + left..][..w].iter().map(|&v| scaled(ear % EARS, v))); }
        }
        let mut dot = [0; 4];
        file.read_exact_at(&mut dot, SIZE as u64 - 4)?;
        self.dot.push(f32::from_le_bytes(dot));
        self.count += 1;
        Ok(())
    }
    /// What the network takes, and what was sent.
    fn put(self, device: &Device) -> (Heard, Tensor<4>) {
        let Self { count: n, h, w, .. } = self;
        let heard = Heard {
            sound: Tensor::from_data(TensorData::new(self.sound, [3 * n, EARS, h, w]), device),
            pictures: Tensor::from_data(TensorData::new(self.pictures, [n, PLANES, h, w]), device),
            dot: Tensor::from_data(TensorData::new(self.dot, [n]), device),
        };
        (heard, Tensor::from_data(TensorData::new(self.sent, [n, 3, h, w]), device))
    }
}

/// Threads that keep batches ready, so that the graphics card need not wait.
/// Cards that have come since, or have been replaced, are found as they go.
fn read_ahead(dir: &str, size: usize, readers: usize, seed: u64) -> Receiver<Pieces> {
    let (give, take) = sync_channel(2 * readers);
    for reader in 0..readers {
        let (give, dir, mut rng) = (give.clone(), dir.to_string(), Rng(seed.wrapping_mul(1000).wrapping_add(reader as u64)));
        std::thread::spawn(move || {
            // Pieces of a quarter of a card: more kinds of damage in a batch.
            let (h, w) = (H / 2, W / 2);
            loop {
                let Ok(paths) = cards(&dir) else { return };
                for _ in 0..200 {
                    let mut pieces = Pieces::new(h, w);
                    while pieces.count < size {
                        let (path, top, left) = (rng.pick(&paths), 2 * rng.below((H - h) / 2 + 1), 2 * rng.below((W - w) / 2 + 1));
                        if let Err(e) = pieces.add(path, top, left) { eprintln!("{}: {e}", path.display()); return; }
                    }
                    if give.send(pieces).is_err() { return; }
                }
            }
        });
    }
    take
}

/// Mean closeness to what was sent, in dB: as received, as cleaned, and as the network decodes it.
fn score(net: &Net, held: &[PathBuf], device: &Device) -> Result<[f64; 3], String> {
    let db = |a: Tensor<4>, b: &Tensor<4>| { let e: f64 = f64::from((a - b.clone()).powi_scalar(2).mean().into_scalar::<f32>()); 10.0 * (4.0 / e.max(1e-9)).log10() };
    let mut sums = [0.0; 3];
    for path in held {
        let mut card = Pieces::new(H, W);
        card.add(path, 0, 0).map_err(|e| format!("{}: {e}", path.display()))?;
        let (heard, sent) = card.put(device);
        let (cleaned, received) = (heard.pictures.clone().narrow(1, 0, 3), heard.pictures.clone().narrow(1, 3, 3));
        for (sum, picture) in sums.iter_mut().zip([received, cleaned, net.forward(heard).clamp(-1.0, 1.0)]) { *sum += db(picture, &sent); }
    }
    Ok(sums.map(|s| s / held.len() as f64))
}

/// The same with the code that the page runs, card by card.
fn score_as_the_page(net: &Path, held: &[PathBuf]) -> Result<(), String> {
    let net = Mender::from_bytes(&std::fs::read(net).map_err(|e| format!("{}: {e}", net.display()))?).ok_or("not a network of Postcard's")?;
    let n = W * H;
    let one = |path: &PathBuf| -> std::io::Result<[f64; 3]> {
        let card = std::fs::read(path)?;
        let rgba = |p: usize| (0..n).flat_map(|i| [card[p * n + i], card[(p + 1) * n + i], card[(p + 2) * n + i], 255]).collect::<Vec<u8>>();
        let evidence = Evidence {
            trust: [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()),
            sound: card[12 * n..SIZE - 4].to_vec(),
            dot: f32::from_le_bytes([card[SIZE - 4], card[SIZE - 3], card[SIZE - 2], card[SIZE - 1]]),
        };
        let (sent, cleaned, received) = (rgba(0), rgba(3), rgba(6));
        let decoded = net.mend(&cleaned, &received, &evidence, W, H);
        Ok([received, cleaned, decoded].map(|picture| {
            let e: f64 = picture.iter().zip(&sent).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>() / (3 * n) as f64;
            10.0 * (65_025.0 / e.max(1e-5)).log10()
        }))
    };
    let share = held.len().div_ceil(cores());
    let mut all = std::thread::scope(|scope| {
        let parts: Vec<_> = held.chunks(share).map(|part| scope.spawn(move || part.iter().map(one).collect::<std::io::Result<Vec<_>>>())).collect();
        parts.into_iter().map(|p| p.join().map_err(|_| "a thread failed".to_string())?.map_err(|e| e.to_string())).collect::<Result<Vec<_>, String>>()
    })?.concat();
    println!("               cards  received  cleaned  network");
    let tell = |name: &str, some: &[[f64; 3]]| {
        if some.is_empty() { return; }
        let mean = |i: usize| some.iter().map(|s| s[i]).sum::<f64>() / some.len() as f64;
        println!("{name:14} {:5} {:9.2} {:8.2} {:8.2}  dB", some.len(), mean(0), mean(1), mean(2));
    };
    tell("all", &all);
    // By how well they arrived: weak ones and strong ones ask for different things.
    all.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let third = all.len().div_ceil(3);
    for (name, some) in ["the worst", "the middling", "the best"].iter().zip(all.chunks(third)) { tell(name, some); }
    println!("the network did better than the cleaned card on {} of {}", all.iter().filter(|s| s[2] > s[1]).count(), all.len());
    Ok(())
}

/// How far off, dot by dot and in the steps between neighbours, so that edges
/// and lettering count. Nothing here rewards detail that only looks likely.
fn loss(said: Tensor<4>, sent: Tensor<4>) -> Tensor<1> {
    let [_, _, h, w] = said.dims();
    let soft = |t: Tensor<4>| (t.powi_scalar(2) + 1e-4).sqrt().mean();
    let d = said - sent;
    let across = d.clone().narrow(3, 1, w - 1) - d.clone().narrow(3, 0, w - 1);
    let down = d.clone().narrow(2, 1, h - 1) - d.clone().narrow(2, 0, h - 1);
    soft(d) + (soft(across) + soft(down)) * 0.25
}

fn device(name: &str) -> Result<Device, String> {
    Ok(match name {
        "cpu" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(Default::default()),
        other => return Err(format!("no {other} in this build: add --features cuda or --features wgpu")),
    })
}

struct Args(HashMap<String, String>);
impl Args {
    fn text<'a>(&'a self, name: &str, other: &'a str) -> &'a str { self.0.get(name).map_or(other, String::as_str) }
    fn need(&self, name: &str) -> Result<&str, String> { self.0.get(name).map(String::as_str).ok_or(format!("--{name} is needed")) }
    fn list<const N: usize>(&self, name: &str, other: [usize; N]) -> Result<[usize; N], String> {
        let Some(given) = self.0.get(name) else { return Ok(other) };
        given.split(',').filter_map(|n| n.trim().parse().ok()).collect::<Vec<_>>().try_into().map_err(|_| format!("--{name} takes {N} numbers"))
    }
    fn number<T: std::str::FromStr>(&self, name: &str, other: T) -> Result<T, String> { self.0.get(name).map_or(Ok(other), |v| v.parse().map_err(|_| format!("--{name} {v} is not a number"))) }
}

fn train(args: &Args) -> Result<(), String> {
    let on = device(args.text("device", if cfg!(feature = "cuda") { "cuda" } else if cfg!(feature = "wgpu") { "wgpu" } else { "cpu" }))?.autodiff();
    let (steps, size, rate, every, minutes) = (args.number("steps", 60_000usize)?, args.number("batch", 16usize)?, args.number("rate", 8e-4f64)?, args.number("every", 1000usize)?, args.number("minutes", 0f64)?);
    let (out, data, seed) = (Path::new(args.need("out")?), args.need("data")?, args.number("seed", 1u64)?);
    let (count, held) = (cards(data)?.len(), cards(args.need("val")?)?);
    let new = Widths { ears: args.list("ears", [32, 8])?, net: args.list("widths", [32, 56, 96, 128])?, fine: args.number("fine", 32)? };
    let (widths, weights) = match args.0.get("from") {
        Some(path) => { let (widths, kept) = file::load(Path::new(path), new)?; (widths, Weights::Kept(kept.into_iter())) }
        None => (new, Weights::Fresh),
    };
    if widths.net[0] % 4 != 0 { return Err("the first of --widths must divide by 4".into()); }
    let mut net = Net::new(widths, weights, &on);
    println!("{} weights; {count} cards to learn from, {} held out", net.weights().iter().map(Vec::len).sum::<usize>(), held.len());
    let mut optimizer = AdamWConfig::new().with_weight_decay(1e-4).with_grad_clipping(Some(GradientClippingConfig::Norm(1.0))).init();
    let [received, cleaned, start] = score(&net.valid(), &held, &on.clone().inner())?;
    println!("held out: {received:.2} dB as received, {cleaned:.2} as cleaned, {start:.2} at the start");
    // At the start the network is the one given, or adds nothing to the cleaned card.
    let (mut best, began, mut losses) = (start, Instant::now(), Vec::new());
    let ahead = read_ahead(data, size, args.number("readers", cores() / 2)?.clamp(1, 16), seed);
    for step in 0..steps {
        let by_the_clock = || if minutes > 0.0 { began.elapsed().as_secs_f64() / 60.0 / minutes } else { 0.0 };
        let gone = (step as f64 / steps as f64).max(by_the_clock()).min(1.0);
        let (heard, sent) = ahead.recv().map_err(|_| format!("the cards in {data} can no longer be read"))?.put(&on);
        let off = loss(net.forward(heard), sent);
        // Asked only now and then: the answer has to be waited for.
        if step % 10 == 0 { losses.push(off.clone().into_scalar::<f32>()); }
        let grads = GradientsParams::from_grads(off.backward(), &net);
        let ease = ((step + 1) as f64 / 200.0).min(1.0) * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * gone).cos()));
        net = optimizer.step(rate * ease, net, grads);
        let over = step + 1 == steps || by_the_clock() >= 1.0;
        if (step + 1) % every == 0 || over {
            let [_, _, now] = score(&net.valid(), &held, &on.clone().inner())?;
            let better = now > best;
            if better { best = now; file::save(out, widths, &format!("{:+.2} dB over the cleaned card on {} held-out cards", now - cleaned, held.len()), &net.weights())?; }
            println!("step {:6}  {:5.1} min  loss {:.4}  held out {now:.2} dB ({:+.2}){}", step + 1, began.elapsed().as_secs_f64() / 60.0, losses.iter().sum::<f32>() / losses.len().max(1) as f32, now - cleaned, if better { "  saved" } else { "" });
            losses.clear();
        }
        if over { break; }
    }
    println!("best {best:.2} dB, {:+.2} over the cleaned card", best - cleaned);
    Ok(())
}

fn run() -> Result<(), String> {
    let mut words = std::env::args().skip(1);
    let what = words.next().unwrap_or_default();
    let mut args = HashMap::new();
    while let Some(name) = words.next() {
        let name = name.strip_prefix("--").ok_or(format!("{name}: a --name was expected"))?.to_string();
        args.insert(name.clone(), words.next().ok_or(format!("--{name} needs a value"))?);
    }
    let args = Args(args);
    match what.as_str() {
        "train" => train(&args),
        "cards" => cards::make(&cards::Order {
            photos: Path::new(args.need("photos")?),
            noise: args.0.get("noise").map(Path::new),
            out: Path::new(args.need("out")?),
            count: args.number("count", 2000)?,
            seed: args.number("seed", 1)?,
            renew: args.text("renew", "no") == "yes",
        }),
        "score" => score_as_the_page(Path::new(args.need("net")?), &cards(args.need("val")?)?),
        _ => Err("postcard-train cards|train|score: see src/main.rs for what they take".into()),
    }
}

fn main() {
    if let Err(why) = run() { eprintln!("{why}"); std::process::exit(1); }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The network in Burn, here, and the one the page runs, in the core.
    #[test]
    fn both_networks_are_the_same() {
        let on = Device::flex();
        let widths = Widths { ears: [10, 4], net: [8, 12, 16, 20], fine: 6 };
        let mut weights = Net::new(widths, Weights::Fresh, &on).weights();
        // The last layers of both kinds start at nought; here they must say something.
        let mut rng = Rng(3);
        for last in [weights.len() - 10, weights.len() - 2] {
            assert!(weights[last].iter().all(|w| *w == 0.0));
            weights[last].iter_mut().for_each(|w| *w = 0.1 * rng.normal() as f32);
        }
        let path = std::env::temp_dir().join("postcard-both.net");
        file::save(&path, widths, "a test", &weights).unwrap();
        let (read, kept) = file::load(&path, Widths { fine: 1, ..widths }).unwrap();
        assert_eq!(read, widths);
        let net = Net::new(widths, Weights::Kept(kept.into_iter()), &on);
        let mender = Mender::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let mut card: Vec<u8> = (0..SIZE - 4).map(|i| (40 + (i / 900) % 150 + rng.below(40)) as u8).collect();
        card.extend(0.43f32.to_le_bytes());
        let path = std::env::temp_dir().join("postcard-both.card");
        std::fs::write(&path, &card).unwrap();
        let n = W * H;
        let rgba = |from: usize| (0..n).flat_map(|i| [card[from * n + i], card[(from + 1) * n + i], card[(from + 2) * n + i], 255]).collect::<Vec<u8>>();
        let evidence = Evidence { trust: [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()), sound: card[12 * n..SIZE - 4].to_vec(), dot: 0.43 };
        let ours = mender.mend(&rgba(3), &rgba(6), &evidence, W, H);
        let mut whole = Pieces::new(H, W);
        whole.add(&path, 0, 0).unwrap();
        let theirs = net.forward(whole.put(&on).0).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let mut most = 0f32;
        for i in 0..n { for c in 0..3 { most = most.max((f32::from(ours[4 * i + c]) - ((theirs[c * n + i] + 1.0) * 127.5).clamp(0.0, 255.0)).abs()); } }
        assert!(most < 0.6, "apart by {most}");
        let changed = ours.iter().zip(rgba(3)).filter(|(a, b)| *a != b).count();
        assert!(changed > n / 2, "only {changed} dots changed");
    }

    /// The network in models/, and the same given ears that it does not listen to yet.
    #[test]
    fn a_network_from_before_starts_as_good_as_it_was() {
        let old = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/postcard.net")).unwrap();
        if String::from_utf8_lossy(&old[..200]).contains("\"ears\"") { return; }
        let dir = std::env::temp_dir();
        std::fs::write(dir.join("postcard-old.net"), &old).unwrap();
        let (widths, kept) = file::load(&dir.join("postcard-old.net"), Widths { ears: [8, 4], net: [4; 4], fine: 6 }).unwrap();
        file::save(&dir.join("postcard-eared.net"), widths, "a test", &kept).unwrap();
        let mut rng = Rng(5);
        let (w, h) = (64, 32);
        let mut some = |n: usize| (0..n).map(|_| rng.below(256) as u8).collect::<Vec<u8>>();
        let (cleaned, received) = (some(4 * w * h), some(4 * w * h));
        let evidence = Evidence { trust: [0; 3].map(|_| some(w * h)), sound: some(3 * EARS * w * h), dot: 0.43 };
        let [before, after] = [old, std::fs::read(dir.join("postcard-eared.net")).unwrap()].map(|net| Mender::from_bytes(&net).unwrap().mend(&cleaned, &received, &evidence, w, h));
        let apart = before.iter().zip(&after).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(apart == Some(0) && before != cleaned, "apart by {apart:?}");
    }

    /// A piece of a card holds what is at its place in the whole one.
    #[test]
    fn pieces_come_from_where_they_should() {
        let card: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8).collect();
        let path = std::env::temp_dir().join("postcard-piece.card");
        std::fs::write(&path, &card).unwrap();
        let (mut whole, mut piece) = (Pieces::new(H, W), Pieces::new(16, 32));
        whole.add(&path, 0, 0).unwrap();
        piece.add(&path, 40, 100).unwrap();
        for (all, some, planes) in [(&whole.sent, &piece.sent, 3), (&whole.pictures, &piece.pictures, PLANES), (&whole.sound, &piece.sound, 3 * EARS)] {
            for p in 0..planes { for y in 0..16 { for x in 0..32 { assert_eq!(some[(p * 16 + y) * 32 + x], all[(p * H + 40 + y) * W + 100 + x]); } } }
        }
        for ear in [5, 2 * EARS + 25] {
            assert_eq!(whole.sound[(ear * H + 7) * W + 9], scaled(ear % EARS, card[12 * W * H + (7 * 3 * EARS + ear) * W + 9]));
        }
    }
}
