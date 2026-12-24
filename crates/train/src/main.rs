//! postcard-train: trains the network that mends SSTV cards.
//!
//!     postcard-train cards --photos DIR --out DIR [--count 2000] [--seed 1]
//!     postcard-train train --data DIR --val DIR --out postcard.net
//!                          [--from postcard.net] [--widths 24,40,56,80]
//!                          [--steps 20000] [--minutes 0] [--batch 8] [--rate 0.0008]
//!                          [--every 500] [--device cpu|cuda|wgpu]
//!     postcard-train score --net postcard.net --val DIR
//!
//! `cards` takes photographs, writes on them as operators do, sends them over
//! made-up HF paths and receives them with Postcard's own receiver. The network
//! kept is the one that did best on the held-out cards; make those with photographs
//! that are not in the training set.

mod cards;
mod file;
mod net;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::Module;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};
use net::{Net, PLANES, Weights};

const W: usize = 320;
const H: usize = 256;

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

/// The cards in a folder; asked again, those that have come since are added.
struct Cards { dir: PathBuf, seen: HashSet<PathBuf>, all: Vec<Vec<u8>> }
impl Cards {
    fn new(dir: &str) -> Self { Self { dir: dir.into(), seen: HashSet::new(), all: Vec::new() } }
    fn look(&mut self) -> Result<usize, String> {
        let found = std::fs::read_dir(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let mut paths: Vec<PathBuf> = found.flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "card")).collect();
        paths.sort();
        for path in paths {
            if self.seen.contains(&path) { continue; }
            let card = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if card.len() == 12 * W * H { self.all.push(card); self.seen.insert(path); }
        }
        Ok(self.all.len())
    }
}

/// Pieces of cards, `h` by `w`, as the network takes them, and what was sent.
fn batch(pieces: &[(&[u8], usize, usize)], h: usize, w: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let (mut heard, mut sent) = (Vec::with_capacity(pieces.len() * PLANES * h * w), Vec::with_capacity(pieces.len() * 3 * h * w));
    for &(card, top, left) in pieces {
        for plane in 0..12 {
            let into = if plane < 3 { &mut sent } else { &mut heard };
            for y in top..top + h { let at = (plane * H + y) * W + left; into.extend(card[at..at + w].iter().map(|&v| f32::from(v) / 127.5 - 1.0)); }
        }
    }
    (Tensor::from_data(TensorData::new(heard, [pieces.len(), PLANES, h, w]), device), Tensor::from_data(TensorData::new(sent, [pieces.len(), 3, h, w]), device))
}

/// Mean closeness to what was sent, in dB: as cleaned, and as the network mends it.
fn score(net: &Net, cards: &[Vec<u8>], device: &Device) -> (f64, f64) {
    let db = |a: Tensor<4>, b: Tensor<4>| { let e: f64 = f64::from((a - b).powi_scalar(2).mean().into_scalar::<f32>()); 10.0 * (4.0 / e.max(1e-9)).log10() };
    let (mut before, mut after) = (0.0, 0.0);
    for card in cards {
        let (x, y) = batch(&[(card, 0, 0)], H, W, device);
        before += db(x.clone().narrow(1, 0, 3), y.clone());
        after += db(net.forward(x).clamp(-1.0, 1.0), y);
    }
    (before / cards.len() as f64, after / cards.len() as f64)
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
    fn number<T: std::str::FromStr>(&self, name: &str, other: T) -> Result<T, String> { self.0.get(name).map_or(Ok(other), |v| v.parse().map_err(|_| format!("--{name} {v} is not a number"))) }
}

fn train(args: &Args) -> Result<(), String> {
    let on = device(args.text("device", if cfg!(feature = "cuda") { "cuda" } else if cfg!(feature = "wgpu") { "wgpu" } else { "cpu" }))?.autodiff();
    let (steps, size, rate, every, minutes) = (args.number("steps", 20_000usize)?, args.number("batch", 8usize)?, args.number("rate", 8e-4f64)?, args.number("every", 500usize)?, args.number("minutes", 0f64)?);
    let out = Path::new(args.need("out")?);
    let (mut cards, mut held) = (Cards::new(args.need("data")?), Cards::new(args.need("val")?));
    if cards.look()? == 0 || held.look()? == 0 { return Err("no cards: make some with `postcard-train cards`".into()); }
    let mut widths = [24, 40, 56, 80];
    if let Some(given) = args.0.get("widths") { let list: Vec<usize> = given.split(',').filter_map(|n| n.parse().ok()).collect(); widths = list.try_into().map_err(|_| "--widths takes four numbers")?; }
    let weights = match args.0.get("from") { Some(path) => { let (w, kept) = file::load(Path::new(path))?; widths = w; Weights::Kept(kept.into_iter()) } None => Weights::Fresh };
    let mut net = Net::new(widths, weights, &on);
    println!("{} weights; {} cards to learn from, {} held out", net.weights().iter().map(Vec::len).sum::<usize>(), cards.all.len(), held.all.len());
    let mut optimizer = AdamWConfig::new().with_weight_decay(1e-4).with_grad_clipping(Some(GradientClippingConfig::Norm(1.0))).init();
    let mut rng = Rng(args.number("seed", 1u64)?);
    let (before, start) = score(&net.valid(), &held.all, &on.clone().inner());
    println!("held out: {before:.2} dB as cleaned, {start:.2} dB at the start");
    let (mut best, began, mut sum) = (if args.0.contains_key("from") { start } else { before }, Instant::now(), 0.0);
    // Pieces of a quarter of a card: more kinds of damage in a batch.
    let (h, w) = (128, 160);
    for step in 0..steps {
        let gone = if minutes > 0.0 { began.elapsed().as_secs_f64() / 60.0 / minutes } else { step as f64 / steps as f64 };
        if gone >= 1.0 { break; }
        let picks: Vec<_> = (0..size).map(|_| (cards.all[rng.below(cards.all.len())].as_slice(), 2 * rng.below((H - h) / 2 + 1), 2 * rng.below((W - w) / 2 + 1))).collect();
        let (x, y) = batch(&picks, h, w, &on);
        let off = loss(net.forward(x), y);
        sum += f64::from(off.clone().into_scalar::<f32>());
        let grads = GradientsParams::from_grads(off.backward(), &net);
        let ease = ((step + 1) as f64 / 200.0).min(1.0) * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * gone).cos()));
        net = optimizer.step(rate * ease, net, grads);
        if (step + 1) % every == 0 {
            let (_, now) = score(&net.valid(), &held.all, &on.clone().inner());
            let better = now > best;
            if better { best = now; file::save(out, widths, &format!("{:+.2} dB over the cleaned card on {} held-out cards", now - before, held.all.len()), &net.weights())?; }
            println!("step {:6}  {:5.1} min  loss {:.4}  held out {now:.2} dB ({:+.2}){}", step + 1, began.elapsed().as_secs_f64() / 60.0, sum / every as f64, now - before, if better { "  saved" } else { "" });
            sum = 0.0;
            cards.look()?;
        }
    }
    println!("best {best:.2} dB, {:+.2} over the cleaned card", best - before);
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
        "cards" => cards::make(Path::new(args.need("photos")?), Path::new(args.need("out")?), args.number("count", 2000)?, args.number("seed", 1)?),
        "score" => {
            let on = device(args.text("device", "cpu"))?;
            let (widths, kept) = file::load(Path::new(args.need("net")?))?;
            let mut held = Cards::new(args.need("val")?);
            held.look()?;
            let (before, after) = score(&Net::new(widths, Weights::Kept(kept.into_iter()), &on), &held.all, &on);
            println!("{} cards: {before:.2} dB as cleaned, {after:.2} dB mended", held.all.len());
            Ok(())
        }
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
        let widths = [8, 12, 16, 20];
        let mut weights = Net::new(widths, Weights::Fresh, &on).weights();
        // The last layer starts at nought; here it must say something.
        let mut rng = Rng(3);
        let last = weights.len() - 2;
        weights[last].iter_mut().for_each(|w| *w = 0.1 * rng.normal() as f32);
        let path = std::env::temp_dir().join("postcard-both.net");
        file::save(&path, widths, "a test", &weights).unwrap();
        let (_, kept) = file::load(&path).unwrap();
        let net = Net::new(widths, Weights::Kept(kept.into_iter()), &on);
        let mender = postcard_core::Mender::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let card: Vec<u8> = (0..12 * W * H).map(|i| (40 + (i / 900) % 150 + rng.below(40)) as u8).collect();
        let n = W * H;
        let rgba = |from: usize| (0..n).flat_map(|i| [card[(from) * n + i], card[(from + 1) * n + i], card[(from + 2) * n + i], 255]).collect::<Vec<u8>>();
        let trust = [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec());
        let ours = mender.mend(&rgba(3), &rgba(6), &trust, W, H);
        let (x, _) = batch(&[(&card, 0, 0)], H, W, &on);
        let theirs = net.forward(x).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let mut most = 0f32;
        for i in 0..n { for c in 0..3 { most = most.max((f32::from(ours[4 * i + c]) - ((theirs[c * n + i] + 1.0) * 127.5).clamp(0.0, 255.0)).abs()); } }
        assert!(most < 0.6, "apart by {most}");
        let changed = ours.iter().zip(rgba(3)).filter(|(a, b)| *a != b).count();
        assert!(changed > n / 2, "only {changed} dots changed");
    }
}
