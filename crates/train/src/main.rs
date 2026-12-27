//! postcard-train: trains the network that decodes SSTV cards.
//!
//!     postcard-train cards --photos DIR --out DIR [--count 2000] [--seed 1]
//!                          [--noise DIR] [--renew yes]
//!     postcard-train train --data DIR --val DIR --out postcard.net
//!                          [--net unet|conformer] [--from postcard.net]
//!                          [--start cleaned|received]
//!                          [--ears 32,8] [--widths 32,56,96,128] [--fine 32]
//!                          [--steps 60000] [--minutes 0] [--batch 8] [--rate 0.0008]
//!                          [--every 1000] [--readers N] [--device cpu|cuda|wgpu]
//!     postcard-train train ... --loss square
//!     postcard-train flow  --net postcard.net --data DIR --val DIR --out enhanced.net
//!                          [--from enhanced.net] [--widths 32,56,96,128] [--way 8]
//!                          [--noise 0.5] [--steps, --minutes ... as for train]
//!     postcard-train score --net postcard.net --val DIR
//!     postcard-train try [--batch 8] [--most SECONDS] [--device cpu|cuda|wgpu]
//!
//! `cards` takes photographs, writes on them as operators do, sends them over
//! made-up HF paths and receives them with Postcard's own receiver. With
//! `--noise` half of them get the noise of a real band, from recordings (WAV)
//! with no picture on them. With `--renew yes` it goes on replacing cards until
//! it is stopped, one a second, so that a long training does not learn them by heart.
//!
//! The network kept is the one that did best on the held-out cards; make those
//! with photographs that are not in the training set. `score` runs the very code
//! that the page runs. `try` sees in a minute whether the graphics card can train
//! every kind of network, and counts as the processor does. `train.sh` does all of it.
//!
//! `flow` trains what goes on from a network's picture to one that looks like a
//! photograph (flow.rs), and writes both into one file. The network should have
//! learned with `--loss square` last, so that its picture is the mean of all
//! those that the sound allows.
//!
//! A network is given the card both cleaned and as received, and says what to
//! add to one of them: `--start` says to which. The file remembers it.
//!
//! `--widths` are, for the Conformer, its outer and inner width, its blocks and
//! its heads: 32,96,4,4. With `--minutes` the training ends by the clock, and
//! tells how it is doing up to 48 times on the way.

mod cards;
mod file;
mod flow;
mod looks;
mod net;
mod stored;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Tensor, TensorData};
use net::{Heard, Kind, Net, PLANES, Weights, Widths};
use postcard_core::hear::EARS;
use postcard_core::mend::scaled;
use postcard_core::{Evidence, Mender};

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

fn cores() -> usize { std::thread::available_parallelism().map_or(1, usize::from) }

/// The cards in a folder.
fn cards(dir: &str) -> Result<Vec<PathBuf>, String> {
    let found = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?.flatten();
    let mut paths: Vec<PathBuf> = found.map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "card")).collect();
    paths.sort();
    if paths.is_empty() { return Err(format!("no cards in {dir}: make some with `postcard-train cards`")); }
    Ok(paths)
}

/// Pieces of cards, as numbers.
#[derive(Default, Clone)]
struct Pieces { count: usize, h: usize, w: usize, sent: Vec<f32>, pictures: Vec<f32>, sound: Vec<f32>, dot: Vec<f32> }
impl Pieces {
    fn new(h: usize, w: usize) -> Self { Self { h, w, ..Self::default() } }
    /// Reads no more of the card than it needs: they are too large to keep all of them at hand.
    fn add(&mut self, path: &Path, top: usize, left: usize) -> std::io::Result<()> {
        let (part, h, w) = (stored::read(path, top, self.h)?, self.h, self.w);
        for (plane, rows) in part.pictures.chunks_exact(h * W).enumerate() {
            let into = if plane < 3 { &mut self.sent } else { &mut self.pictures };
            for row in rows.chunks_exact(W) { into.extend(row[left..left + w].iter().map(|&v| f32::from(v) / 127.5 - 1.0)); }
        }
        for ear in 0..3 * EARS {
            for row in part.sound.chunks_exact(3 * EARS * W) { self.sound.extend(row[ear * W + left..][..w].iter().map(|&v| scaled(ear % EARS, v))); }
        }
        self.dot.push(part.dot);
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
    let (give, take) = sync_channel(readers);
    for reader in 0..readers {
        let (give, dir, mut rng) = (give.clone(), dir.to_string(), Rng(seed.wrapping_mul(1000).wrapping_add(reader as u64)));
        std::thread::spawn(move || {
            // Half cards, for more kinds of damage in a batch; but whole rows,
            // for what happens in time happens along them.
            let h = H / 2;
            loop {
                let Ok(paths) = cards(&dir) else { return };
                for _ in 0..200 {
                    let mut pieces = Pieces::new(h, W);
                    while pieces.count < size {
                        let (path, top) = (rng.pick(&paths), 2 * rng.below((H - h) / 2 + 1));
                        if let Err(e) = pieces.add(path, top, 0) { eprintln!("{}: {e}", path.display()); return; }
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

/// How far off each picture is where lines, or parts of them, arrived aside. Of
/// all pieces of 56 dots of one colour with something in them to see, those
/// count that a shift by 2 dots or more explains well, so in noise some are
/// missed. The first two pictures, received and cleaned, say which ones. Gives
/// the sum of squares for each picture, how many pieces lie aside, and of how many.
fn aside(sent: &[u8], pictures: [&[u8]; 3]) -> [f64; 5] {
    const LONG: usize = 56;
    const FAR: usize = 20;
    let mut told = [0.0; 5];
    for y in 0..H { for c in 0..3 { for x in (FAR..W - FAR - LONG + 1).step_by(LONG) {
        let row = |p: &[u8], from: usize| -> [f32; LONG] { std::array::from_fn(|i| f32::from(p[4 * (y * W + from + i) + c])) };
        let there = row(sent, x);
        let mean = there.iter().sum::<f32>() / LONG as f32;
        if there.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / LONG as f32 <= 144.0 { continue; }
        told[4] += 1.0;
        let apart = |picture: &[u8], s: usize| row(picture, x).iter().zip(row(sent, x + FAR - s)).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / LONG as f32;
        let off = pictures[..2].iter().any(|picture| {
            let all: Vec<f32> = (0..=2 * FAR).map(|s| apart(picture, s)).collect();
            let best = (0..all.len()).fold(0, |a, b| if all[b] < all[a] { b } else { a });
            best.abs_diff(FAR) >= 2 && all[best] < 0.5 * all[FAR] && all[best] < 250.0
        });
        if off {
            told[3] += 1.0;
            for (sum, picture) in told.iter_mut().zip(pictures) { *sum += f64::from(apart(picture, FAR)); }
        }
    } } }
    told
}

/// The same with the code that the page runs, card by card.
fn score_as_the_page(net: &Path, held: &[PathBuf]) -> Result<(), String> {
    let net = Mender::from_bytes(&std::fs::read(net).map_err(|e| format!("{}: {e}", net.display()))?).ok_or("not a network of Postcard's")?;
    let n = W * H;
    // How close, in dB, and then what `aside` tells; and what was sent, decoded and enhanced.
    let one = |path: &PathBuf| -> std::io::Result<([f64; 8], Vec<Vec<u8>>)> {
        let stored::Part { pictures: card, sound, dot } = stored::read(path, 0, H)?;
        let rgba = |p: usize| (0..n).flat_map(|i| [card[p * n + i], card[(p + 1) * n + i], card[(p + 2) * n + i], 255]).collect::<Vec<u8>>();
        let evidence = Evidence { trust: [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()), sound, dot };
        let (sent, cleaned, received) = (rgba(0), rgba(3), rgba(6));
        let decoded = net.mend(&cleaned, &received, &evidence, W, H);
        let pictures = [&received[..], &cleaned, &decoded];
        let [a, b, c] = pictures.map(|picture| {
            let e: f64 = picture.iter().zip(&sent).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>() / (3 * n) as f64;
            10.0 * (65_025.0 / e.max(1e-5)).log10()
        });
        let [d, e, f, off, all] = aside(&sent, pictures);
        let enhanced = net.set_out(&decoded, &evidence.trust, W, H).map(|mut way| loop { if let Some(picture) = net.go_on(&mut way) { break picture; } });
        let pictures = enhanced.map_or(Vec::new(), |enhanced| vec![sent, decoded, enhanced]);
        Ok(([a, b, c, d, e, f, off, all], pictures))
    };
    let share = held.len().div_ceil(cores());
    let (mut all, pictures): (Vec<_>, Vec<_>) = std::thread::scope(|scope| {
        let parts: Vec<_> = held.chunks(share).map(|part| scope.spawn(move || part.iter().map(one).collect::<std::io::Result<Vec<_>>>())).collect();
        parts.into_iter().map(|p| p.join().map_err(|_| "a thread failed".to_string())?.map_err(|e| e.to_string())).collect::<Result<Vec<_>, String>>()
    })?.into_iter().flatten().unzip();
    println!("               cards  received  cleaned  network");
    let tell = |name: &str, some: &[[f64; 8]]| {
        if some.is_empty() { return; }
        let mean = |i: usize| some.iter().map(|s| s[i]).sum::<f64>() / some.len() as f64;
        println!("{name:14} {:5} {:9.2} {:8.2} {:8.2}  dB", some.len(), mean(0), mean(1), mean(2));
    };
    tell("all", &all);
    // By how well they arrived: weak ones and strong ones ask for different things.
    all.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let third = all.len().div_ceil(3);
    for (name, some) in ["the worst", "the middling", "the best"].iter().zip(all.chunks(third)) { tell(name, some); }
    let sum = |i: usize| all.iter().map(|s| s[i]).sum::<f64>();
    let close = |i: usize| 10.0 * (65_025.0 * sum(6) / sum(i).max(1e-5)).log10();
    if sum(6) > 0.0 { println!("shifted parts        {:9.2} {:8.2} {:8.2}  dB, where a line or part of it arrived 2 dots or more aside: {:.1}% of all", close(3), close(4), close(5), 100.0 * sum(6) / sum(7)); }
    let began = Instant::now();
    if let Some(card) = held.first() { one(card).map_err(|e| e.to_string())?; }
    println!("{:.1} seconds a picture on one core of this processor", began.elapsed().as_secs_f64());
    if pictures.iter().all(|p| p.len() == 3) { looks::tell(&pictures); }
    println!("the network did better than the cleaned card on {} of {}", all.iter().filter(|s| s[2] > s[1]).count(), all.len());
    Ok(())
}

/// How far off, for the last hours of a network that a flow is to go on from:
/// what is best by this is the mean of all pictures that the sound allows.
fn square(said: Tensor<4>, sent: Tensor<4>) -> Tensor<1> { (said - sent).powi_scalar(2).mean() }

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
        // Only a real graphics card: left to itself it may take a driver that draws with the processor.
        "wgpu" => Device::wgpu(if std::env::var_os("CUBECL_WGPU_DEFAULT_DEVICE").is_some() { burn::tensor::DeviceKind::DefaultDevice } else { burn::tensor::DeviceKind::DiscreteGpu(0) }),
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

fn on(args: &Args) -> Result<Device, String> {
    Ok(device(args.text("device", if cfg!(feature = "cuda") { "cuda" } else if cfg!(feature = "wgpu") { "wgpu" } else { "cpu" }))?.autodiff())
}

fn optimizer() -> ModuleOptimizer {
    AdamWConfig::new().with_weight_decay(1e-4).with_grad_clipping(Some(GradientClippingConfig::Norm(1.0))).init()
}

type Loss = fn(Tensor<4>, Tensor<4>) -> Tensor<1>;

/// How fast to learn at this step, when so much of the time has gone: slowly at first and at the end.
fn ease(step: usize, gone: f64) -> f64 { ((step + 1) as f64 / 200.0).min(1.0) * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * gone).cos())) }

/// One step; gives the network back, and how far off it was before.
fn step(net: Net, optimizer: &mut ModuleOptimizer, pieces: Pieces, loss: Loss, rate: f64, on: &Device) -> (Net, Tensor<1>) {
    let (heard, sent) = pieces.put(on);
    let off = loss(net.forward(heard), sent);
    let grads = GradientsParams::from_grads(off.backward(), &net);
    (optimizer.step(rate, net, grads), off)
}

/// Both kinds at the size they are trained at.
fn usual(kind: Kind) -> Widths {
    Widths { kind, received: false, ears: [32, 8], net: match kind { Kind::UNet => [32, 56, 96, 128], Kind::Conformer => [32, 96, 4, 4] }, fine: 32 }
}

/// Can this graphics card train every kind? First small ones, against the
/// processor: a card, or its driver, that counts wrong would spoil a night.
/// Then those of full size, for the memory and the time they take.
fn try_out(args: &Args) -> Result<(), String> {
    let (on, plain, size) = (on(args)?, Device::flex().autodiff(), args.number("batch", 8usize)?);
    let made_up = |rng: &mut Rng, count: usize, h: usize, w: usize| {
        let mut some = |n: usize| (0..n * h * w).map(|i| ((i / 7 % w) as f32 / w as f32 + rng.unit() as f32 - 1.0).clamp(-1.0, 1.0)).collect::<Vec<f32>>();
        Pieces { count, h, w, sent: some(3 * count), pictures: some(PLANES * count), sound: some(3 * EARS * count), dot: vec![0.43; count] }
    };
    for (name, kind) in [("unet", Kind::UNet), ("conformer", Kind::Conformer)] {
        let small = Widths { kind, received: false, ears: [8, 4], net: if kind == Kind::UNet { [8, 12, 16, 20] } else { [8, 16, 2, 2] }, fine: 8 };
        let weights = Net::new(small, Weights::Fresh, &plain).weights();
        let [here, there] = [&plain, &on].map(|on| {
            let (mut net, mut optimizer, mut rng) = (Net::new(small, Weights::Kept(weights.clone().into_iter()), on), optimizer(), Rng(4));
            (0..12).map(|_| { let (after, off) = step(net.clone(), &mut optimizer, made_up(&mut rng, 2, 32, 64), loss, 3e-3, on); net = after; off.into_scalar::<f32>() }).collect::<Vec<f32>>()
        });
        let apart = here.iter().zip(&there).map(|(a, b)| (a - b).abs() / a).fold(0f32, |a, b| if b.is_nan() { f32::INFINITY } else { a.max(b) });
        if apart > 0.01 { return Err(format!("{name}: this device does not count as the processor does: {there:?}, not {here:?}")); }
        let (mut net, mut optimizer, mut rng) = (Net::new(usual(kind), Weights::Fresh, &on), optimizer(), Rng(5));
        let (mut began, given) = (Instant::now(), made_up(&mut rng, size, H / 2, W));
        // The first few make the kernels, which takes a while.
        let steps = args.number("steps", 13usize)?.max(4);
        for i in 0..steps {
            let (after, off) = step(net, &mut optimizer, given.clone(), loss, 1e-4, &on);
            net = after;
            off.into_scalar::<f32>();
            if i == 2 { began = Instant::now(); }
        }
        let each = began.elapsed().as_secs_f64() / (steps - 3) as f64;
        let whole = net.valid().forward(made_up(&mut rng, 1, H, W).put(&on.clone().inner()).0).sum().into_scalar::<f32>();
        if !whole.is_finite() { return Err(format!("{name}: no numbers come out")); }
        if each > args.number("most", f64::INFINITY)? { return Err(format!("{name}: {each:.1} seconds a step is too slow for a graphics card")); }
        println!("{name} works: {each:.2} seconds a step, some {:.0} steps an hour", 3600.0 / each);
    }
    if args.text("flow", "no") == "yes" { flow::try_out(args, &on, &plain, made_up)?; }
    Ok(())
}

fn train(args: &Args) -> Result<(), String> {
    let on = on(args)?;
    let (steps, size, rate, every, minutes) = (args.number("steps", 60_000usize)?, args.number("batch", 8usize)?, args.number("rate", 8e-4f64)?, args.number("every", 1000usize)?, args.number("minutes", 0f64)?);
    let (out, data, seed) = (Path::new(args.need("out")?), args.need("data")?, args.number("seed", 1u64)?);
    let (count, held) = (cards(data)?.len(), cards(args.need("val")?)?);
    let loss: Loss = match args.text("loss", "edges") { "edges" => loss, "square" => square, other => return Err(format!("--loss {other}: edges or square was expected")) };
    let new = usual(match args.text("net", "unet") { "unet" => Kind::UNet, "conformer" => Kind::Conformer, other => return Err(format!("--net {other}: unet or conformer was expected")) });
    let new = Widths { ears: args.list("ears", new.ears)?, net: args.list("widths", new.net)?, fine: args.number("fine", new.fine)?, ..new };
    let start = match args.text("start", "") { "" => None, "cleaned" => Some(false), "received" => Some(true), other => return Err(format!("--start {other}: cleaned or received was expected")) };
    let new = Widths { received: start == Some(true), ..new };
    let (widths, weights) = match args.0.get("from") {
        Some(path) => { let (widths, kept) = file::load(Path::new(path), new)?; (widths, Weights::Kept(kept.into_iter())) }
        None => (new, Weights::Fresh),
    };
    if widths.kind != new.kind { return Err("the network to go on from is of the other kind".into()); }
    if start.is_some_and(|start| start != widths.received) { return Err("the network to go on from adds to the other picture: leave --start out, or --from".into()); }
    let [a, d, _, heads] = widths.net;
    if a % 4 != 0 || widths.kind == Kind::Conformer && (heads == 0 || d % (2 * heads) != 0) { return Err("the first of --widths must divide by 4, the Conformer's second by twice its heads".into()); }
    let mut net = Net::new(widths, weights, &on);
    println!("{:?}, {} weights, from the card {}; {count} cards to learn from, {} held out", widths.kind, net.weights().iter().map(Vec::len).sum::<usize>(), if widths.received { "as received" } else { "as cleaned" }, held.len());
    let mut optimizer = optimizer();
    let [received, cleaned, start] = score(&net.valid(), &held, &on.clone().inner())?;
    println!("held out: {received:.2} dB as received, {cleaned:.2} as cleaned, {start:.2} at the start");
    // At the start the network is the one given, or adds nothing.
    let (mut best, began, mut losses) = (start, Instant::now(), Vec::new());
    // When it was last seen how good the network is, and how long that took.
    let (mut seen, mut took) = (Instant::now(), 0.0);
    let ahead = read_ahead(data, size, args.number("readers", cores().saturating_sub(2).min(12))?.max(1), seed);
    for i in 0..steps {
        let by_the_clock = || if minutes > 0.0 { began.elapsed().as_secs_f64() / 60.0 / minutes } else { 0.0 };
        let gone = (i as f64 / steps as f64).max(by_the_clock()).min(1.0);
        let pieces = ahead.recv().map_err(|_| format!("the cards in {data} can no longer be read"))?;
        let (after, off) = step(net, &mut optimizer, pieces, loss, rate * ease(i, gone), &on);
        net = after;
        // Asked only now and then: the answer has to be waited for.
        if i % 10 == 0 || losses.is_empty() { losses.push(off.into_scalar::<f32>()); }
        let over = i + 1 == steps || by_the_clock() >= 1.0;
        if over || if minutes > 0.0 { seen.elapsed().as_secs_f64() >= f64::max(minutes * 60.0 / 48.0, 10.0 * took) } else { (i + 1) % every == 0 } {
            let asked = Instant::now();
            let [_, _, now] = score(&net.valid(), &held, &on.clone().inner())?;
            let better = now > best;
            if better { best = now; file::save(out, widths, &format!("{:+.2} dB over the cleaned card on {} held-out cards", now - cleaned, held.len()), &net.weights())?; }
            println!("step {:6}  {:6.1} min  loss {:.4}  held out {now:.2} dB ({:+.2}){}", i + 1, began.elapsed().as_secs_f64() / 60.0, losses.iter().sum::<f32>() / losses.len().max(1) as f32, now - cleaned, if better { "  saved" } else { "" });
            if !now.is_finite() { return Err("the network has lost its way: no numbers come out".into()); }
            losses.clear();
            (seen, took) = (Instant::now(), asked.elapsed().as_secs_f64());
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
        "flow" => flow::train(&args),
        "cards" => cards::make(&cards::Order {
            photos: Path::new(args.need("photos")?),
            noise: args.0.get("noise").map(Path::new),
            out: Path::new(args.need("out")?),
            count: args.number("count", 2000)?,
            seed: args.number("seed", 1)?,
            renew: args.text("renew", "no") == "yes",
        }),
        "try" => try_out(&args),
        "score" => score_as_the_page(Path::new(args.need("net")?), &cards(args.need("val")?)?),
        _ => Err("postcard-train cards|train|flow|score|try: see src/main.rs for what they take".into()),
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
        one_network_is_the_same(Widths { kind: Kind::UNet, received: false, ears: [10, 4], net: [8, 12, 16, 20], fine: 6 });
        one_network_is_the_same(Widths { kind: Kind::Conformer, received: false, ears: [10, 4], net: [8, 24, 2, 3], fine: 6 });
        one_network_is_the_same(Widths { kind: Kind::UNet, received: true, ears: [10, 4], net: [8, 12, 16, 20], fine: 6 });
        one_network_is_the_same(Widths { kind: Kind::Conformer, received: true, ears: [10, 4], net: [8, 24, 2, 3], fine: 6 });
    }
    fn one_network_is_the_same(widths: Widths) {
        let on = Device::flex();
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
        let mut card: Vec<u8> = (0..stored::PLAIN - 4).map(|i| (40 + (i / 900) % 150 + rng.below(40)) as u8).collect();
        card.extend(0.43f32.to_le_bytes());
        let path = std::env::temp_dir().join("postcard-both.card");
        std::fs::write(&path, stored::pack(&card).unwrap()).unwrap();
        let n = W * H;
        let rgba = |from: usize| (0..n).flat_map(|i| [card[from * n + i], card[(from + 1) * n + i], card[(from + 2) * n + i], 255]).collect::<Vec<u8>>();
        let evidence = Evidence { trust: [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()), sound: stored::read(&path, 0, H).unwrap().sound, dot: 0.43 };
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

    /// A network of the kind from before, which has only the pictures to go by, and
    /// the same given ears that it does not listen to yet.
    #[test]
    fn a_network_from_before_starts_as_good_as_it_was() {
        let ([a, b, c, d], mut rng) = ([8, 12, 16, 20], Rng(5));
        let mut sizes = Vec::new();
        for (from, to, look) in [(36, a, false), (a, b, false), (b, c, false), (c, d, true), (d, c, false), (c, b, false), (b, a, false)] {
            let block = [9 * to * to, to, 9 * to * to, to];
            sizes.extend([9 * from * to, to]);
            sizes.extend(block);
            if look { sizes.extend([d * d; 4]); sizes.extend(block); }
        }
        sizes.extend([9 * a * 12, 12]);
        let mut old = format!("{{\"postcard_net\":1,\"widths\":[{a},{b},{c},{d}],\"sharp\":12.0,\"sizes\":{sizes:?},\"note\":\"a test\"}}\n").into_bytes();
        for _ in 0..sizes.iter().sum() { old.extend(file::half(0.1 * rng.normal() as f32).to_le_bytes()); }
        let dir = std::env::temp_dir();
        std::fs::write(dir.join("postcard-old.net"), &old).unwrap();
        let (widths, kept) = file::load(&dir.join("postcard-old.net"), Widths { kind: Kind::UNet, received: true, ears: [8, 4], net: [4; 4], fine: 6 }).unwrap();
        file::save(&dir.join("postcard-eared.net"), widths, "a test", &kept).unwrap();
        let (w, h) = (64, 32);
        let mut some = |n: usize| (0..n).map(|_| rng.below(256) as u8).collect::<Vec<u8>>();
        let (cleaned, received) = (some(4 * w * h), some(4 * w * h));
        let evidence = Evidence { trust: [0; 3].map(|_| some(w * h)), sound: some(3 * EARS * w * h), dot: 0.43 };
        let [before, after] = [old, std::fs::read(dir.join("postcard-eared.net")).unwrap()].map(|net| Mender::from_bytes(&net).unwrap().mend(&cleaned, &received, &evidence, w, h));
        let apart = before.iter().zip(&after).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(apart == Some(0) && before != cleaned, "apart by {apart:?}");
    }

    /// Every layer of both kinds learns, and what is shown again and again is learned.
    #[test]
    fn all_of_it_learns() {
        let (on, h, w) = (Device::flex().autodiff(), 32, 48);
        for (kind, received, net) in [(Kind::UNet, false, [8, 12, 16, 20]), (Kind::UNet, true, [8, 12, 16, 20]), (Kind::Conformer, false, [8, 16, 2, 2])] {
            let widths = Widths { kind, received, ears: [8, 4], net, fine: 8 };
            let (mut net, mut optimizer) = (Net::new(widths, Weights::Fresh, &on), optimizer());
            let (before, mut off) = (net.weights(), Vec::new());
            for _ in 0..80 {
                let mut rng = Rng(7);
                let sent: Vec<f32> = (0..3 * h * w).map(|i| ((i % w) as f32 / 9.0 + (i / w % h) as f32 / 5.0 + (i / w / h) as f32).sin() * 0.7).collect();
                let pictures = (0..PLANES * h * w).map(|i| sent[i % sent.len()] * 0.6 + 0.4 * rng.normal() as f32).collect();
                let sound = (0..3 * EARS * h * w).map(|i| rng.unit() as f32 + sent[i / (EARS * h * w) * h * w + i % (h * w)] * (i / (h * w) % EARS) as f32 / 27.0).collect();
                let (after, loss) = step(net, &mut optimizer, Pieces { count: 1, h, w, sent, pictures, sound, dot: vec![0.43] }, loss, 4e-3, &on);
                net = after;
                off.push(loss.into_scalar::<f32>());
            }
            // From other random weights each time: 0.2 to 0.45 is what comes out, and about 1 if nothing is learned.
            assert!(off[79] < 0.65 * off[0], "{kind:?}: from {} to {}", off[0], off[79]);
            for (layer, (a, b)) in before.iter().zip(net.weights()).enumerate() {
                let moved = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32;
                assert!(moved > 1e-4, "{kind:?}: layer {layer} moved by {moved}");
            }
        }
    }

    /// A piece of a card holds what is at its place in the whole one.
    #[test]
    fn pieces_come_from_where_they_should() {
        let card: Vec<u8> = (0..stored::PLAIN).map(|i| (i % 251) as u8).collect();
        let path = std::env::temp_dir().join("postcard-piece.card");
        std::fs::write(&path, stored::pack(&card).unwrap()).unwrap();
        let sound = stored::read(&path, 0, H).unwrap().sound;
        let (mut whole, mut piece) = (Pieces::new(H, W), Pieces::new(16, 32));
        whole.add(&path, 0, 0).unwrap();
        piece.add(&path, 40, 100).unwrap();
        for (all, some, planes) in [(&whole.sent, &piece.sent, 3), (&whole.pictures, &piece.pictures, PLANES), (&whole.sound, &piece.sound, 3 * EARS)] {
            for p in 0..planes { for y in 0..16 { for x in 0..32 { assert_eq!(some[(p * 16 + y) * 32 + x], all[(p * H + 40 + y) * W + 100 + x]); } } }
        }
        for ear in [5, 2 * EARS + 25] {
            assert_eq!(whole.sound[(ear * H + 7) * W + 9], scaled(ear % EARS, sound[(7 * 3 * EARS + ear) * W + 9]));
        }
    }
}
