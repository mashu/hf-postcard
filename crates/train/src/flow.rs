//! Trains the flow: what goes on from the network's best guess to a picture
//! that looks like a photograph.
//!
//! The best guess is the mean of all pictures that the sound allows, so where
//! little was heard it is soft. The flow begins there, with a little noise
//! added, and has learned the straight way from such guesses to photographs
//! (posterior-mean rectified flow, arXiv 2410.00418).
//!
//! Two things are otherwise than there. A dot gets noise by how far off the
//! guess is, on average, at dots that can be trusted as far as this one and with
//! as much going on around them: where the sound was clear, and in a clear sky,
//! next to none, and next to nothing changes. What the network says is in the
//! same units, and so is what it has to learn: else only the worst dots would
//! teach it anything, and the noise would stay in the others.
//!
//! As there, it is shown the picture on its way and neither the sound nor where
//! it set out: so it moves each picture no further than it must, and what was
//! heard stays.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::Module;
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Distribution, Tensor, TensorData};
use postcard_core::mend::{self, LEVELS, grain, places};

use crate::looks::Looks;
use crate::net::{Flow, Heard, Kind, Net, Weights, Widths};
use crate::{Args, H, Pieces, Rng, W, cards, cores, ease, file, optimizer, read_ahead, usual};

/// How far off the guess is (see `places` in the core), and how many times that much noise the way begins with.
struct Levels { off: Vec<f32>, noise: f32 }

/// Where pictures set out from: the network's guess, how far off that is thought to be, and what was sent.
struct Out { guess: Tensor<4>, off: Tensor<4>, sent: Tensor<4> }

fn guess(net: &Net, pieces: Pieces, levels: &Levels, on: &Device) -> Out {
    let (n, h, w) = (pieces.count, pieces.h, pieces.w);
    let trust = trusted(&pieces);
    let (heard, sent) = pieces.put(on);
    let guess = mended(net, heard);
    let said = guess.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default();
    // The graphics card waits for this, so each piece on a core of its own.
    let off: Vec<f32> = std::thread::scope(|scope| {
        let each: Vec<_> = said.chunks_exact(3 * h * w).zip(trust.chunks_exact(3 * h * w)).map(|(said, trust)| scope.spawn(move || mend::off(&levels.off, said, trust, w, h))).collect();
        each.into_iter().flat_map(|each| each.join().unwrap_or_default()).collect()
    });
    Out { guess, off: Tensor::from_data(TensorData::new(off, [n, 3, h, w]), on), sent }
}
/// What the network makes of it, in whole steps of brightness, as the page has it.
fn mended(net: &Net, heard: Heard) -> Tensor<4> { ((net.forward(heard).clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 127.5 - 1.0 }
/// How far each dot can be trusted, from nought to one.
fn trusted(pieces: &Pieces) -> Vec<f32> {
    let size = 3 * pieces.h * pieces.w;
    pieces.pictures.chunks_exact(3 * size).flat_map(|card| card[2 * size..].iter().map(|v| (v + 1.0) / 2.0)).collect()
}

/// How far off the flow is from the straight way, at these times.
fn astray(flow: &Flow, Out { guess, off, sent }: Out, noise: f32, grain: Tensor<4>, times: &[f32], learning: bool, on: &Device) -> Tensor<1> {
    let n = times.len();
    let time = Tensor::<1>::from_data(TensorData::new(times.to_vec(), [n]), on);
    let from = guess + off.clone() * grain * noise;
    let way = sent - from.clone();
    let now = from + way.clone() * time.clone().reshape([n, 1, 1, 1]);
    let way = way / off.clone();
    // Only the flow learns; the network it goes on from stays as it is.
    let [now, off, way] = [now, off, way].map(|t| if learning { Tensor::from_inner(t) } else { t });
    let time = if learning { Tensor::from_inner(time) } else { time };
    (flow.forward(now, off, noise, time) - way).powi_scalar(2).mean()
}

/// From the guess all the way, in so many steps.
fn walk(flow: &Flow, guess: Tensor<4>, off: Tensor<4>, noise: f32, grain: Tensor<4>, steps: usize) -> Tensor<4> {
    let (n, on) = (guess.dims()[0], guess.device());
    (0..steps).fold(guess + off.clone() * grain * noise, |now, i| {
        let time = Tensor::from_data(TensorData::new(vec![i as f32 / steps as f32; n], [n]), &on);
        now.clone() + flow.forward(now, off.clone(), noise, time) * off.clone() / steps as f32
    }).clamp(-1.0, 1.0)
}

fn step(flow: Flow, optimizer: &mut ModuleOptimizer, out: Out, noise: f32, grain: Tensor<4>, times: &[f32], rate: f64, on: &Device) -> (Flow, Tensor<1>) {
    let off = astray(&flow, out, noise, grain, times, true, on);
    let grads = GradientsParams::from_grads(off.backward(), &flow);
    (optimizer.step(rate, flow, grads), off)
}

/// How far off the guess is, by how far a dot can be trusted and how much goes on
/// around it. Places in that table that no dot has are given what the nearest
/// has; none is less than a step of brightness.
fn levels(net: &Net, batches: impl Iterator<Item = Pieces>, on: &Device) -> Vec<f32> {
    let mut sums = vec![[0f64; 2]; LEVELS[0] * LEVELS[1]];
    for pieces in batches {
        let (h, w, trust, sent) = (pieces.h, pieces.w, trusted(&pieces), pieces.sent.clone());
        let said = mended(net, pieces.put(on).0).into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default();
        let size = 3 * h * w;
        for ((said, sent), trust) in said.chunks_exact(size).zip(sent.chunks_exact(size)).zip(trust.chunks_exact(size)) {
            places(said, trust, w, h, |at, four| {
                let e = f64::from(said[at] - sent[at]).powi(2);
                for (place, share) in four { sums[place][0] += f64::from(share) * e; sums[place][1] += f64::from(share); }
            });
        }
    }
    let known: Vec<usize> = (0..sums.len()).filter(|&i| sums[i][1] >= 500.0).collect();
    let far = |a: usize, b: usize| (a / LEVELS[1]).abs_diff(b / LEVELS[1]) + (a % LEVELS[1]).abs_diff(b % LEVELS[1]);
    (0..sums.len()).map(|i| known.iter().min_by_key(|&&k| far(k, i)).map_or(0.0, |&k| (sums[k][0] / sums[k][1]).sqrt() as f32).max(0.01)).collect()
}

/// The noise that the page begins with.
fn usual_grain(h: usize, on: &Device) -> Tensor<4> { Tensor::from_data(TensorData::new(grain(3 * h * W), [1, 3, h, W]), on) }

/// How far off the flow is on the held-out cards: always with the same noise and at the same times.
fn held_out(net: &Net, flow: &Flow, held: &[PathBuf], levels: &Levels, on: &Device) -> Result<f64, String> {
    let (grain, mut sum) = (usual_grain(H, on), 0.0);
    for (i, path) in held.iter().enumerate() {
        let mut card = Pieces::new(H, W);
        card.add(path, 0, 0).map_err(|e| format!("{}: {e}", path.display()))?;
        let time = (i as f32 * 0.618_034 + 0.5).fract();
        sum += f64::from(astray(flow, guess(net, card, levels, on), levels.noise, grain.clone(), &[time], false, on).into_scalar::<f32>());
    }
    Ok(sum / held.len() as f64)
}

/// How some held-out cards look, guessed and enhanced.
fn seen(net: &Net, flow: &Flow, held: &[PathBuf], levels: &Levels, steps: usize, on: &Device) -> Result<[Looks; 2], String> {
    let mut all = [Looks::default(), Looks::default()];
    for path in held {
        let mut card = Pieces::new(H, W);
        card.add(path, 0, 0).map_err(|e| format!("{}: {e}", path.display()))?;
        let photograph = card.sent.clone();
        let Out { guess, off, .. } = guess(net, card, levels, on);
        let enhanced = walk(flow, guess.clone(), off, levels.noise, usual_grain(H, on), steps);
        for (looks, picture) in all.iter_mut().zip([guess, enhanced]) { looks.add(&picture.into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default(), &photograph); }
    }
    Ok(all)
}

pub fn train(args: &Args) -> Result<(), String> {
    let on = crate::on(args)?;
    let inner = on.clone().inner();
    let (steps, size, rate, every, minutes) = (args.number("steps", 60_000usize)?, args.number("batch", 8usize)?, args.number("rate", 5e-4f64)?, args.number("every", 1000usize)?, args.number("minutes", 0f64)?);
    let (out, data, seed) = (Path::new(args.need("out")?), args.need("data")?, args.number("seed", 1u64)?);
    let (count, held) = (cards(data)?.len(), cards(args.need("val")?)?);
    let (path, way) = (Path::new(args.need("net")?), args.number("way", 8usize)?.max(1));
    let (widths, kept) = file::load(path, usual(Kind::UNet))?;
    let net = Net::new(widths, Weights::Kept(kept.into_iter()), &inner);
    let ahead = read_ahead(data, size, args.number("readers", cores().saturating_sub(2).min(12))?.max(1), seed);
    let levels = Levels { off: levels(&net, ahead.iter().take(160usize.div_ceil(size)), &inner), noise: args.number("noise", 0.5f32)? };
    let kept = match args.0.get("from") { Some(from) => file::load_flow(Path::new(from))?, None => None };
    let new = args.list("widths", usual(Kind::UNet).net)?;
    if new[0] % 4 != 0 { return Err("the first of --widths must divide by 4".into()); }
    let (new, weights) = kept.map_or((new, Weights::Fresh), |kept| (kept.widths, Weights::Kept(kept.weights.into_iter())));
    let mut flow = Flow::new(new, weights, &on);
    let mut mean = flow.weights();
    println!("a flow, {} weights, that goes on from {}; {count} cards to learn from, {} held out", mean.iter().map(Vec::len).sum::<usize>(), path.display(), held.len());
    println!("how far off the network is, in steps of brightness, from where little goes on to where much does; {} times that is the noise at the start", levels.noise);
    for (name, i) in [("not trusted", 1), ("in between", LEVELS[0] / 2), ("trusted", LEVELS[0] - 3)] { println!("  {name:12}{}", levels.off[i * LEVELS[1]..][..LEVELS[1]].iter().map(|off| format!("{:6.1}", off * 127.5)).collect::<String>()); }
    let kept = |mean: &[Vec<f32>]| Flow::new(new, Weights::Kept(mean.to_vec().into_iter()), &inner);
    let save = |mean: &[Vec<f32>], said: &str| file::save_flow(out, path, &file::Flow { widths: new, steps: way, off: levels.off.clone(), noise: levels.noise, weights: mean.to_vec() }, said);
    let mut best = held_out(&net, &kept(&mean), &held, &levels, &inner)?;
    println!("held out: off by {best:.5} at the start");
    // The network it goes on from may be another than the last time.
    if args.0.contains_key("from") { save(&mean, "from before")?; }
    let mut optimizer = optimizer();
    let (began, mut losses, mut rng) = (Instant::now(), Vec::new(), Rng(seed));
    let (mut looked, mut took) = (Instant::now(), 0.0);
    for i in 0..steps {
        let by_the_clock = || if minutes > 0.0 { began.elapsed().as_secs_f64() / 60.0 / minutes } else { 0.0 };
        let gone = (i as f64 / steps as f64).max(by_the_clock()).min(1.0);
        let pieces = ahead.recv().map_err(|_| format!("the cards in {data} can no longer be read"))?;
        // Every part of the way in every batch.
        let (count, h, w) = (pieces.count, pieces.h, pieces.w);
        let times: Vec<f32> = (0..count).map(|k| ((k as f64 + rng.unit()) / count as f64) as f32).collect();
        let grain = Tensor::random([count, 3, h, w], Distribution::Normal(0.0, 1.0), &inner);
        let (after, off) = step(flow, &mut optimizer, guess(&net, pieces, &levels, &inner), levels.noise, grain, &times, rate * ease(i, gone), &inner);
        flow = after;
        if i % 10 == 0 {
            losses.push(off.into_scalar::<f32>());
            // The mean of the weights over the last thousand steps does better than any one of them.
            let keep = 0.99f32.min((i / 10 + 1) as f32 / (i / 10 + 10) as f32);
            for (mean, now) in mean.iter_mut().flatten().zip(flow.weights().iter().flatten()) { *mean = keep * *mean + (1.0 - keep) * now; }
        }
        let over = i + 1 == steps || by_the_clock() >= 1.0;
        if over || if minutes > 0.0 { looked.elapsed().as_secs_f64() >= f64::max(minutes * 60.0 / 48.0, 10.0 * took) } else { (i + 1) % every == 0 } {
            let asked = Instant::now();
            let flow = kept(&mean);
            let now = held_out(&net, &flow, &held, &levels, &inner)?;
            let [a, b] = seen(&net, &flow, &held[..held.len().min(24)], &levels, way, &inner)?;
            let better = now < best;
            if better {
                best = now;
                save(&mean, &format!("{:+.2} dB, detail {:.2} after {:.2}", b.close() - a.close(), b.detail()[0], a.detail()[0]))?;
            }
            println!("step {:6}  {:6.1} min  loss {:.5}  held out {now:.5}  {:.2} dB, grain {:.1}, detail {:.2} become {:.2}, {:.1}, {:.2}{}",
                i + 1, began.elapsed().as_secs_f64() / 60.0, losses.iter().sum::<f32>() / losses.len().max(1) as f32, a.close(), a.grain()[0], a.detail()[0], b.close(), b.grain()[0], b.detail()[0], if better { "  saved" } else { "" });
            if !now.is_finite() { return Err("the flow has lost its way: no numbers come out".into()); }
            losses.clear();
            (looked, took) = (Instant::now(), asked.elapsed().as_secs_f64());
        }
        if over { break; }
    }
    println!("best {best:.5}");
    Ok(())
}

/// Can this device train the flow? As for the networks: first small and against the processor, then at full size.
pub fn try_out(args: &Args, on: &Device, plain: &Device, made_up: impl Fn(&mut Rng, usize, usize, usize) -> Pieces) -> Result<(), String> {
    let levels = Levels { off: (0..LEVELS[0] * LEVELS[1]).map(|i| 0.2 - 0.001 * i as f32).collect(), noise: 0.5 };
    let (widths, small) = (usual(Kind::UNet), Widths { kind: Kind::UNet, received: false, ears: [8, 4], net: [8, 12, 16, 20], fine: 8 });
    let weights = (Net::new(small, Weights::Fresh, plain).weights(), Flow::new(small.net, Weights::Fresh, plain).weights());
    let [here, there] = [plain, on].map(|on| {
        let inner = on.clone().inner();
        let net = Net::new(small, Weights::Kept(weights.0.clone().into_iter()), &inner);
        let (mut flow, mut optimizer, mut rng) = (Flow::new(small.net, Weights::Kept(weights.1.clone().into_iter()), on), optimizer(), Rng(4));
        (0..12).map(|_| {
            let grain = Tensor::from_data(TensorData::new((0..2 * 3 * 32 * 64).map(|_| rng.normal() as f32).collect::<Vec<_>>(), [2, 3, 32, 64]), &inner);
            let (after, off) = step(flow.clone(), &mut optimizer, guess(&net, made_up(&mut rng, 2, 32, 64), &levels, &inner), levels.noise, grain, &[0.2, 0.7], 3e-3, &inner);
            flow = after;
            off.into_scalar::<f32>()
        }).collect::<Vec<f32>>()
    });
    let apart = here.iter().zip(&there).map(|(a, b)| (a - b).abs() / a).fold(0f32, |a, b| if b.is_nan() { f32::INFINITY } else { a.max(b) });
    if apart > 0.01 { return Err(format!("the flow: this device does not count as the processor does: {there:?}, not {here:?}")); }
    let (inner, size) = (on.clone().inner(), args.number("batch", 8usize)?);
    let net = Net::new(widths, Weights::Fresh, &inner);
    let (mut flow, mut optimizer, mut rng) = (Flow::new(widths.net, Weights::Fresh, on), optimizer(), Rng(5));
    let (mut began, given, steps) = (Instant::now(), made_up(&mut rng, size, H / 2, W), args.number("steps", 13usize)?.max(4));
    let times: Vec<f32> = (0..size).map(|k| k as f32 / size as f32).collect();
    for i in 0..steps {
        let grain = Tensor::random([size, 3, H / 2, W], Distribution::Normal(0.0, 1.0), &inner);
        let (after, off) = step(flow, &mut optimizer, guess(&net, given.clone(), &levels, &inner), levels.noise, grain, &times, 1e-4, &inner);
        flow = after;
        off.into_scalar::<f32>();
        if i == 2 { began = Instant::now(); }
    }
    let each = began.elapsed().as_secs_f64() / (steps - 3) as f64;
    let Out { guess, off, .. } = guess(&net, made_up(&mut rng, 1, H, W), &levels, &inner);
    let whole = walk(&flow.valid(), guess, off, levels.noise, usual_grain(H, &inner), 2).sum().into_scalar::<f32>();
    if !whole.is_finite() { return Err("the flow: no numbers come out".into()); }
    if each > args.number("most", f64::INFINITY)? { return Err(format!("the flow: {each:.1} seconds a step is too slow for a graphics card")); }
    println!("the flow works: {each:.2} seconds a step, some {:.0} steps an hour", 3600.0 / each);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use postcard_core::Mender;

    const SMALL: Widths = Widths { kind: Kind::UNet, received: false, ears: [8, 4], net: [8, 12, 16, 20], fine: 8 };

    /// The flow in Burn, here, and the one the page runs, in the core; both from one file.
    #[test]
    fn both_flows_are_the_same() {
        let (on, w, h, mut rng) = (Device::flex(), 64, 32, Rng(3));
        let path = std::env::temp_dir().join("postcard-flow.net");
        let net = Net::new(SMALL, Weights::Fresh, &on).weights();
        file::save(&path, SMALL, "a test", &net).unwrap();
        let alone = std::fs::read(&path).unwrap();
        assert!(Mender::from_bytes(&alone).unwrap().set_out(&[0; 4 * 64 * 32], &[0; 3].map(|_| vec![0; w * h]), w, h).is_none());
        assert!(file::load_flow(&path).unwrap().is_none());
        // The last layer starts at nought; here it must say something.
        let mut weights = Flow::new(SMALL.net, Weights::Fresh, &on).weights();
        let last = weights.len() - 2;
        weights[last].iter_mut().for_each(|w| *w = 0.1 * rng.normal() as f32);
        let levels: Vec<f32> = (0..LEVELS[0] * LEVELS[1]).map(|i| 0.3 / (1.0 + (i * 7 % 30) as f32)).collect();
        // Twice, as when training goes on: the new flow takes the place of the old one.
        for _ in 0..2 { file::save_flow(&path, &path, &file::Flow { widths: SMALL.net, steps: 3, off: levels.clone(), noise: 0.4, weights: weights.clone() }, "a test").unwrap(); }
        let whole = std::fs::read(&path).unwrap();
        assert_eq!(whole[..alone.len()], alone[..]);
        let kept = file::load_flow(&path).unwrap().unwrap();
        assert_eq!((kept.widths, kept.steps, kept.off, kept.noise), (SMALL.net, 3, levels.clone(), 0.4));
        assert_eq!(file::load(&path, SMALL).unwrap().1.len(), net.len());
        let mender = Mender::from_bytes(&whole).unwrap();
        assert!(Mender::from_bytes(&whole[..whole.len() - 2]).is_none(), "a file cut off is not taken");
        let mended: Vec<u8> = (0..4 * w * h).map(|i| (60 + (i / 40) % 130 + rng.below(20)) as u8).collect();
        let trust = [0; 3].map(|_| (0..w * h).map(|_| rng.below(256) as u8).collect::<Vec<u8>>());
        let mut way = mender.set_out(&mended, &trust, w, h).unwrap();
        assert!(mender.go_on(&mut way).is_none() && mender.go_on(&mut way).is_none());
        let ours = mender.go_on(&mut way).unwrap();
        let planes = |f: &dyn Fn(usize, usize) -> f32| Tensor::<4>::from_data(TensorData::new((0..3 * w * h).map(|i| f(i / (w * h), i % (w * h))).collect::<Vec<f32>>(), [1, 3, h, w]), &on);
        let grain = Tensor::from_data(TensorData::new(grain(3 * w * h), [1, 3, h, w]), &on);
        let flow = Flow::new(SMALL.net, Weights::Kept(kept.weights.into_iter()), &on);
        let guess = planes(&|c, i| f32::from(mended[4 * i + c]) / 127.5 - 1.0);
        let off = mend::off(&levels, &guess.clone().into_data().try_into_vec::<f32>().unwrap(), &trust.iter().flatten().map(|&t| f32::from(t) / 255.0).collect::<Vec<_>>(), w, h);
        let theirs = walk(&flow, guess, planes(&|c, i| off[c * w * h + i]), 0.4, grain, 3).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let most = (0..3 * w * h).map(|i| (f32::from(ours[4 * (i % (w * h)) + i / (w * h)]) - (theirs[i] + 1.0) * 127.5).abs()).fold(0f32, f32::max);
        assert!(most < 0.6, "apart by {most}");
        let changed = ours.iter().zip(&mended).filter(|(a, b)| a.abs_diff(**b) > 1).count();
        assert!(changed > w * h, "only {changed} dots changed");
    }

    /// Every layer of the flow learns, the network that it goes on from does not, and the way leads nearer.
    #[test]
    fn the_flow_learns() {
        let (on, h, w) = (Device::flex().autodiff(), 32, 64);
        let inner = on.clone().inner();
        let (net, levels) = (Net::new(SMALL, Weights::Fresh, &inner), Levels { off: vec![0.3; LEVELS[0] * LEVELS[1]], noise: 0.3 });
        let (mut flow, mut optimizer, mut rng, mut offs) = (Flow::new(SMALL.net, Weights::Fresh, &on), optimizer(), Rng(6), Vec::new());
        let (before, heard) = (flow.weights(), net.weights());
        let given = || {
            let mut rng = Rng(7);
            let sent: Vec<f32> = (0..3 * h * w).map(|i| if (i % w / 6 + i / w % h / 5) % 2 == 0 { 0.6 } else { -0.5 }).collect();
            let pictures = (0..9 * h * w).map(|i| if i < 6 * h * w { 0.5 * sent[i % sent.len()] } else { 2.0 * rng.unit() as f32 - 1.0 }).collect();
            Pieces { count: 1, h, w, sent, pictures, sound: vec![0.0; 3 * postcard_core::hear::EARS * h * w], dot: vec![0.43] }
        };
        for i in 0..80 {
            let grain = Tensor::from_data(TensorData::new((0..3 * h * w).map(|_| rng.normal() as f32).collect::<Vec<_>>(), [1, 3, h, w]), &inner);
            let (after, off) = step(flow, &mut optimizer, guess(&net, given(), &levels, &inner), levels.noise, grain, &[(i % 8) as f32 / 8.0 + 0.06], 3e-3, &inner);
            flow = after;
            offs.push(off.into_scalar::<f32>());
        }
        assert!(offs[72..].iter().sum::<f32>() < 0.4 * offs[..8].iter().sum::<f32>(), "{offs:?}");
        for (layer, (a, b)) in before.iter().zip(flow.weights()).enumerate() {
            let moved = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32;
            assert!(moved > 1e-4, "layer {layer} moved by {moved}");
        }
        assert_eq!(heard, net.weights());
        let Out { guess, off, sent } = guess(&net, given(), &levels, &inner);
        let far = |t: Tensor<4>| (t - sent.clone()).powi_scalar(2).mean().into_scalar::<f32>();
        let grain = Tensor::from_data(TensorData::new(grain(3 * h * w), [1, 3, h, w]), &inner);
        let (first, last) = (far(guess.clone()), far(walk(&flow.valid(), guess, off, levels.noise, grain, 8)));
        assert!(last < 0.6 * first, "from {first} to {last}");
    }

    /// How far off a dot is thought to be goes by trust and by what goes on around it, and comes from what was seen.
    #[test]
    fn how_far_off_is_learned() {
        let (on, h, w, n) = (Device::flex(), 64, 128, 64 * 128);
        let net = Net::new(SMALL, Weights::Fresh, &on);
        // Left not trusted, right trusted; above a clear sky, below a fence. Off by one of four amounts.
        let (bad, busy) = (|i: usize| i % w < w / 2, |i: usize| i % n / w >= h / 2);
        let amount = |i: usize| match (bad(i), busy(i)) { (true, true) => 0.4, (true, false) => 0.2, (false, true) => 0.1, (false, false) => 0.05 };
        let picture = |i: usize| ((if busy(i) && i % w % 2 == 0 { 0.4f32 } else { 0.0 } + 1.0) * 127.5).round() / 127.5 - 1.0;
        let sent: Vec<f32> = (0..3 * n).map(|i| picture(i) - amount(i)).collect();
        let pictures: Vec<f32> = (0..9 * n).map(|i| if i < 6 * n { picture(i % n) } else if bad(i) { -0.6 } else { 0.6 }).collect();
        let given = || Pieces { count: 1, h, w, sent: sent.clone(), pictures: pictures.clone(), sound: vec![0.0; 3 * postcard_core::hear::EARS * n], dot: vec![0.43] };
        let levels = Levels { off: levels(&net, std::iter::once(given()), &on), noise: 0.5 };
        let off = guess(&net, given(), &levels, &on).off.into_data().try_into_vec::<f32>().unwrap();
        for (x, y) in [(20, 10), (20, 50), (100, 10), (100, 50)] { let i = n + y * w + x; assert!((off[i] - amount(i)).abs() < 0.01, "at {x}, {y}: {} and not {}", off[i], amount(i)); }
        assert!(levels.off.iter().all(|&off| off >= 0.01));
    }
}
