//! What the sound says, for the network that decodes it.
//!
//! A picture as received has one brightness a dot, and whatever else the sound
//! held is lost by then: a second tone almost as strong, an echo, how clear the
//! tone was. Here it is kept: how strong each of 24 tones is at every dot of
//! every colour, through a short window, which tells where an edge is, a
//! middling one, and a long one, which tells a weak tone from noise. And for
//! each window the brightness that it hears.

use crate::baseband::{Baseband, CENTRE, FS, ms, near};
use crate::picture::{Picture, shade};
use std::f64::consts::TAU;

/// Numbers for each dot of each colour: 24 tones, and 3 brightnesses.
pub const EARS: usize = 27;
/// Samples in each window, and Hz between its tones: 4, 8 and 12 of them about
/// 1900 Hz. The longer the window, the finer it tells tones apart.
const WINDOWS: [(usize, f64); 3] = [(7, 300.0), (20, 120.0), (56, 80.0)];
/// Dots lie between samples, and in the quick modes are hardly longer than one:
/// windows are laid to this part of a sample.
const PARTS: usize = 16;
/// Samples to each side of a dot that the longest window can reach.
const REACH: usize = 29;

/// A window at one place between two samples, times each of its tones.
struct Ear {
    /// Its first sample, from the start of the stretch.
    first: usize,
    /// Its energy up to each sample.
    energy: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}
impl Ear {
    fn new(n: usize, tones: usize, apart: f64, part: f64, offset: f64) -> Self {
        let (middle, half) = (REACH as f64 + part, (n + 1) as f64 / 2.0);
        let first = (middle - half).floor() as usize + 1;
        let mut ear = Self { first, energy: vec![0.0], cos: Vec::new(), sin: Vec::new() };
        let mut sum = 0.0;
        for i in first..(middle + half).ceil() as usize {
            let g = 0.5 + 0.5 * (TAU * (i as f64 - middle) / (n + 1) as f64).cos();
            sum += g * g;
            ear.energy.push(sum as f32);
            for t in 0..tones {
                let f = 1900.0 + (t as f64 - (tones - 1) as f64 / 2.0) * apart + offset;
                let (s, c) = (-TAU * (f - CENTRE) / FS * i as f64).sin_cos();
                ear.cos.push((g * c) as f32);
                ear.sin.push((g * s) as f32);
            }
        }
        ear
    }

    /// How far every tone stands above the noise in the samples `from` up to
    /// `to` of a stretch: 16 is a doubling.
    #[inline]
    fn hear<const T: usize>(&self, re: &[f32], im: &[f32], from: usize, to: usize, floor: f32) -> [f32; T] {
        let (a, b) = (from.max(self.first), to.min(self.first + self.energy.len() - 1));
        if a >= b {
            return [0.0; T];
        }
        let (mut x, mut y) = ([0f32; T], [0f32; T]);
        let (i, j) = (a - self.first, b - self.first);
        let tones = self.cos[i * T..j * T].chunks_exact(T).zip(self.sin[i * T..j * T].chunks_exact(T));
        for ((&p, &q), (c, s)) in re[a..b].iter().zip(&im[a..b]).zip(tones) {
            for t in 0..T {
                x[t] += p * c[t] - q * s[t];
                y[t] += p * s[t] + q * c[t];
            }
        }
        let noise = floor * (self.energy[j] - self.energy[i]).max(1e-3);
        std::array::from_fn(|t| 16.0 * (1.0 + (x[t] * x[t] + y[t] * y[t]) / noise).log2())
    }
}

/// The brightness of the strongest tone, by a parabola through it and those beside it.
fn strongest(told: &[f32], apart: f64) -> f64 {
    let top = (1..told.len()).fold(0, |top, t| if told[t] > told[top] { t } else { top });
    let k = top.clamp(1, told.len() - 2);
    let [l, c, r] = [told[k - 1], told[k], told[k + 1]].map(f64::from);
    let d = l - 2.0 * c + r;
    let at = if d < 0.0 { k as f64 + 0.5 * (l - r) / d } else { top as f64 };
    let tone = at.clamp(top as f64 - 0.5, top as f64 + 0.5);
    shade(1900.0 + (tone - (told.len() - 1) as f64 / 2.0) * apart)
}

/// For each row and red, green and blue, `EARS` lines of a number a dot.
pub(crate) fn hear(p: &Picture, band: &Baseband) -> Vec<u8> {
    let w = p.mode.width;
    let ears: Vec<[Ear; 3]> = (0..PARTS)
        .map(|part| std::array::from_fn(|i| Ear::new(WINDOWS[i].0, 4 * (i + 1), WINDOWS[i].1, part as f64 / PARTS as f64, p.offset)))
        .collect();
    let mut out = vec![0u8; p.mode.height * 3 * EARS * w];
    let (mut re, mut im) = ([0f32; 2 * REACH + 2], [0f32; 2 * REACH + 2]);
    for (i, lines) in out.chunks_exact_mut(EARS * w).enumerate().take(3 * p.line) {
        let (k, scan) = (i / 3, p.mode.scan(['R', 'G', 'B'][i % 3]));
        let (at, len) = (p.line_at(k) + ms(scan.at), ms(scan.len) * p.stretch());
        let good = p.clean_at(k).clamp(0.02, 0.995);
        let floor = ((1.0 - good) * band.power(near(at), (at + len).ceil() as i64, 2) / 0.45).max(1e-20) as f32;
        for x in 0..w {
            let place = near((at + (x as f64 + 0.5) * len / w as f64) * PARTS as f64);
            let from = place.div_euclid(PARTS as i64) - REACH as i64;
            if !band.holds(from, re.len()) {
                continue;
            }
            for (i, (a, b)) in re.iter_mut().zip(&mut im).enumerate() {
                (*a, *b) = band.get(from + i as i64);
            }
            // What lies outside the scan is sync or another colour.
            let (a, b) = ((at.ceil() as i64 - from).max(0) as usize, ((at + len).floor() as i64 + 1 - from).max(0) as usize);
            let [short, middling, long] = &ears[place.rem_euclid(PARTS as i64) as usize];
            let (short, middling, long) = (short.hear::<4>(&re, &im, a, b, floor), middling.hear::<8>(&re, &im, a, b, floor), long.hear::<12>(&re, &im, a, b, floor));
            let told: [&[f32]; 3] = [&short, &middling, &long];
            for (ear, v) in told.iter().copied().flatten().enumerate() {
                lines[ear * w + x] = *v as u8;
            }
            for (i, told) in told.into_iter().enumerate() {
                lines[(24 + i) * w + x] = strongest(told, WINDOWS[i].1).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every window makes a steady tone the brightness it is, wherever between two samples the dot lies.
    #[test]
    fn a_tone_is_heard_where_it_is() {
        fn heard<const T: usize>(window: usize, part: usize, re: &[f32], im: &[f32]) -> f64 {
            let (n, apart) = WINDOWS[window];
            strongest(&Ear::new(n, T, apart, part as f64 / PARTS as f64, 0.0).hear::<T>(re, im, 0, re.len(), 1e-3), apart)
        }
        for part in 0..PARTS {
            for f in [1520.0, 1900.0, 2180.0] {
                let (re, im): (Vec<f32>, Vec<f32>) = (0..2 * REACH + 2).map(|i| {
                    let (s, c) = (TAU * (f - CENTRE) / FS * i as f64).sin_cos();
                    (c as f32, s as f32)
                }).unzip();
                let all = [heard::<4>(0, part, &re, &im), heard::<8>(1, part, &re, &im), heard::<12>(2, part, &re, &im)];
                assert!(all.iter().all(|v| (v - shade(f)).abs() < 5.0), "{f} Hz, brightness {:.1}, heard as {all:.1?}", shade(f));
            }
        }
    }
}
