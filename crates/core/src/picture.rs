//! A picture on its way in: where its lines are, and what is on them.

use crate::baseband::{Baseband, CENTRE, FS, ms, near};
use crate::modes::{Kind, Mode};
use std::f64::consts::TAU;
use std::ops::Range;

/// Brightnesses told apart: tones from 1475 to 2325 Hz, 25 Hz apart.
pub const TONES: usize = 35;
const FIRST: f64 = 1475.0;
const APART: f64 = 25.0;
const LONGEST: usize = 60;

/// A tone, by its place among the tones, as brightness from 0 to 255.
pub fn brightness(tone: f64) -> f64 {
    shade(FIRST + tone * APART)
}
/// Hz as brightness.
pub fn shade(f: f64) -> f64 {
    (f - 1500.0) * 255.0 / 800.0
}

/// A Hann window.
pub struct Window {
    pub w: Vec<f32>,
    pub energy: f64,
}

pub struct Windows(Vec<Window>);
impl Windows {
    pub fn new() -> Self {
        Self([6usize, 8, 11, 15, 21, 30, 42, 60].iter().map(|&n| {
            let w: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (TAU * (i + 1) as f64 / (n + 1) as f64).cos()) as f32).collect();
            let energy = w.iter().map(|&v| f64::from(v * v)).sum();
            Window { w, energy }
        }).collect())
    }
    /// How long a window, by signal to noise in the whole band (dB) and by the
    /// samples in a dot. Measured: the length that gave the truest picture.
    pub fn fitting(&self, db: f64, dot: f64) -> &Window {
        let n = (15.0 * (dot / 2.7).powf(0.35) * 2f64.powf((14.0 - db) / 9.0)).clamp(6.0, 60.0);
        let off = |w: &Window| (w.w.len() as f64 / n).ln().abs();
        self.0.iter().min_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or(&self.0[0])
    }
}

/// The tones as waves, for a sender that is `offset` Hz off tune.
pub struct Tones {
    offset: f64,
    /// `cos[i * TONES + tone]`: all tones at one moment side by side.
    cos: Vec<f32>,
    sin: Vec<f32>,
}
impl Tones {
    pub fn new(offset: f64) -> Self {
        let (mut cos, mut sin) = (vec![0.0; LONGEST * TONES], vec![0.0; LONGEST * TONES]);
        for tone in 0..TONES {
            let w = -TAU * (FIRST + tone as f64 * APART + offset - CENTRE) / FS;
            for i in 0..LONGEST {
                let (s, c) = (w * i as f64).sin_cos();
                cos[i * TONES + tone] = c as f32;
                sin[i * TONES + tone] = s as f32;
            }
        }
        Self { offset, cos, sin }
    }
    pub fn keep(&mut self, offset: f64) {
        if self.offset != offset {
            *self = Self::new(offset);
        }
    }
    /// The power of every tone in a stretch, all tones at once.
    pub fn powers(&self, stretch: &[(f32, f32)]) -> [f32; TONES] {
        let (mut x, mut y) = ([0f32; TONES], [0f32; TONES]);
        for (&(a, b), (c, s)) in stretch.iter().zip(self.cos.chunks_exact(TONES).zip(self.sin.chunks_exact(TONES))) {
            for t in 0..TONES {
                x[t] += a * c[t] - b * s[t];
                y[t] += a * s[t] + b * c[t];
            }
        }
        std::array::from_fn(|t| x[t] * x[t] + y[t] * y[t])
    }
}

/// Places looked at about an edge of a sync pulse, a sample apart.
const PLACES: usize = 33;
type Places = [f64; PLACES];

/// What stands between two places.
fn read(row: &Places, x: f64) -> f64 {
    let (i, g) = (x.floor() as usize, x - x.floor());
    row[i] * (1.0 - g) + row[(i + 1).min(PLACES - 1)] * g
}
/// Adds a row that lies `off` places late, less than one either way.
fn add(sum: &mut Places, row: &Places, off: f64, part: f64) {
    for (j, sum) in sum.iter_mut().enumerate().take(PLACES - 1).skip(1) {
        *sum += part * read(row, j as f64 + off);
    }
}

/// How far from the middle place a pulse starts: where a little earlier and a
/// little later are equally strong. The top itself is too flat to tell, and at
/// any one distance the tone beside the pulse has a say; over many it cancels.
fn balance(sum: &Places) -> Option<f64> {
    let rises = |s: f64| { let x = (PLACES / 2) as f64 + s; (1..=12).map(f64::from).map(|d| read(sum, x + d) - read(sum, x - d)).sum::<f64>() > 0.0 };
    let (mut low, mut high) = (-4.0, 4.0);
    if !rises(low) || rises(high) {
        return None;
    }
    for _ in 0..12 {
        let s = 0.5 * (low + high);
        if rises(s) { low = s } else { high = s }
    }
    Some(0.5 * (low + high))
}

/// Where `balance` puts a perfect pulse that starts at nought. Not at nought: a
/// window is whole samples long, and the two sides of a pulse need not be alike.
fn lean(mode: &Mode) -> f64 {
    let (window, half) = (near(ms(mode.sync_len)) as usize, (PLACES / 2) as i64);
    let mut sum = [0f64; PLACES];
    // Every brightness that may stand beside it, and starts between two samples.
    for (level, part) in (0..5).flat_map(|l| (0..4).map(move |p| (f64::from(l), f64::from(p) / 4.0))) {
        // Hz above the sync tone, by the time since the pulse began.
        let tone = |t: f64| {
            let at = (mode.sync_at + t).rem_euclid(mode.period);
            if (0.0..mode.sync_len).contains(&t) { 0.0 }
            else if mode.scans.iter().any(|s| (s.at..s.at + s.len).contains(&at)) { 300.0 + 200.0 * level }
            else { 300.0 }
        };
        let mut phase = 0f64;
        let wave: Vec<(f64, f64)> = (-half..=half + window as i64).map(|i| {
            phase += TAU * tone((i as f64 + part - 0.5) * 1000.0 / FS) / FS; // on the way here from the last
            phase.sin_cos()
        }).collect();
        let row: Places = std::array::from_fn(|j| {
            let (x, y) = wave[j..j + window].iter().fold((0.0, 0.0), |(x, y), (a, b)| (x + a, y + b));
            x * x + y * y
        });
        add(&mut sum, &row, -part, 1.0);
    }
    balance(&sum).unwrap_or(0.0)
}

/// Whether a colour runs right up to the sync, with a steady tone after it.
fn abuts(mode: &Mode) -> bool {
    let before = if mode.sync_at > 0.0 { mode.sync_at } else { mode.period };
    let after = mode.sync_at + mode.sync_len;
    mode.scans.iter().any(|s| (s.at + s.len - before).abs() < 0.1) && !mode.scans.iter().any(|s| (after..after + 1.4).contains(&s.at))
}

#[derive(Clone)]
struct DrawnWith {
    t0: f64,
    slope: f64,
    offset: f64,
    flip: bool,
    jumps: Vec<f64>,
}

pub struct Picture {
    pub mode: &'static Mode,
    pub start: f64,
    /// Hz the sender is above us.
    pub offset: f64,
    /// Begun part-way, by the rhythm of its lines.
    pub joined: bool,
    pub held: bool,
    pub known: usize,
    t0: f64,
    /// Samples a line that the sender's clock is slow by.
    pub slope: f64,
    /// Samples that each line is displaced by where sound was lost.
    jumps: Vec<f64>,
    /// Lines so far.
    pub line: usize,
    drawn_with: Option<DrawnWith>,
    /// The sync tone's share of the power at each line.
    pub shares: Vec<f64>,
    pub flip: f64,
    /// How late a pulse seems to start, in samples.
    lean: f64,
    abuts: bool,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    pub out: Vec<u8>,
    pub tones: Tones,
}

/// The Dayton paper's (ITU 601) scaling.
pub fn colour(y: f64, u: f64, v: f64) -> [u8; 3] {
    let (y, u, v) = (1.16438 * (y - 16.0), u - 128.0, v - 128.0);
    [y + 1.59603 * v, y - 0.39176 * u - 0.81297 * v, y + 2.01723 * u].map(|c| c.round().clamp(0.0, 255.0) as u8)
}

impl Picture {
    pub fn new(mode: &'static Mode, start: f64, offset: f64, joined: bool) -> Self {
        let cells = mode.width * mode.height;
        Self {
            mode, start, offset, joined, held: false, known: 0, t0: start, slope: 0.0, jumps: Vec::new(), line: 0, drawn_with: None,
            shares: Vec::new(), flip: 0.0, lean: lean(mode), abuts: abuts(mode), y: vec![0; cells], u: vec![128; cells], v: vec![128; cells],
            out: [0, 0, 0, 255].repeat(cells), tones: Tones::new(offset),
        }
    }

    fn jump_at(&self, k: usize) -> f64 {
        self.jumps.get(k).or(self.jumps.last()).copied().unwrap_or(0.0)
    }
    /// Where line `k` starts.
    pub fn line_at(&self, k: usize) -> f64 {
        self.t0 + k as f64 * (ms(self.mode.period) + self.slope) + self.jump_at(k)
    }
    fn sync_at(&self, k: usize) -> f64 {
        self.line_at(k) + ms(self.mode.sync_at)
    }

    /// Audio can lose or repeat a few milliseconds, and every line after that
    /// is displaced. The likeliest course of the pulses is found (Viterbi) in
    /// which staying put is free and a jump must be paid for by several lines.
    fn leaps(&mut self, band: &Baseband, n: usize) {
        const STEP: usize = 2;
        const COST: f64 = 2.0;
        if n < 16 {
            return;
        }
        let window = near(ms(self.mode.sync_len)) as usize;
        let half = near(ms(30.0).min(0.2 * ms(self.mode.period)) / STEP as f64) as usize;
        let places = 2 * half + 1;
        self.jumps.clear();
        let mut seen = vec![0f32; n * places];
        for (k, row) in seen.chunks_exact_mut(places).enumerate() {
            band.around(self.sync_at(k), half, STEP, window, 1200.0 + self.offset, row);
        }
        let best = |v: &[f64]| (1..places).fold(0, |top, j| if v[j] > v[top] { j } else { top });
        let mut came = vec![0usize; n * places];
        let mut v: Vec<f64> = (0..places).map(|j| f64::from(seen[j]) - if j == half { 0.0 } else { COST }).collect();
        for k in 1..n {
            let top = best(&v);
            v = (0..places).map(|j| {
                let stay = v[j] >= v[top] - COST;
                came[k * places + j] = if stay { j } else { top };
                (if stay { v[j] } else { v[top] - COST }) + f64::from(seen[k * places + j])
            }).collect();
        }
        let mut j = best(&v);
        let mut course = vec![0f64; n];
        for k in (0..n).rev() {
            course[k] = (j as f64 - half as f64) * STEP as f64;
            j = came[k * places + j];
        }
        // A step of a sample or two is not a jump but the line not yet drawn quite true.
        if course.windows(2).any(|p| (p[1] - p[0]).abs() >= ms(1.0)) {
            self.jumps = course;
        }
    }

    /// The line and the jumps are found in turn: each is clearer without the other.
    pub fn settle(&mut self, band: &mut Baseband, n: usize) {
        self.fit(band, n);
        self.leaps(band, n);
        if !self.jumps.is_empty() {
            self.fit(band, n);
            self.leaps(band, n);
            self.fit(band, n);
        }
    }

    /// A straight line through the sync pulses of the first `n` lines: the pair
    /// (start, slope) under which the sync tone is strongest in all of them.
    pub fn fit(&mut self, band: &mut Baseband, n: usize) {
        if n < 3 {
            return;
        }
        let period = ms(self.mode.period);
        let window = near(ms(self.mode.sync_len)) as usize;
        let step = if window > 60 { 4 } else { 2 };
        let (about, far) = (if self.joined { 40.0 } else { 54.0 }, (0.0008 * period * n as f64).ceil());
        let middle = ((about + far) / step as f64).ceil() as usize;
        let places = 2 * middle + 1;
        let mut seen = vec![0f32; n * places];
        for (k, row) in seen.chunks_exact_mut(places).enumerate() {
            let at = self.start + k as f64 * period + self.jump_at(k) + ms(self.mode.sync_at);
            band.around(at, middle, step, window, 1200.0 + self.offset, row);
        }
        // Shifted by `a` at the first line and by `a + total` at the last.
        let value = |a: f64, total: f64| {
            let d = total / (n - 1) as f64;
            let mut sum = 0f64;
            for (k, row) in seen.chunks_exact(places).enumerate() {
                let x = middle as f64 + a + d * k as f64;
                let i = x.floor();
                if i < 0.0 || i as usize + 1 >= places {
                    continue;
                }
                let (g, i) = ((x - i) as f32, i as usize);
                sum += f64::from(row[i] * (1.0 - g) + row[i + 1] * g);
            }
            sum / n as f64 - 0.03 * (total * step as f64).abs() / (far + 1.0)
        };
        let mut top = (-1f64, 0f64, 0f64);
        let (reach, tilt) = ((about / step as f64).floor() as i64, if n < 6 { 0 } else { (far / step as f64).floor() as i64 });
        // All shifts of one slope at once: they look at the rows side by side.
        let shifts = (2 * reach + 1) as usize;
        let mut sums = vec![0f64; shifts];
        for d in -tilt..=tilt {
            sums.fill(0.0);
            for (k, row) in seen.chunks_exact(places).enumerate() {
                let x = (middle as i64 - reach) as f64 + d as f64 / (n - 1) as f64 * k as f64;
                let (g, i) = ((x - x.floor()) as f32, x.floor() as i64);
                if i < 0 || i as usize + 1 >= places {
                    continue;
                }
                let row = &row[i as usize..];
                for (sum, pair) in sums.iter_mut().zip(row.windows(2)) {
                    *sum += f64::from(pair[0] * (1.0 - g) + pair[1] * g);
                }
            }
            for (a, sum) in sums.iter().enumerate() {
                let v = sum / n as f64 - 0.03 * (d as f64 * step as f64).abs() / (far + 1.0);
                if v > top.0 {
                    top = (v, (a as i64 - reach) as f64, d as f64);
                }
            }
        }
        for g in [0.5, 0.5, 0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625] {
            let from = top;
            for a in [-g, 0.0, g] {
                for d in if n < 6 { [0.0; 3] } else { [-g, 0.0, g] } {
                    let v = value(from.1 + a, from.2 + d);
                    if v > top.0 {
                        top = (v, from.1 + a, from.2 + d);
                    }
                }
            }
        }
        if top.0 < 0.12 {
            return; // nothing to hold on to
        }
        self.t0 = near(self.start) as f64 + top.1 * step as f64;
        self.slope = top.2 * step as f64 / (n - 1) as f64;
        self.polish(band, n, window);
        if self.joined {
            self.tune(band, n, window);
        }
    }

    /// `fit` lands on places a sample or two apart, which is up to a dot or more.
    /// This finds the lines to a small part of a sample.
    fn polish(&mut self, band: &Baseband, n: usize, window: usize) {
        if n >= 32 {
            let (late, tilt) = self.straighten(band, n, window);
            self.t0 += late;
            self.slope += tilt;
        }
        // Twice: the second time what is looked at lies where it should.
        for _ in 0..2 {
            let Some(late) = self.late_by_end(band, n).or_else(|| self.late_by_middle(band, n, window)) else { return };
            self.t0 += late;
        }
    }

    /// How late the first line is, and how much later each is than the last: the
    /// line on which the pulses balance best, all of them at once. Where a path
    /// fades or echoes a few lines are far off; they must not tilt the picture,
    /// so clear pulses count for more and none can pull harder than another.
    fn straighten(&self, band: &Baseband, n: usize, window: usize) -> (f64, f64) {
        const FAR: usize = 8; // looked for, in samples either way
        const WIDE: usize = 12; // and what is weighed about each place
        const MIDDLE: usize = FAR + 2;
        let mut row = [0f32; 2 * (MIDDLE + WIDE) + 1];
        let rows: Vec<([f64; 2 * MIDDLE + 1], f64)> = (0..n).map(|k| {
            let at = self.sync_at(k);
            row.fill(0.0);
            band.around(at, MIDDLE + WIDE, 1, window, 1200.0 + self.offset, &mut row);
            // Highest where both sides weigh the same, which is `balance` again.
            let weighed = |j: usize| row[j..=j + 2 * WIDE].iter().enumerate().map(|(d, &v)| (WIDE + 1 - d.abs_diff(WIDE)) as f64 * f64::from(v)).sum::<f64>();
            (std::array::from_fn(|j| weighed(j).powi(2)), at - near(at) as f64)
        }).collect();
        // Shifted by `a` at the middle line, and by `total` more at the last than at the first.
        let value = |a: f64, total: f64| rows.iter().enumerate().map(|(k, (row, off))| {
            let x = MIDDLE as f64 + off + a + total * (k as f64 / (n - 1) as f64 - 0.5);
            let (i, g) = (x.floor() as usize, x - x.floor());
            let [p, q, r, s] = [row[i - 1], row[i], row[i + 1], row[i + 2]];
            q + 0.5 * g * (r - p + g * (2.0 * p - 5.0 * q + 4.0 * r - s + g * (3.0 * (q - r) + s - p)))
        }).sum::<f64>();
        let mut top = (value(0.0, 0.0), 0f64, 0f64);
        for g in [2.0, 2.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625] {
            let from = top;
            for (a, total) in [-g, 0.0, g].into_iter().flat_map(|a| [-2.0 * g, 0.0, 2.0 * g].map(|t| (from.1 + a, from.2 + t))) {
                if a.abs() + 0.5 * total.abs() <= FAR as f64 {
                    let v = value(a, total);
                    if v > top.0 {
                        top = (v, a, total);
                    }
                }
            }
        }
        (top.1 - 0.5 * top.2, top.2 / (n - 1) as f64)
    }

    /// How many samples late the first `n` lines are, by their sync pulses as a whole.
    fn late_by_middle(&self, band: &Baseband, n: usize, window: usize) -> Option<f64> {
        let (mut sum, mut row) = ([0f64; PLACES], [0f32; PLACES]);
        for k in 0..n {
            let at = self.sync_at(k);
            band.around(at, PLACES / 2, 1, window, 1200.0 + self.offset, &mut row);
            add(&mut sum, &row.map(f64::from), at - near(at) as f64, 1.0);
        }
        balance(&sum).map(|s| s - self.lean)
    }

    /// The same by the end of the pulse, where 1200 Hz becomes 1500. For modes
    /// in which a colour runs right up to the sync: where the pulse seems to
    /// begin depends on the picture then, but its end is always the same.
    fn late_by_end(&self, band: &Baseband, n: usize) -> Option<f64> {
        if !self.abuts {
            return None;
        }
        const HALF: usize = PLACES / 2;
        let (sin, cos) = (-TAU * (1350.0 + self.offset - CENTRE) / FS).sin_cos();
        let mut sum = [0f64; PLACES];
        for k in 0..n {
            let at = self.sync_at(k) + ms(self.mode.sync_len);
            let from = near(at) - HALF as i64;
            if !band.holds(from - 1, PLACES + 1) {
                continue;
            }
            // The turn from each sample to the next: one way at 1200 Hz, the other at 1500.
            let row: Places = std::array::from_fn(|j| {
                let ((a, b), (c, d)) = (band.get(from + j as i64), band.get(from + j as i64 - 1));
                let [a, b, c, d] = [a, b, c, d].map(f64::from);
                (a * c + b * d) * sin + (b * c - a * d) * cos
            });
            let loud = band.power(from, from + PLACES as i64, 1) + 1e-20;
            add(&mut sum, &row, at - near(at) as f64, 1.0 / loud);
        }
        let mean = |r: Range<usize>| { let n = r.len() as f64; sum[r].iter().sum::<f64>() / n };
        let (before, after) = (mean(HALF - 14..HALF - 4), mean(HALF + 4..HALF + 8));
        let level = 0.5 * (before + after);
        if after <= before {
            return None;
        }
        let i = (HALF - 4..HALF + 5).find(|&i| sum[i] <= level && sum[i + 1] > level)?;
        // A turn lies half-way between its two samples.
        Some(i as f64 + (level - sum[i]) / (sum[i + 1] - sum[i]) - HALF as f64 - 0.5)
    }

    /// Off tune by how much, from the sync tone itself: 1200 Hz is where it
    /// belongs. A short window hears further off tune.
    pub fn tune(&mut self, band: &mut Baseband, n: usize, window: usize) {
        let places: Vec<i64> = (0..n).map(|k| near(self.sync_at(k))).collect();
        let mut sum = |f: f64| places.iter().map(|&at| band.share(at, window, f)).sum::<f64>();
        let mut f = 1200.0 + (self.offset / 5.0).round() * 5.0;
        let mut v = sum(f);
        for d in [40.0, 20.0, 10.0, 5.0] {
            loop {
                let before = f;
                for s in [-d, d] {
                    if (f + s - 1200.0).abs() > 220.0 {
                        continue;
                    }
                    let w = sum(f + s);
                    if w > v {
                        (v, f) = (w, f + s);
                    }
                }
                if f == before {
                    break;
                }
            }
        }
        self.offset = f - 1200.0;
    }

    /// The signal's share of the power about line `k`.
    pub fn clean_at(&self, k: usize) -> f64 {
        let near = &self.shares[k.saturating_sub(5).min(self.shares.len())..(k + 6).min(self.shares.len())];
        if near.is_empty() { 0.5 } else { near.iter().sum::<f64>() / near.len() as f64 }
    }
    pub fn measure(&mut self, band: &mut Baseband, k: usize) {
        let window = near(ms(self.mode.sync_len)) as usize - 2;
        let share = band.share(near(self.sync_at(k)) + 1, window, 1200.0 + self.offset);
        if k < self.shares.len() { self.shares[k] = share } else { self.shares.push(share) }
    }
    /// How much longer than ours the sender's milliseconds are.
    pub fn stretch(&self) -> f64 {
        1.0 + self.slope / ms(self.mode.period)
    }

    /// One scan's brightness, dot by dot: the strongest tone under a window
    /// about the dot. The noisier the line, the longer the window and the more
    /// the answer leans on every tone it might have been, not on the top one.
    fn scan(&self, band: &Baseband, at: f64, len: f64, noise: f64, window: &Window) -> Vec<u8> {
        let (width, n) = (self.mode.width, window.w.len());
        let dot = len / width as f64;
        let gamma = 1.0 / (noise * window.energy).max(1e-20);
        let mut stretch = vec![(0f32, 0f32); n];
        (0..width).map(|x| {
            // Kept inside the scan: what is beside it is sync, not picture.
            let from = near((at + (x as f64 + 0.5) * dot - (n - 1) as f64 / 2.0).min(at + len - n as f64 + 1.0).max(at));
            if !band.holds(from, n) {
                return 0;
            }
            for (i, (s, w)) in stretch.iter_mut().zip(&window.w).enumerate() {
                let (a, b) = band.get(from + i as i64);
                *s = (a * w, b * w);
            }
            let power = self.tones.powers(&stretch);
            let top = (1..TONES).fold(0, |top, t| if power[t] > power[top] { t } else { top });
            let mut tone = top as f64;
            if top > 0 && top < TONES - 1 {
                let [l, c, r] = [power[top - 1], power[top], power[top + 1]].map(f64::from);
                let d = l - 2.0 * c + r;
                if d < 0.0 {
                    tone += 0.5 * (l - r) / d;
                }
            }
            let (mut s0, mut s1, mut s2) = (0f64, 0f64, 0f64);
            for (t, &p) in power.iter().enumerate() {
                let p = (f64::from(p - power[top]) * gamma).exp();
                let t = t as f64;
                (s0, s1, s2) = (s0 + p, s1 + p * t, s2 + p * t * t);
            }
            let mean = s1 / s0;
            let lean = ((s2 / s0 - mean * mean).max(0.0).sqrt() - 1.0).clamp(0.0, 1.0);
            brightness(tone * (1.0 - lean) + mean * lean).round().clamp(0.0, 255.0) as u8
        }).collect()
    }

    /// Draw line `k`; the rows that changed.
    pub fn draw(&mut self, band: &Baseband, windows: &Windows, k: usize) -> (usize, usize) {
        let (mode, at, w) = (self.mode, self.line_at(k), self.mode.width);
        let (y, base) = (k * mode.rows, k * mode.rows * w);
        self.tones.keep(self.offset);
        let good = self.clean_at(k).clamp(0.02, 0.999);
        let noise = (1.0 - good) * band.power(near(at), near(at + ms(mode.period)), 3) / 0.45;
        let db = 10.0 * (good / (1.0 - good)).log10();
        let scans: Vec<Vec<u8>> = mode.scans.iter().map(|s| {
            let len = ms(s.len) * self.stretch();
            self.scan(band, at + ms(s.at), len, noise, windows.fitting(db, len / w as f64))
        }).collect();
        let of = |channel: char| &scans[mode.scans.iter().position(|s| s.channel == channel).unwrap_or(0)];
        match mode.kind {
            Kind::Rgb => {
                for (c, channel) in "RGB".chars().enumerate() {
                    for (x, &v) in of(channel).iter().enumerate() {
                        self.out[4 * (base + x) + c] = v;
                    }
                }
                (y, 1)
            }
            Kind::Yuv => {
                self.y[base..base + w].copy_from_slice(of('Y'));
                self.u[base..base + w].copy_from_slice(of('U'));
                self.v[base..base + w].copy_from_slice(of('V'));
                self.paint(y, 1)
            }
            Kind::Pd => {
                self.y[base..base + w].copy_from_slice(of('Y'));
                self.y[base + w..base + 2 * w].copy_from_slice(of('Z'));
                for row in [base, base + w] {
                    self.u[row..row + w].copy_from_slice(of('U'));
                    self.v[row..row + w].copy_from_slice(of('V'));
                }
                self.paint(y, 2)
            }
            Kind::R36 => {
                // Red on one line, blue on the next.
                self.y[base..base + w].copy_from_slice(of('Y'));
                let second = (k + usize::from(self.flipped())) % 2 == 1;
                let plane = if second { &mut self.u } else { &mut self.v };
                let rows = if second { y.checked_sub(1).map_or(y..y + 1, |first| first..y + 1) } else { y..(y + 2).min(mode.height) };
                for row in rows.clone() {
                    plane[row * w..(row + 1) * w].copy_from_slice(of('C'));
                }
                self.paint(rows.start, rows.len())
            }
        }
    }
    /// Robot 36, joined part-way, may start with the blue line.
    pub fn flipped(&self) -> bool {
        self.joined && self.flip < 0.0
    }
    fn paint(&mut self, y: usize, rows: usize) -> (usize, usize) {
        for i in y * self.mode.width..(y + rows) * self.mode.width {
            let rgb = colour(self.y[i].into(), self.u[i].into(), self.v[i].into());
            self.out[4 * i..4 * i + 3].copy_from_slice(&rgb);
        }
        (y, rows)
    }

    /// Everything so far, with what is known now; drawn only if there are windows for it.
    pub fn again(&mut self, band: &mut Baseband, windows: Option<&Windows>) {
        for k in 0..self.line {
            self.measure(band, k);
        }
        if let Some(windows) = windows {
            for k in 0..self.line {
                self.draw(band, windows, k);
            }
        }
        self.drawn_with = Some(DrawnWith { t0: self.t0, slope: self.slope, offset: self.offset, flip: self.flipped(), jumps: self.jumps.clone() });
    }
    /// Whether what was drawn is now known to be out of place.
    pub fn moved(&self) -> bool {
        let Some(then) = &self.drawn_with else { return true };
        let jump = |k: usize| then.jumps.get(k).or(then.jumps.last()).copied().unwrap_or(0.0);
        if (0..self.line).step_by(4).any(|k| (self.jump_at(k) - jump(k)).abs() > 2.0) {
            return true;
        }
        let dot = ms(self.mode.scans[0].len) / self.mode.width as f64;
        let start = self.t0 - then.t0;
        let off = start.abs().max((start + self.line as f64 * (self.slope - then.slope)).abs());
        off > (0.5 * dot).max(0.7) || (self.offset - then.offset).abs() > 6.0 || self.flipped() != then.flip
    }
}
