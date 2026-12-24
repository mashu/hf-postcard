//! Audio at any rate, shifted down by 1750 Hz and brought to 6000 complex
//! samples a second. All of a picture is kept, so that its rows can be drawn
//! again once the transmitter's clock is known better.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// Complex samples a second.
pub const FS: f64 = 6000.0;
/// The audio frequency that lands on nought.
pub const CENTRE: f64 = 1750.0;
/// 699 seconds of samples; the longest mode takes 407.
const SIZE: usize = 1 << 22;
const PHASES: usize = 32;

/// Milliseconds as samples.
pub fn ms(t: f64) -> f64 {
    t * FS / 1000.0
}
/// To the nearest whole number, halves upward.
pub fn near(x: f64) -> i64 {
    (x + 0.5).floor() as i64
}

/// Sum of products, in eight lanes that the compiler can do at once.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = a8.remainder().iter().zip(b8.remainder()).map(|(x, y)| x * y).sum();
    let mut lanes = [0f32; 8];
    for (x, y) in a8.zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + rest
}

pub struct Baseband {
    re: Vec<f32>,
    im: Vec<f32>,
    /// Samples so far.
    pub have: i64,
    rate: f64,
    taps: usize,
    bank: Vec<Vec<f32>>,
    ratio: f64,
    past_re: Vec<f32>,
    past_im: Vec<f32>,
    past_at: usize,
    heard: f64,
    next: f64,
    phase: f64,
    turn: f64,
    tones: HashMap<(u32, usize), (Vec<f32>, Vec<f32>)>,
    seg_re: Vec<f32>,
    seg_im: Vec<f32>,
}

impl Baseband {
    pub fn new() -> Self {
        Self {
            re: vec![0.0; SIZE], im: vec![0.0; SIZE], have: 0, rate: 0.0, taps: 0, bank: Vec::new(), ratio: 1.0,
            past_re: Vec::new(), past_im: Vec::new(), past_at: 0, heard: 0.0, next: 0.0, phase: 0.0, turn: 0.0,
            tones: HashMap::new(), seg_re: Vec::new(), seg_im: Vec::new(),
        }
    }

    pub fn forget_rate(&mut self) {
        self.rate = 0.0;
    }

    fn set_rate(&mut self, rate: f64) {
        self.rate = rate;
        self.ratio = rate / FS;
        self.turn = -TAU * CENTRE / rate;
        self.phase = 0.0;
        self.taps = (0.0052 * rate).ceil() as usize | 1;
        let (middle, cut) = ((self.taps - 1) as f64 / 2.0, 1350.0 / rate);
        self.bank = (0..=PHASES)
            .map(|p| {
                let h: Vec<f64> = (0..self.taps)
                    .map(|i| {
                        let x = i as f64 - middle - p as f64 / PHASES as f64;
                        let u = x / (middle + 1.0);
                        let w = if u.abs() < 1.0 { 0.54 + 0.46 * (PI * u).cos() } else { 0.0 };
                        w * if x.abs() < 1e-9 { 2.0 * cut } else { (TAU * cut * x).sin() / (PI * x) }
                    })
                    .collect();
                let sum: f64 = h.iter().sum();
                h.iter().map(|v| (v / sum) as f32).collect()
            })
            .collect();
        self.past_re = vec![0.0; 2 * self.taps];
        self.past_im = vec![0.0; 2 * self.taps];
        (self.past_at, self.heard, self.next) = (0, 0.0, self.taps as f64);
    }

    /// One sample of audio in; true if one of ours came out.
    pub fn push(&mut self, v: f32, rate: f64) -> bool {
        if rate != self.rate {
            self.set_rate(rate);
        }
        let v = if v.is_finite() { f64::from(v) } else { 0.0 };
        let (sin, cos) = self.phase.sin_cos();
        let (a, b) = ((v * cos) as f32, (v * sin) as f32);
        self.phase += self.turn;
        if self.phase < -TAU {
            self.phase += TAU;
        }
        let (at, taps) = (self.past_at, self.taps);
        (self.past_re[at], self.past_re[at + taps]) = (a, a);
        (self.past_im[at], self.past_im[at + taps]) = (b, b);
        self.past_at = (at + 1) % taps;
        self.heard += 1.0;
        if self.heard < self.next + 1.0 {
            return false;
        }
        let h = &self.bank[(near((self.next - self.next.floor()) * PHASES as f64) as usize).min(PHASES)];
        let from = self.past_at;
        let i = self.have as usize & (SIZE - 1);
        self.re[i] = dot(h, &self.past_re[from..from + taps]);
        self.im[i] = dot(h, &self.past_im[from..from + taps]);
        self.have += 1;
        self.next += self.ratio;
        true
    }

    /// Whether these samples are still, and already, there.
    pub fn holds(&self, at: i64, n: usize) -> bool {
        at >= 0 && at + n as i64 <= self.have && at >= self.have - SIZE as i64
    }

    pub fn get(&self, at: i64) -> (f32, f32) {
        let i = at as usize & (SIZE - 1);
        (self.re[i], self.im[i])
    }

    /// Mean power, looking at every `step`th sample.
    pub fn power(&self, from: i64, to: i64, step: usize) -> f64 {
        let (mut sum, mut n) = (0.0, 0);
        for i in (from.max(0)..to.min(self.have)).step_by(step) {
            let (a, b) = self.get(i);
            sum += f64::from(a * a + b * b);
            n += 1;
        }
        sum / f64::from(n.max(1))
    }

    /// A tone's share of the power in a stretch, 0 to 1.
    pub fn share(&mut self, at: i64, n: usize, freq: f64) -> f64 {
        if !self.holds(at, n) {
            return 0.0;
        }
        if self.tones.len() > 4000 {
            self.tones.clear();
        }
        let key = ((freq * 64.0) as u32, n);
        let (c, s) = self.tones.entry(key).or_insert_with(|| {
            let w = -TAU * (freq - CENTRE) / FS;
            (0..n).map(|i| { let (s, c) = (w * i as f64).sin_cos(); (c as f32, s as f32) }).unzip()
        });
        let i = at as usize & (SIZE - 1);
        let (re, im) = if i + n <= SIZE {
            (&self.re[i..i + n], &self.im[i..i + n])
        } else {
            self.seg_re.clear();
            self.seg_im.clear();
            for k in 0..n {
                self.seg_re.push(self.re[(i + k) & (SIZE - 1)]);
                self.seg_im.push(self.im[(i + k) & (SIZE - 1)]);
            }
            (&self.seg_re[..], &self.seg_im[..])
        };
        let x = f64::from(dot(re, c) - dot(im, s));
        let y = f64::from(dot(re, s) + dot(im, c));
        let p = f64::from(dot(re, re) + dot(im, im)) + 1e-20;
        (x * x + y * y) / (n as f64 * p)
    }

    /// The sync tone's share of the power for windows of `n` samples about
    /// `middle`, `half` steps to each side. Running sums: the window slides,
    /// and the work does not grow with it.
    pub fn around(&self, middle: f64, half: usize, step: usize, n: usize, freq: f64, into: &mut [f32]) {
        let from = near(middle) - (half * step) as i64;
        let len = 2 * half * step + n;
        if from < 0 || from < self.have - SIZE as i64 {
            return;
        }
        let mut sums = Vec::with_capacity(len + 1);
        sums.push([0f64; 3]);
        let (ds, dc) = (-TAU * (freq - CENTRE) / FS).sin_cos();
        let (mut c, mut s, mut sum) = (1f64, 0f64, [0f64; 3]);
        for i in 0..len as i64 {
            let (a, b) = if from + i < self.have { self.get(from + i) } else { (0.0, 0.0) };
            let (a, b) = (f64::from(a), f64::from(b));
            sum = [sum[0] + a * c - b * s, sum[1] + a * s + b * c, sum[2] + a * a + b * b];
            sums.push(sum);
            (c, s) = (c * dc - s * ds, c * ds + s * dc);
        }
        for (j, out) in into.iter_mut().enumerate().take(2 * half + 1) {
            let (u, v) = (sums[j * step], sums[j * step + n]);
            let (x, y) = (v[0] - u[0], v[1] - u[1]);
            *out = ((x * x + y * y) / (n as f64 * (v[2] - u[2] + 1e-12))) as f32;
        }
    }
}
