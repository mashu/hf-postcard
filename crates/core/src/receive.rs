//! The receiver: audio in, pictures out. Three things are looked for:
//!
//! - the header: leader, start bit and VIS code say which mode, and how far
//!   off tune;
//! - the rhythm: sync pulses that repeat at some mode's line period, for a
//!   picture whose header was missed;
//! - the lines: a straight line through all sync pulses so far, which gives
//!   the start and the clock error (slant) together.

use crate::baseband::{Baseband, FS, ms, near};
use crate::clean::clean;
use crate::hear::hear;
use crate::mend::Evidence;
use crate::modes::{Kind, MODES, Mode, by_id, by_vis};
use crate::picture::{Picture, Windows};
use std::f64::consts::TAU;

/// A picture that has ended.
pub struct Card {
    pub mode: &'static Mode,
    /// Rows received; what is below is black.
    pub rows: usize,
    /// All of it, from its header on.
    pub complete: bool,
    pub joined: bool,
    pub offset: f64,
    /// Seconds since half a second before its header.
    pub ago: f64,
    /// RGBA, every dot on its own.
    pub received: Vec<u8>,
    /// RGBA, each dot weighed against its neighbours.
    pub cleaned: Vec<u8>,
    /// What the network goes by; only in modes that send red, green and blue.
    pub evidence: Option<Evidence>,
}

pub enum Event {
    /// A header was heard; no mode if its code is not one of ours.
    Vis { code: u8, mode: Option<&'static Mode> },
    Begin { mode: &'static Mode, joined: bool, offset: f64 },
    /// Rows drawn, or drawn again: RGBA.
    Rows { y: usize, rows: usize, data: Vec<u8> },
    Sync { line: usize, lines: usize, offset: f64, ppm: f64, snr: f64, left: f64 },
    End(Option<Box<Card>>),
    /// A line of the waterfall, 1000 to 2500 Hz, and the level in dB.
    Band { column: Vec<u8>, level: f64 },
}

// The header is looked for in steps of 5 ms, in tones 12.5 Hz apart.
const HOP: usize = 30;
const BIT: usize = 180;
const BINS: usize = 97;
const LOW: f64 = 900.0;
const STEP: f64 = 12.5;
const RING: usize = 256;
/// Milliseconds from the first tone of a header to the end of its code.
const HEADER: f64 = 910.0;
fn bin(f: f64) -> i64 {
    near((f - LOW) / STEP)
}

#[derive(Clone, Copy)]
struct Header {
    score: f64,
    hop: i64,
    tune: i64,
    code: u8,
}

// The rhythm: the sync tone's share each half millisecond, for 65 s.
const FINE: usize = 3;
const KEPT: usize = 1 << 17;
struct Rhythm {
    mode: &'static Mode,
    at: f64,
    score: f64,
}

const COLUMN: usize = 128;

pub struct Receiver {
    band: Baseband,
    windows: Windows,
    events: Vec<Event>,
    spec: Vec<f32>,
    hop: i64,
    best: Option<Header>,
    deaf: i64,
    pulses: Vec<f32>,
    pulses_at: i64,
    /// Nothing before this belongs to a picture still to come.
    free: i64,
    asked: i64,
    picture: Option<Picture>,
    chosen: Option<&'static Mode>,
    quiet: f64,
    hann: Vec<f32>,
    /// Whether someone is looking on.
    live: bool,
}

impl Default for Receiver {
    fn default() -> Self {
        Self::new()
    }
}

impl Receiver {
    pub fn new() -> Self {
        Self {
            band: Baseband::new(), windows: Windows::new(), events: Vec::new(), spec: vec![0.0; RING * BINS], hop: 0, best: None, deaf: 0,
            pulses: vec![0.0; KEPT], pulses_at: 0, free: 0, asked: 0, picture: None, chosen: None, quiet: 1e-9,
            hann: (0..240).map(|i| (0.5 - 0.5 * (TAU * f64::from(i) / 240.0).cos()) as f32).collect(),
            live: true,
        }
    }
    /// For sound of one picture that nobody looks on at: it is drawn once, at
    /// the end, there is no waterfall, and no other picture is listened for
    /// meanwhile. The card is the same, in half the time.
    pub fn unseen() -> Self {
        Self { live: false, ..Self::new() }
    }

    /// Audio, one channel at `rate` samples a second, in pieces of any length.
    pub fn push(&mut self, audio: &[f32], rate: f64) {
        for &v in audio {
            if self.band.push(v, rate) && self.band.have % HOP as i64 == 0 {
                self.step();
            }
        }
    }
    /// What has happened since this was last asked.
    pub fn events(&mut self) -> std::vec::Drain<'_, Event> {
        self.events.drain(..)
    }
    /// Receive in this mode whatever the header says; by the header if none.
    pub fn choose(&mut self, id: &str) {
        self.chosen = by_id(id);
    }
    /// Start a picture now by the clearest rhythm there is; false if too little was heard.
    pub fn start(&mut self) -> bool {
        self.end(false);
        self.pulse();
        let Some(found) = self.rhythm(true) else { return false };
        self.join(&found);
        if let Some(p) = &mut self.picture {
            p.held = true;
        }
        true
    }
    /// End the picture here.
    pub fn finish(&mut self) {
        self.end(false);
    }
    /// Other audio follows: nothing heard so far belongs to it.
    pub fn reset(&mut self) {
        self.end(false);
        self.band.forget_rate();
        self.free = self.band.have;
        self.best = None;
        self.deaf = self.hop + 114;
    }

    /// Each 5 ms of signal.
    fn step(&mut self) {
        if self.live || self.picture.is_none() {
            self.header();
        }
        if self.band.have % 300 == 0 {
            self.pulse();
            if self.live {
                self.look();
            }
        }
        if self.picture.is_some() {
            self.lines();
        } else if self.band.have - self.asked > 3000 && self.best.is_none() {
            self.asked = self.band.have;
            if let Some(found) = self.rhythm(false) {
                self.join(&found);
            }
        }
    }

    fn power(&self, hop: i64, bin: i64) -> f64 {
        f64::from(self.spec[hop.rem_euclid(RING as i64) as usize * BINS + bin as usize])
    }

    fn header(&mut self) {
        let at = self.band.have - BIT as i64;
        if at < 0 {
            return;
        }
        self.hop = at / HOP as i64;
        let row = (self.hop as usize % RING) * BINS;
        for b in 0..BINS {
            self.spec[row + b] = self.band.share(at, BIT, LOW + b as f64 * STEP) as f32;
        }
        if self.hop < 114 || self.hop < self.deaf {
            return;
        }
        for tune in -16..=16 {
            let [leader, start, one, zero] = [1900.0, 1200.0, 1100.0, 1300.0].map(|f| bin(f) + tune);
            if leader >= BINS as i64 || one < 0 {
                continue;
            }
            let p = |back: i64, bin: i64| self.power(self.hop - back, bin);
            let lead: f64 = (1..=9).map(|k| p(54 + 6 * k, leader)).sum();
            if lead < 9.0 * 0.22 {
                continue;
            }
            let (mut rest, mut code) = (p(54, start) + p(0, start), 0u8);
            for i in 0..8 {
                let (a, z) = (p(48 - 6 * i, one), p(48 - 6 * i, zero));
                rest += a.max(z);
                code |= u8::from(a > z) << i;
            }
            if rest < 10.0 * 0.22 {
                continue;
            }
            let score = (lead + rest) / 19.0;
            if self.best.is_none_or(|b| score > b.score) {
                self.best = Some(Header { score, hop: self.hop, tune, code });
            }
        }
        if let Some(best) = self.best.filter(|b| self.hop - b.hop >= 8) {
            self.best = None;
            self.heard(best);
        }
    }

    fn heard(&mut self, b: Header) {
        if b.code.count_ones() % 2 == 1 {
            return; // even parity
        }
        self.deaf = b.hop + 60; // its own echo, a bit or two late
        // Between two hops, and between two bins, by a parabola.
        let top = |l: f64, c: f64, r: f64| { let d = l - 2.0 * c + r; if d < 0.0 { (0.5 * (l - r) / d).clamp(-0.5, 0.5) } else { 0.0 } };
        let tuned = |tune: i64| (1..=9).map(|k| self.power(b.hop - 54 - 6 * k, bin(1900.0) + tune)).sum::<f64>();
        let edge = |h: i64| {
            let r = |h: i64, f: f64| self.power(h, bin(f) + b.tune);
            r(h - 54, 1200.0) + r(h, 1200.0) + (0..8).map(|i| r(h - 48 + 6 * i, if b.code >> i & 1 == 1 { 1100.0 } else { 1300.0 })).sum::<f64>()
        };
        let between = if b.tune.abs() < 16 { top(tuned(b.tune - 1), tuned(b.tune), tuned(b.tune + 1)) } else { 0.0 };
        let offset = (b.tune as f64 + between) * STEP;
        let at = (b.hop as f64 + top(edge(b.hop - 1), edge(b.hop), edge(b.hop + 1))) * HOP as f64 + BIT as f64;
        let code = b.code & 127;
        let mode = by_vis(code);
        if mode.is_none() && (self.picture.is_some() || b.score < 0.4) {
            return;
        }
        self.events.push(Event::Vis { code, mode });
        if let Some(mode) = self.chosen.or(mode) {
            self.end(false);
            self.begin(mode, at + ms(mode.lead), offset, false);
        }
    }

    fn pulse(&mut self) {
        while (self.pulses_at + 1) * FINE as i64 + 30 <= self.band.have {
            self.pulses[self.pulses_at as usize % KEPT] = self.band.share(self.pulses_at * FINE as i64, 30, 1200.0) as f32;
            self.pulses_at += 1;
        }
    }

    /// How well the last `n` lines' worth of pulses fit a mode, whatever it is.
    fn comb(&self, mode: &'static Mode, n: usize, force: bool) -> Option<Rhythm> {
        let period = ms(mode.period) / FINE as f64;
        let wide = near((ms(mode.sync_len) - 30.0) / FINE as f64).max(1);
        let from = self.pulses_at - (n as f64 * period).ceil() as i64 - wide - 1;
        if from * (FINE as i64) < self.free {
            return None;
        }
        let pulse = |i: i64| f64::from(self.pulses[i.rem_euclid(KEPT as i64) as usize]);
        let (mut top, mut all, count) = ((0f64, 0f64), 0f64, period.ceil() as i64);
        for s in 0..count {
            let at = (from + s) as f64;
            let v = (0..n).map(|k| near(at + k as f64 * period)).map(|i| (0..wide).step_by(2).map(|j| pulse(i + j)).sum::<f64>()).sum::<f64>()
                / (n as i64 * ((wide + 1) / 2)) as f64;
            all += v;
            if v > top.0 {
                top = (v, at);
            }
        }
        let kept = (0..n).filter(|&k| { let i = near(top.1 + k as f64 * period); (-2..wide + 2).any(|j| pulse(i + j) > 0.35) }).count();
        (force || (top.0 > 0.42 && top.0 > 3.0 * all / count as f64 && kept as f64 > 0.85 * n as f64))
            .then_some(Rhythm { mode, at: top.1 * FINE as f64, score: top.0 })
    }
    fn rhythm(&self, force: bool) -> Option<Rhythm> {
        let found: Vec<Rhythm> = MODES.iter().filter(|m| self.chosen.is_none_or(|c| c.id == m.id))
            .filter_map(|m| self.comb(m, 9.max((4000.0 / m.period).ceil() as usize), force)).collect();
        let top = found.iter().map(|r| r.score).fold(0.0, f64::max);
        // A mode fits its double's rhythm as well: the quickest that fits is the one.
        found.into_iter().filter(|r| r.score > 0.9 * top).min_by(|a, b| a.mode.period.total_cmp(&b.mode.period))
    }
    fn join(&mut self, found: &Rhythm) {
        // Back along the pulses to the first one heard.
        let (mode, period, sync) = (found.mode, ms(found.mode.period), ms(found.mode.sync_at));
        let mut at = found.at;
        for _ in 0..mode.lines() - 10 {
            let mut v = 0.0;
            for j in 1..=4 {
                v += [-6.0, 0.0, 6.0].map(|d| self.band.share(near(at - f64::from(j) * period + d), 30, 1200.0)).into_iter().fold(0.0, f64::max);
            }
            if at - period - sync < self.free as f64 || v < 4.0 * 0.3 {
                break;
            }
            at -= period;
        }
        self.begin(mode, at - sync, 0.0, true);
    }

    fn begin(&mut self, mode: &'static Mode, start: f64, offset: f64, joined: bool) {
        let mut p = Picture::new(mode, start, offset, joined);
        if joined {
            p.known = ((self.band.have as f64 - start) / ms(mode.period)).floor().max(1.0) as usize - 1;
            p.tune(&mut self.band, p.known, 30);
            p.fit(&mut self.band, p.known);
        }
        self.events.push(Event::Begin { mode, joined, offset: p.offset });
        self.picture = Some(p);
    }

    fn rows(&mut self, p: &Picture, y: usize, rows: usize) {
        let w = 4 * p.mode.width;
        self.events.push(Event::Rows { y, rows, data: p.out[y * w..(y + rows) * w].to_vec() });
    }
    fn report(&mut self, p: &Picture, good: f64) {
        let good = good.clamp(0.01, 0.999);
        let (line, lines) = (p.line, p.mode.lines());
        self.events.push(Event::Sync {
            line, lines, offset: p.offset, ppm: 1e6 * (p.stretch() - 1.0),
            // In a 2.5 kHz voice channel, as signal reports are given.
            snr: 10.0 * (good / (1.0 - good)).log10() + 0.3,
            left: (lines - line) as f64 * p.mode.period / 1000.0,
        });
    }

    fn lines(&mut self) {
        while let Some(mut p) = self.picture.take() {
            let (mode, k) = (p.mode, p.line);
            if k >= mode.lines() {
                self.picture = Some(p);
                return self.end(true);
            }
            if p.line_at(k) + ms(mode.period) + 40.0 > self.band.have as f64 {
                self.picture = Some(p);
                return;
            }
            p.measure(&mut self.band, k);
            if mode.kind == Kind::R36 {
                let at = near(p.line_at(k) + ms(100.5));
                let lean = self.band.share(at, 21, 1500.0 + p.offset) - self.band.share(at, 21, 2300.0 + p.offset);
                p.flip += if k % 2 == 1 { -lean } else { lean };
            }
            p.line += 1;
            if self.live {
                let (y, rows) = p.draw(&self.band, &self.windows, k);
                self.rows(&p, y, rows);
            }
            let n = p.line;
            if (n == 4 || n == 8 || n % 16 == 0) && !(p.joined && n < p.known) {
                p.settle(&mut self.band, n);
                if p.moved() {
                    p.again(&mut self.band, self.live.then_some(&self.windows));
                    if self.live {
                        self.rows(&p, 0, n * mode.rows);
                    }
                }
            }
            if n % 4 == 0 || mode.period > 400.0 {
                let good = p.clean_at(n - 1);
                self.report(&p, good);
            }
            let lost = 16.max((15_000.0 / mode.period).ceil() as usize);
            let gone = n > lost && !p.held && p.shares[n - lost..].iter().sum::<f64>() < 0.13 * lost as f64;
            self.picture = Some(p);
            if gone {
                return self.end(false);
            }
        }
    }

    fn end(&mut self, complete: bool) {
        let Some(mut p) = self.picture.take() else { return };
        if p.line >= 8 {
            p.settle(&mut self.band, p.line);
            p.again(&mut self.band, Some(&self.windows));
            self.rows(&p, 0, p.line * p.mode.rows);
            let mut shares = p.shares.clone();
            shares.sort_by(f64::total_cmp);
            self.report(&p, shares[shares.len() / 2]);
        }
        // The noise after a transmission cut short is no picture.
        let mut last = p.line;
        if !complete || p.joined {
            while last > 0 && p.shares[last.saturating_sub(6)..last].iter().sum::<f64>() < 0.16 * last.min(6) as f64 {
                last -= 1;
            }
        }
        let rows = last * p.mode.rows;
        self.free = near(p.line_at(p.line)).min(self.band.have);
        self.best = None;
        if rows < 16 || p.line < 16 {
            return self.events.push(Event::End(None));
        }
        let mut cleaned = clean(&mut p, &self.band, &self.windows);
        for picture in [&mut p.out, &mut cleaned.picture] {
            for dot in picture[4 * rows * p.mode.width..].chunks_exact_mut(4) {
                dot[..3].fill(0);
            }
        }
        let evidence = cleaned.trust.map(|trust| Evidence { trust, sound: hear(&p, &self.band), dot: p.mode.scans[0].len as f32 / p.mode.width as f32 });
        let ago = (self.band.have as f64 - p.start) / FS + (p.mode.lead + HEADER) / 1000.0 + 0.5;
        self.events.push(Event::End(Some(Box::new(Card {
            mode: p.mode, rows, complete: complete && !p.joined, joined: p.joined, offset: p.offset, ago,
            received: p.out, cleaned: cleaned.picture, evidence,
        }))));
    }

    /// What the band looks like, for the waterfall.
    fn look(&mut self) {
        let at = self.band.have - 240;
        if at < 0 {
            return;
        }
        let stretch: Vec<(f32, f32)> = (0..240).map(|i| { let (a, b) = self.band.get(at + i as i64); (a * self.hann[i], b * self.hann[i]) }).collect();
        let powers: Vec<f64> = (0..COLUMN).map(|b| {
            let w = -TAU * (1000.0 + (b as f64 + 0.5) * 1500.0 / COLUMN as f64 - crate::baseband::CENTRE) / FS;
            let (ds, dc) = (w as f32).sin_cos();
            let (mut c, mut s, mut x, mut y) = (1f32, 0f32, 0f32, 0f32);
            for &(a, b) in &stretch {
                x += a * c - b * s;
                y += a * s + b * c;
                (c, s) = (c * dc - s * ds, c * ds + s * dc);
            }
            f64::from(x * x + y * y) + 1e-14
        }).collect();
        let mut sorted = powers.clone();
        sorted.sort_by(f64::total_cmp);
        let low = sorted[COLUMN / 4];
        self.quiet = if self.quiet < 1e-8 && low > 1e-8 { low } else { self.quiet * 0.97 + low * 0.03 };
        let column = powers.iter().map(|p| (40.0 + 55.0 * (p / self.quiet).log10()).clamp(0.0, 255.0) as u8).collect();
        let level = 10.0 * (2.0 * self.band.power(at, at + 240, 1) + 1e-12).log10();
        self.events.push(Event::Band { column, level });
    }
}
