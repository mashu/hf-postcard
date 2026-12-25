//! The last few minutes of sound, so that each card can be kept with what it
//! was made from, and decoded again by a better receiver than this one.
//!
//! It is kept at 11 to 16 thousand samples a second. That holds everything up
//! to 4 kHz, which is more than an SSB receiver lets through, or this one uses.

use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

use crate::MODES;
use crate::baseband::dot;

#[derive(Default)]
pub struct Tape {
    rate: f64,
    /// One sample is kept of so many.
    every: usize,
    filter: Vec<f32>,
    waiting: Vec<f32>,
    kept: VecDeque<i16>,
    most: usize,
}

impl Tape {
    fn set_rate(&mut self, rate: f64) {
        self.clear();
        self.rate = rate;
        // The rate stays a whole number of Hz: a file can hold no other.
        self.every = (1..=(rate / 11_000.0) as usize).rev().find(|&n| (rate / n as f64).fract() == 0.0).unwrap_or(1);
        // The slowest mode, its header, and a while for what was lost to be given up.
        self.most = ((MODES.iter().map(|m| m.seconds()).fold(0.0, f64::max) + 20.0) * self.rate()) as usize;
        let taps = if self.every == 1 { 1 } else { (5.5 * rate / 3000.0) as usize | 1 };
        let (middle, cut) = ((taps / 2) as f64, 0.5 / self.every as f64);
        let shape: Vec<f64> = (0..taps).map(|i| {
            let (x, u) = (i as f64 - middle, (i + 1) as f64 / (taps + 1) as f64);
            let window = 0.42 - 0.5 * (TAU * u).cos() + 0.08 * (2.0 * TAU * u).cos();
            window * if x == 0.0 { 2.0 * cut } else { (TAU * cut * x).sin() / (PI * x) }
        }).collect();
        let sum: f64 = shape.iter().sum();
        self.filter = shape.iter().map(|v| (v / sum) as f32).collect();
    }

    pub fn clear(&mut self) {
        self.waiting.clear();
        self.kept.clear();
    }

    pub fn push(&mut self, audio: &[f32], rate: f64) {
        if rate != self.rate {
            self.set_rate(rate);
        }
        self.waiting.extend(audio.iter().map(|v| if v.is_finite() { *v } else { 0.0 }));
        let mut at = 0;
        while at + self.filter.len().max(self.every) <= self.waiting.len() {
            let v = dot(&self.filter, &self.waiting[at..at + self.filter.len()]);
            self.kept.push_back((v * 32768.0).round() as i16); // what is too loud stops at the largest
            at += self.every;
        }
        self.waiting.drain(..at);
        self.kept.drain(..self.kept.len().saturating_sub(self.most));
    }

    /// Samples a second, as they are kept.
    pub fn rate(&self) -> f64 {
        self.rate / self.every.max(1) as f64
    }

    /// The last so many seconds, or as much as there is.
    pub fn last(&self, seconds: f64) -> Vec<i16> {
        let n = (seconds * self.rate()) as usize;
        self.kept.range(self.kept.len().saturating_sub(n)..).copied().collect()
    }
}
