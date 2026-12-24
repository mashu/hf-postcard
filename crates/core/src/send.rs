//! The transmitter: audio of a picture in a mode.

use crate::modes::{Kind, Mode};
use std::f64::consts::TAU;

/// How it is sent. Off tune and with a clock that errs only in tests.
#[derive(Clone, Copy)]
pub struct Air {
    pub rate: f64,
    pub offset: f64,
    pub ppm: f64,
    /// The carrier's phase at the start: a quarter turn apart, two of these
    /// are the two halves of a complex signal.
    pub phase: f64,
}
impl Default for Air {
    fn default() -> Self {
        Self { rate: 48_000.0, offset: 0.0, ppm: 0.0, phase: 0.0 }
    }
}

/// Tones in Hz, each with how long it lasts in milliseconds.
fn tones(mode: &Mode, rgba: &[u8]) -> Vec<(f64, f64)> {
    let mut out = vec![(1900.0, 300.0), (1200.0, 10.0), (1900.0, 300.0), (1200.0, 30.0)];
    let bit = |one: bool| (if one { 1100.0 } else { 1300.0 }, 30.0);
    out.extend((0..7).map(|i| bit(mode.vis >> i & 1 == 1)));
    out.push(bit(mode.vis.count_ones() % 2 == 1));
    out.push((1200.0, 30.0));
    if mode.lead > 0.0 {
        out.push((1200.0, mode.lead));
    }
    let value = |channel: char, x: usize, y: usize| -> f64 {
        let (channel, y) = match channel {
            'Z' => ('Y', y + 1),
            'C' => (if y % 2 == 1 { 'U' } else { 'V' }, y - y % 2),
            other => (other, y),
        };
        let at = 4 * (y * mode.width + x);
        let [r, g, b] = [0, 1, 2].map(|c| f64::from(rgba[at + c]));
        match channel {
            'R' => r,
            'G' => g,
            'B' => b,
            'Y' => 16.0 + 0.25679 * r + 0.50413 * g + 0.09791 * b,
            'V' => 128.0 + 0.43922 * r - 0.36779 * g - 0.07143 * b,
            _ => 128.0 - 0.14822 * r - 0.29099 * g + 0.43922 * b,
        }
    };
    // Sync and scans in the order they come in.
    let mut parts: Vec<(f64, f64, Option<char>)> = mode.scans.iter().map(|s| (s.at, s.len, Some(s.channel))).collect();
    parts.push((mode.sync_at, mode.sync_len, None));
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    for k in 0..mode.lines() {
        let mut at = 0.0;
        let to = |out: &mut Vec<(f64, f64)>, at: &mut f64, t: f64, f: f64| {
            if t > *at + 1e-6 {
                out.push((f, t - *at));
                *at = t;
            }
        };
        for &(start, len, channel) in &parts {
            if mode.kind == Kind::R36 && channel == Some('C') {
                to(&mut out, &mut at, start - 1.5, if k % 2 == 1 { 2300.0 } else { 1500.0 });
                to(&mut out, &mut at, start, 1900.0);
            } else {
                to(&mut out, &mut at, start, 1500.0);
            }
            match channel {
                None => out.push((1200.0, len)),
                Some(channel) => out.extend((0..mode.width).map(|x| (1500.0 + value(channel, x, k * mode.rows) * 800.0 / 255.0, len / mode.width as f64))),
            }
            at = start + len;
        }
        to(&mut out, &mut at, mode.period, 1500.0);
    }
    out
}

/// A picture, RGBA and the size of the mode, as audio between -1 and 1.
pub fn transmit(mode: &Mode, rgba: &[u8], air: Air) -> Vec<f32> {
    let tones = tones(mode, rgba);
    let per = air.rate * (1.0 + air.ppm * 1e-6) / 1000.0;
    let total: f64 = tones.iter().map(|t| t.1).sum();
    let mut out = Vec::with_capacity((total * per) as usize);
    let (mut phase, mut end) = (air.phase, 0.0);
    for (f, len) in tones {
        end += len * per;
        let turn = TAU * (f + air.offset) / air.rate;
        while (out.len() as f64) < end {
            out.push(phase.sin() as f32);
            phase = (phase + turn) % TAU;
        }
    }
    out
}
