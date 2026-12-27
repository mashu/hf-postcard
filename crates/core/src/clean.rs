//! The picture as a whole.
//!
//! A dot alone is easily taken by a burst of noise. But for each dot the sound
//! says how likely every brightness was, not only which was likeliest, and
//! neighbours are mostly alike. So the picture is found that agrees best with
//! both: each dot's cost for each brightness, plus a price for differing from
//! a neighbour that grows with the difference and then stops growing, so that
//! a true edge is paid for once and stays sharp (semi-global matching, along
//! eight directions). Nothing is invented: every brightness comes from what
//! was heard at that dot and around it.

use crate::baseband::{Baseband, ms, near};
use crate::modes::{Kind, Scan};
use crate::picture::{Picture, TONES, Windows, brightness, colour};

// Set by measurement, on simulated cards and real ones.
const SLOPE: i16 = 3;
const MOST: i16 = 60;
const WEIGHT: f64 = 1.6;
const CAP: f64 = 120.0;
/// Where the other two colours are even, a difference costs this much more.
const ALIKE: i16 = 4;
const EVEN: i32 = 25;
const STRETCH: f64 = 1.5;
const REACH: f64 = 0.06;

pub struct Cleaned {
    /// RGBA, the size of the mode.
    pub picture: Vec<u8>,
    /// How far each dot of red, green and blue can be trusted, 0 to 255; each
    /// 16 is a doubling. Only for modes that send red, green and blue.
    pub trust: Option<[Vec<u8>; 3]>,
}

struct Heard {
    costs: Vec<u8>,
    trust: Vec<u8>,
    rows: usize,
}

/// Each dot's cost for each brightness, row by row.
fn heard_as(p: &Picture, band: &Baseband, windows: &Windows, rows: &[(usize, Scan)]) -> Heard {
    let w = p.mode.width;
    let mut costs = vec![0u8; w * rows.len() * TONES];
    let mut trust = vec![0u8; w * p.mode.height];
    let mut stretch = Vec::new();
    let (mut powers, mut tops, mut rests, mut energies) = (vec![[0f32; TONES]; w], vec![0f64; w], vec![0f64; w], vec![0f64; w]);
    for (y, &(k, scan)) in rows.iter().enumerate() {
        let (at, len) = (p.line_at(k) + ms(scan.at), ms(scan.len) * p.stretch());
        let dot = len / w as f64;
        let good = p.clean_at(k).clamp(0.02, 0.995);
        // With three colours to compare, a window half as long does.
        let db = 10.0 * (good / (1.0 - good)).log10() + if p.mode.kind == Kind::Rgb { 9.0 } else { 0.0 };
        let window = &windows.fitting(db, dot).w;
        let n = window.len();
        // One dot's window reaches over its neighbours': what it says is shared out among them.
        let part = WEIGHT * 16.0 * (dot / (0.5 * n as f64)).min(1.0);
        let floor = ((1.0 - good) * band.power(near(at), (at + len).ceil() as i64, 2) / 0.45).max(1e-20);
        for x in 0..w {
            let from = near(at + (x as f64 + 0.5) * dot - (n - 1) as f64 / 2.0);
            (tops[x], rests[x], energies[x]) = (0.0, 0.0, 0.0);
            powers[x] = [0.0; TONES];
            if !band.holds(from, n) {
                continue;
            }
            // What lies outside the scan is sync, not picture. What is left after
            // the strongest tone is taken away says how far this place can be trusted.
            let (mut energy, mut sum, mut all) = (0f64, 0f64, 0f64);
            stretch.clear();
            for (i, &h) in window.iter().enumerate() {
                let i = from + i as i64;
                let g = if (i as f64) < at || i as f64 > at + len { 0.0 } else { h };
                let (a, b) = band.get(i);
                stretch.push((g * a, g * b));
                energy += f64::from(g * g);
                sum += f64::from(g);
                all += f64::from(g * g * (a * a + b * b));
            }
            powers[x] = p.tones.powers(&stretch);
            tops[x] = f64::from(powers[x].iter().copied().fold(0.0, f32::max));
            energies[x] = energy;
            rests[x] = (all - tops[x] * energy / (sum * sum + 1e-9)).max(0.0) / (energy + 1e-9) / 0.45;
        }
        // One short stretch of noise can pass for a tone, a longer one can't: so
        // a dot is trusted no more than the part of the line that it is in.
        let far = near(REACH * w as f64).max(3) as usize;
        let mut sums = vec![0f64; w + 1];
        for x in 0..w {
            sums[x + 1] = sums[x] + rests[x];
        }
        for x in 0..w {
            let (a, b) = (x.saturating_sub(far), (x + far + 1).min(w));
            let about = (sums[b] - sums[a]) / (b - a) as f64;
            let gamma = part / (energies[x] * floor.max(rests[x]).max(STRETCH * about) + 1e-20);
            trust[y * w + x] = (16.0 * (1.0 + gamma * tops[x]).log2()).clamp(0.0, 255.0) as u8;
            let cell = &mut costs[(y * w + x) * TONES..][..TONES];
            for (cost, &power) in cell.iter_mut().zip(&powers[x]) {
                *cost = (gamma * (tops[x] - f64::from(power))).min(CAP) as u8;
            }
        }
    }
    Heard { costs, trust, rows: rows.len() }
}

type Path = [i16; TONES];

/// One step along a direction: from what the path cost at the dot before.
#[inline]
fn follow(cost: &[u8; TONES], from: &Path, more: i16, sum: &mut [i16; TONES]) -> Path {
    let (slope, most) = (SLOPE * more, MOST * more);
    let low = from.iter().copied().fold(i16::MAX, i16::min);
    let mut m = *from;
    // The least of all within 31 brightnesses, by steps of 1, 2, 4, 8 and 16,
    // which the compiler does many at once; those 20 away are at the most anyway.
    for far in [1, 2, 4, 8, 16] {
        let (was, price) = (m, slope * far as i16);
        for d in 0..TONES - far {
            m[d] = m[d].min(was[d + far] + price);
        }
        for d in 0..TONES - far {
            m[d + far] = m[d + far].min(was[d] + price);
        }
    }
    let mut to = [0; TONES];
    for d in 0..TONES {
        to[d] = i16::from(cost[d]) + (m[d] - low).min(most);
        sum[d] += to[d];
    }
    to
}

/// The plane that agrees best with what was heard and with itself. `others`
/// are the other two colours: red, green and blue change at the same places.
fn agree(heard: &Heard, w: usize, others: Option<[&[u8]; 2]>) -> Vec<u8> {
    let (h, costs) = (heard.rows, &heard.costs);
    let (costs, _) = costs.as_chunks::<TONES>();
    let mut sums = vec![[0i16; TONES]; w * h];
    let more = |a: usize, b: usize| match others {
        Some(planes) if planes.iter().all(|p| (i32::from(p[a]) - i32::from(p[b])).abs() < EVEN) => ALIKE,
        _ => 1,
    };
    let begin = |i: usize, sum: &mut Path| -> Path {
        let path = costs[i].map(i16::from);
        sum.iter_mut().zip(&path).for_each(|(s, p)| *s += p);
        path
    };
    for y in 0..h {
        for back in [false, true] {
            let mut path = None;
            let mut before = 0;
            for x in 0..w {
                let i = y * w + if back { w - 1 - x } else { x };
                let sum = &mut sums[i];
                path = Some(match &path {
                    None => begin(i, sum),
                    Some(from) => follow(&costs[i], from, more(i, before), sum),
                });
                before = i;
            }
        }
    }
    let (mut past, mut now) = (vec![[0; TONES]; w], vec![[0; TONES]; w]);
    for up in [false, true] {
        for across in [-1isize, 0, 1] {
            for j in 0..h {
                let y = if up { h - 1 - j } else { j };
                for x in 0..w {
                    let i = y * w + x;
                    let sum = &mut sums[i];
                    now[x] = match x.checked_add_signed(-across).filter(|&px| j > 0 && px < w) {
                        None => begin(i, sum),
                        Some(px) => follow(&costs[i], &past[px], more(i, (if up { y + 1 } else { y - 1 }) * w + px), sum),
                    };
                }
                std::mem::swap(&mut past, &mut now);
            }
        }
    }
    sums.iter().map(|s| {
        let t = (1..TONES).fold(0, |t, d| if s[d] < s[t] { d } else { t });
        let (mut a, mut b) = (0f64, 0f64);
        for d in t.saturating_sub(4)..=(t + 4).min(TONES - 1) {
            let q = (f64::from(s[t] - s[d]) / 40.0).exp();
            (a, b) = (a + q, b + q * d as f64);
        }
        brightness(b / a).round().clamp(0.0, 255.0) as u8
    }).collect()
}

pub(crate) fn clean(p: &mut Picture, band: &Baseband, windows: &Windows) -> Cleaned {
    let (mode, w, n) = (p.mode, p.mode.width, p.line);
    p.tones.keep(p.offset);
    let p = &*p;
    let flip = usize::from(p.flipped());
    let rows = |channels: &str, odd: Option<usize>| -> Vec<(usize, Scan)> {
        (0..n).filter(|k| odd.is_none_or(|odd| (k + flip) % 2 == odd))
            .flat_map(|k| channels.chars().map(move |c| (k, mode.scan(c)))).collect()
    };
    let mut out = [0, 0, 0, 255].repeat(w * mode.height);
    if mode.kind == Kind::Rgb {
        let heard = ["R", "G", "B"].map(|c| heard_as(p, band, windows, &rows(c, None)));
        let alone = heard.each_ref().map(|h| agree(h, w, None));
        for c in 0..3 {
            let plane = agree(&heard[c], w, Some([&alone[(c + 1) % 3], &alone[(c + 2) % 3]]));
            plane.iter().enumerate().for_each(|(i, &v)| out[4 * i + c] = v);
        }
        return Cleaned { picture: out, trust: Some(heard.map(|h| h.trust)) };
    }
    let plane = |channels: &str, odd| agree(&heard_as(p, band, windows, &rows(channels, odd)), w, None);
    let (y, u, v) = match mode.kind {
        Kind::Pd => (plane("YZ", None), plane("U", None), plane("V", None)),
        Kind::R36 => (plane("Y", None), plane("C", Some(1)), plane("C", Some(0))),
        _ => (plane("Y", None), plane("U", None), plane("V", None)),
    };
    for row in 0..n * mode.rows {
        let from = match mode.kind {
            Kind::Pd => row / 2,
            Kind::R36 => row.saturating_sub(flip) / 2,
            _ => row,
        };
        let at = |plane: &[u8], x: usize| if plane.is_empty() { 128.0 } else { f64::from(plane[from.min(plane.len() / w - 1) * w + x]) };
        for x in 0..w {
            let rgb = colour(f64::from(y[row * w + x]), at(&u, x), at(&v, x));
            out[4 * (row * w + x)..][..3].copy_from_slice(&rgb);
        }
    }
    Cleaned { picture: out, trust: None }
}
