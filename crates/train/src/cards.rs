//! Cards to learn from: photographs with the lettering operators put on them,
//! sent by Postcard's transmitter over made-up HF paths, and received by its
//! receiver. The damage is thus the damage that real cards have.
//!
//! One file a card, as `stored` has it.

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use image::{RgbImage, imageops};
use postcard_core::{Air, Card, Event, Evidence, MODES, Mode, Receiver, transmit};

use crate::{H, Rng, W, stored};

const RATE: f64 = 12_000.0;

fn files(dir: &Path, kinds: &[&str], into: &mut Vec<PathBuf>) {
    for path in std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path()) {
        if path.is_dir() {
            files(&path, kinds, into);
        } else if path.extension().is_some_and(|e| kinds.contains(&e.to_string_lossy().to_lowercase().as_str())) {
            into.push(path);
        }
    }
    into.sort();
}
fn fonts() -> Vec<FontVec> {
    let mut paths = Vec::new();
    for dir in ["/usr/share/fonts", "/usr/local/share/fonts", "/System/Library/Fonts/Supplemental"] {
        files(Path::new(dir), &["ttf", "otf"], &mut paths);
    }
    let odd = ["symbol", "emoji", "math", "noto", "dingbat", "icon", "braille", "mono"];
    paths.retain(|p| !odd.iter().any(|o| p.to_string_lossy().to_lowercase().contains(o)));
    let known = |f: &FontVec| "AZ09".chars().all(|c| f.glyph_id(c).0 != 0);
    paths.iter().take(400).filter_map(|p| FontVec::try_from_vec(std::fs::read(p).ok()?).ok()).filter(known).collect()
}

fn callsign(r: &mut Rng) -> String {
    let prefix = *r.pick(&["SP", "SO", "SA", "SM", "DL", "F", "G", "M", "I", "EA", "ON", "PA", "OK", "OM", "HA", "YO", "LZ", "UR", "RA", "OE", "HB9", "OH", "OZ", "ES", "YL", "LY", "K", "W", "VE", "JA", "MM", "GW", "EI", "CT", "SV", "9A", "S5", "YU"]);
    let mut call = prefix.to_string();
    if !prefix.ends_with(|c: char| c.is_ascii_digit()) {
        call.push(char::from(b'0' + r.below(10) as u8));
    }
    for _ in 0..1 + r.below(3) {
        call.push(char::from(b'A' + r.below(26) as u8));
    }
    call
}
fn words(r: &mut Rng) -> String {
    let (a, b) = (callsign(r), callsign(r));
    match r.below(11) {
        0 | 1 => "CQ SSTV".into(),
        2 => "CQ CQ SSTV".into(),
        3 => format!("CQ de {a}"),
        4 => format!("de {a}"),
        5 => a,
        6 => format!("{b} de {a}"),
        7 => format!("{b} 595"),
        8 => format!("73 {b}"),
        9 => "TNX QSO 73".into(),
        _ => format!("RSV 59{}", 3 + r.below(3)),
    }
}

fn rainbow(turn: f64) -> [u8; 3] {
    [0.0, 1.0 / 3.0, 2.0 / 3.0].map(|third| (((TAU * (turn + third)).cos() * 0.75 + 0.5).clamp(0.0, 1.0) * 255.0) as u8)
}

/// Words with an edge, a shadow, and one colour or many.
fn write_on(picture: &mut RgbImage, font: &FontVec, r: &mut Rng) {
    let text = words(r);
    let (size, edge) = (r.between(14.0, 58.0) as f32, r.below(5) as i32);
    let scaled = font.as_scaled(PxScale::from(size));
    let width: f32 = text.chars().map(|c| scaled.h_advance(font.glyph_id(c))).sum();
    if width > W as f32 {
        return;
    }
    let left = r.between(0.0, f64::from(W as f32 - width)) as f32;
    let top = match r.below(3) { 0 => r.between(0.0, 40.0), 1 => H as f64 - f64::from(size) - r.between(0.0, 45.0), _ => r.between(0.0, H as f64 - f64::from(size)) } as f32;
    let mut mask = vec![0f32; W * H];
    let mut pen = left;
    for c in text.chars() {
        let id = font.glyph_id(c);
        if let Some(outline) = font.outline_glyph(id.with_scale_and_position(size, ab_glyph::point(pen, top + scaled.ascent()))) {
            let at = outline.px_bounds().min;
            outline.draw(|x, y, v| {
                let (x, y) = (at.x as i32 + x as i32, at.y as i32 + y as i32);
                if (0..W as i32).contains(&x) && (0..H as i32).contains(&y) {
                    let cell = &mut mask[y as usize * W + x as usize];
                    *cell = cell.max(v);
                }
            });
        }
        pen += scaled.h_advance(id);
    }
    let shadow = *r.pick(&[0, 0, 2, 3, 4]);
    let mut behind = vec![0f32; W * H];
    for (i, &v) in mask.iter().enumerate().filter(|(_, v)| **v > 0.02) {
        let (x, y) = ((i % W) as i32, (i / W) as i32);
        for (dy, dx) in (-edge..=edge).flat_map(|dy| (-edge..=edge).map(move |dx| (dy, dx))).filter(|(y, x)| x * x + y * y <= edge * edge + 1) {
            for off in [0, shadow] {
                let (x, y) = (x + dx + off, y + dy + off);
                if (0..W as i32).contains(&x) && (0..H as i32).contains(&y) {
                    let cell = &mut behind[y as usize * W + x as usize];
                    *cell = cell.max(v);
                }
            }
        }
    }
    let mut any = || [0; 3].map(|_| *r.pick(&[0u8, 255, 255, 128, 60, 200]));
    let (back, front) = (*[[0, 0, 0], [0, 0, 0], [255, 255, 255], any()].get(edge as usize % 4).unwrap_or(&[0; 3]), any());
    let (many, turn, across) = (r.unit() < 0.45, r.unit(), r.between(-1.2, 1.2) / W as f64);
    for (i, dot) in picture.pixels_mut().enumerate() {
        let ink = if many { rainbow(turn + across * (i % W) as f64) } else { front };
        for (colour, v) in [(back, behind[i]), (ink, mask[i])] {
            for c in 0..3 {
                dot.0[c] = (f32::from(dot.0[c]) * (1.0 - v) + f32::from(colour[c]) * v).round() as u8;
            }
        }
    }
}

/// What is drawn rather than photographed: a bar across, bars of colour, or a
/// frame. Even colours and hard edges, which photographs hardly have.
fn draw_on(picture: &mut RgbImage, r: &mut Rng) {
    let (one, two) = ([0; 3].map(|_| r.between(0.0, 255.0)), [0; 3].map(|_| r.between(0.0, 255.0)));
    let (what, wide, high) = (r.below(4), 12 + r.below(W - 12), 8 + r.below(72));
    let (left, top) = (r.below(W - wide + 1), if r.unit() < 0.5 { 0 } else { r.below(H - high + 1) });
    let edge = 2 + r.below(8);
    for (x, y, dot) in picture.enumerate_pixels_mut() {
        let (x, y) = (x as usize, y as usize);
        let inside = (left..left + wide).contains(&x) && (top..top + high).contains(&y);
        let part = match what {
            0 if (top..top + high).contains(&y) => x as f64 / W as f64,
            1 if inside => (y - top) as f64 / high as f64,
            2 if inside => { dot.0 = [1, 2, 4].map(|bit| if (8 * (x - left) / wide) & bit == 0 { 235 } else { 20 }); continue }
            3 if x < edge || y < edge || x >= W - edge || y >= H - edge => 0.0,
            _ => continue,
        };
        dot.0 = std::array::from_fn(|c| (one[c] + (two[c] - one[c]) * part) as u8);
    }
}

/// A piece of a photograph, a little brighter or duller, with words on it.
fn picture(path: &Path, fonts: &[FontVec], r: &mut Rng) -> Option<RgbImage> {
    let photo = image::open(path).ok()?.into_rgb8();
    let (w, h) = (f64::from(photo.width()), f64::from(photo.height()));
    let wide = w.min(1.25 * h) * r.between(0.6, 1.0);
    let (x, y) = (r.between(0.0, w - wide), r.between(0.0, h - 0.8 * wide));
    let piece = imageops::crop_imm(&photo, x as u32, y as u32, wide as u32, (0.8 * wide) as u32).to_image();
    let mut small = imageops::resize(&piece, W as u32, H as u32, imageops::FilterType::Lanczos3);
    if r.unit() < 0.5 {
        imageops::flip_horizontal_in_place(&mut small);
    }
    let (light, colour) = (r.between(0.8, 1.35), r.between(0.7, 1.5));
    for dot in small.pixels_mut() {
        let grey = dot.0.iter().map(|&v| f64::from(v)).sum::<f64>() / 3.0;
        dot.0 = dot.0.map(|v| ((grey + (f64::from(v) - grey) * colour) * light).round().clamp(0.0, 255.0) as u8);
    }
    if r.unit() < 0.3 {
        for _ in 0..1 + r.below(2) {
            draw_on(&mut small, r);
        }
    }
    if !fonts.is_empty() && r.unit() < 0.8 {
        for _ in 0..1 + r.below(4) {
            let font = r.below(fonts.len());
            write_on(&mut small, &fonts[font], r);
        }
    }
    Some(small)
}

/// A gain that wanders as a path's does: complex, Gaussian, `spread` Hz wide.
fn gain(len: usize, spread: f64, r: &mut Rng) -> impl Fn(usize) -> (f64, f64) + use<> {
    let step = ((RATE / (24.0 * spread)) as usize).max(8);
    let keep = (-TAU * spread * step as f64 / RATE / 1.6).exp();
    let mut course = || {
        let (mut x, mut y) = (r.normal(), 0.0);
        let mut v: Vec<f64> = (0..len / step + 3).map(|_| { x = keep * x + (1.0 - keep * keep).sqrt() * r.normal(); y = keep * y + (1.0 - keep) * x; y }).collect();
        let size = (v.iter().map(|v| v * v).sum::<f64>() / v.len() as f64 * 2.0).sqrt() + 1e-9;
        v.iter_mut().for_each(|v| *v /= size);
        v
    };
    let (a, b) = (course(), course());
    move |i| {
        let (k, f) = (i / step, (i % step) as f64 / step as f64);
        (a[k] * (1.0 - f) + a[k + 1] * f, b[k] * (1.0 - f) + b[k + 1] * f)
    }
}
/// The receiver's filter.
fn band(x: &[f32], low: f64, high: f64) -> Vec<f32> {
    let mut h: Vec<f32> = (-60i32..=60).map(|t| {
        let t = f64::from(t);
        let w = 0.54 + 0.46 * (PI * t / 61.0).cos();
        (w * if t == 0.0 { 2.0 * (high - low) / RATE } else { ((TAU * high / RATE * t).sin() - (TAU * low / RATE * t).sin()) / (PI * t) }) as f32
    }).collect();
    h.resize(128, 0.0); // whole eights, which the compiler does at once
    let mut padded = vec![0f32; 60];
    padded.extend_from_slice(x);
    padded.resize(x.len() + 127, 0.0);
    padded.windows(128).map(|w| {
        let mut lanes = [0f32; 8];
        for (a, b) in w.chunks_exact(8).zip(h.chunks_exact(8)) {
            for i in 0..8 { lanes[i] += a[i] * b[i]; }
        }
        lanes.iter().sum()
    }).collect()
}

/// Recordings of the band with no picture on it: noise as it really is there.
/// WAV files of 16 bits, at any rate.
pub fn noises(dir: &Path) -> Result<Vec<Vec<f32>>, String> {
    let mut paths = Vec::new();
    files(dir, &["wav"], &mut paths);
    let mut all = Vec::new();
    for path in paths {
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let whole = |at: usize, n: usize| bytes.get(at..at + n).map_or(0, |b| b.iter().rev().fold(0usize, |v, &b| v << 8 | usize::from(b)));
        let (mut at, mut size, mut ways, mut rate, mut bits) = (12, 0, 0, 0, 0);
        while at + 8 <= bytes.len() {
            let name = &bytes[at..at + 4];
            size = whole(at + 4, 4);
            if name == b"fmt " { (ways, rate, bits) = (whole(at + 10, 2), whole(at + 12, 4), whole(at + 22, 2)); }
            if name == b"data" { break; }
            at += 8 + size + size % 2;
        }
        if bits != 16 || ways == 0 || rate == 0 || at + 8 >= bytes.len() { return Err(format!("{}: not a WAV file of 16 bits", path.display())); }
        let sound: Vec<f32> = bytes[at + 8..(at + 8 + size).min(bytes.len())].chunks_exact(2 * ways).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect();
        // The mean over each of our samples; a receiver's sound has nothing above 3 kHz to fold.
        let ratio = rate as f64 / RATE;
        let ours: Vec<f32> = (0..(sound.len() as f64 / ratio) as usize).map(|i| {
            let from = (i as f64 * ratio) as usize;
            let some = &sound[from..(((i + 1) as f64 * ratio) as usize).max(from + 1).min(sound.len())];
            some.iter().sum::<f32>() / some.len() as f32
        }).collect();
        let size = (ours.iter().map(|v| v * v).sum::<f32>() / ours.len().max(1) as f32).sqrt();
        if ours.len() > RATE as usize && size > 0.0 { all.push(ours.iter().map(|v| v / size).collect()); }
    }
    Ok(all)
}

/// What else is on the band, `noise` being the noise's size: a carrier, a
/// Morse station, speech on a frequency beside, or another picture.
fn others(y: &mut [f32], rgba: &[u8], noise: f64, power: f64, r: &mut Rng) {
    if r.unit() < 0.15 {
        let (f, loud) = (r.between(400.0, 2700.0), noise * r.between(0.4, 1.8));
        y.iter_mut().enumerate().for_each(|(i, v)| *v += (loud * (TAU * f * i as f64 / RATE).sin()) as f32);
    }
    if r.unit() < 0.1 {
        let (f, loud, dot) = (r.between(1100.0, 2500.0), noise * r.between(0.4, 2.5), r.between(0.04, 0.1) * RATE);
        let (mut on, mut left, mut size) = (false, 0.0, 0.0);
        for (i, v) in y.iter_mut().enumerate() {
            if left <= 0.0 { on = !on; left = dot * *r.pick(&if on { [1.0, 1.0, 3.0] } else { [1.0, 1.0, 7.0] }); }
            left -= 1.0;
            size += (if on { loud } else { 0.0 } - size) * 0.02;
            *v += (size * (TAU * f * i as f64 / RATE).sin()) as f32;
        }
    }
    if r.unit() < 0.1 {
        let f = if r.unit() < 0.5 { r.between(300.0, 900.0) } else { r.between(2200.0, 2700.0) };
        let (wide, loud, pace) = (r.between(100.0, 350.0), noise * r.between(1.0, 5.0), r.between(2.0, 5.0));
        let (keep, mut x) = ((-TAU * wide / RATE).exp(), 0.0);
        for (i, v) in y.iter_mut().enumerate() {
            let t = i as f64 / RATE;
            x = keep * x + (1.0 - keep * keep).sqrt() * r.normal();
            *v += (loud * x * ((TAU * pace * t).sin() + (TAU * 0.31 * t).sin()).max(0.0) * (TAU * f * t).sin()) as f32;
        }
    }
    if r.unit() < 0.1 {
        let mode = *r.pick(&MODES.iter().filter(|m| m.width == 320 && m.height == 256).collect::<Vec<_>>());
        let turned: Vec<u8> = rgba.chunks_exact(4).rev().flatten().copied().collect();
        let other = transmit(mode, &turned, Air { rate: RATE, offset: r.between(-150.0, 150.0), ppm: r.between(-80.0, 80.0), phase: 0.0 });
        let (at, loud) = (r.below(other.len()), (2.0 * power).sqrt() * r.between(0.05, 0.35));
        y.iter_mut().zip(&other[at..]).for_each(|(v, o)| *v += loud as f32 * o);
    }
}

/// A receiver's automatic gain: a crash turns everything down for a while.
fn hold(y: &mut [f32], r: &mut Rng) {
    let (slow, much) = ((-1.0 / (r.between(0.05, 0.8) * RATE)).exp() as f32, r.between(0.5, 1.0) as f32);
    let mut peak = 0.0;
    for v in y {
        peak = (peak * slow).max(v.abs()).max(1e-4);
        *v *= peak.powf(-much);
    }
}

/// A value between samples, by a cubic through the four about it.
fn between(y: &[f32], at: f64) -> f32 {
    let (i, t) = (at.floor() as i64, (at - at.floor()) as f32);
    let [a, b, c, d] = [-1, 0, 1, 2].map(|k| usize::try_from(i + k).ok().and_then(|i| y.get(i)).copied().unwrap_or(0.0));
    b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
}

/// An uneven clock, of a sound card or of a program that keeps two of them
/// together: lines wander aside by up to a millisecond or two, and come back.
fn wander(y: &[f32], r: &mut Rng) -> Vec<f32> {
    let waves: Vec<(f64, f64, f64)> = (0..3).map(|_| {
        let long = r.between(0.7f64.ln(), 60f64.ln()).exp() * RATE;
        (r.between(0.1f64.ln(), 1f64.ln()).exp() * RATE / 1000.0, TAU / long, r.between(0.0, TAU))
    }).collect();
    (0..y.len()).map(|i| between(y, i as f64 + waves.iter().map(|(size, turn, from)| size * (turn * i as f64 + from).sin()).sum::<f64>())).collect()
}

/// Sound that a computer in between lost, played twice, or was late with: what
/// follows lies aside, to the left or to the right.
fn stumble(y: &mut Vec<f32>, r: &mut Rng) {
    for _ in 0..*r.pick(&[1, 1, 1, 2, 3, 5]) {
        let long = (r.between(1f64.ln(), 40f64.ln()).exp() * RATE / 1000.0) as usize;
        let at = r.below(y.len() - long);
        match r.below(4) {
            0 | 1 => { y.drain(at..at + long); }
            2 => { let twice = y[at..at + long].to_vec(); y.splice(at..at, twice); }
            _ => { y.splice(at..at, vec![0.0; long]); }
        }
    }
}

/// The audio of a picture after an HF path: ways through the ionosphere that
/// fade, some longer than others and changing as they go, noise, static crashes,
/// other stations, the receiver's filter and gain, a clock that is not even, and
/// sound that got lost. One in five is strong and steady: the network must also
/// learn to leave a good card good.
fn path(mode: &Mode, rgba: &[u8], noises: &[Vec<f32>], r: &mut Rng) -> Vec<f32> {
    let air = Air { rate: RATE, offset: r.between(-60.0, 60.0), ppm: r.between(-80.0, 80.0), phase: 0.0 };
    let (a, b) = (transmit(mode, rgba, air), transmit(mode, rgba, Air { phase: PI / 2.0, ..air }));
    let (lead, len) = (7000, a.len());
    let mut y = vec![0f32; len + 2 * lead];
    let strong = r.unit() < 0.2;
    let calm = strong || r.unit() < 0.2;
    let spread = r.between(0.05f64.ln(), 0.9f64.ln()).exp();
    let (one, steady) = (gain(len, spread, r), r.between(0.3, 1.3));
    for i in 0..len {
        let (now, p) = ((f64::from(a[i]), f64::from(b[i])), one(i));
        y[lead + i] = if calm { now.0 } else { (steady + p.0) * now.0 + p.1 * now.1 } as f32;
    }
    // Echoes, 0.3 to 4 ms late, which may change by half a millisecond on the
    // way. While one is louder than the rest, all dots lie aside by as much.
    let echoes = if calm { 0 } else { *r.pick(&[1, 1, 1, 2, 3]) };
    for _ in 0..echoes {
        let loud = if r.unit() < 0.5 { r.between(0.3, 1.1) } else { r.between(0.0, 0.3) };
        let (late, swing) = (r.between(0.3f64.ln(), 4f64.ln()).exp() * RATE / 1000.0, r.between(0.0, 0.5) * RATE / 1000.0);
        let (two, turn, from) = (gain(len, spread, r), TAU / (r.between(20.0, 200.0) * RATE), r.between(0.0, TAU));
        for i in 0..len {
            let (q, then) = (two(i), i as f64 - (late + swing * (turn * i as f64 + from).sin()).max(0.0));
            y[lead + i] += (loud * (q.0 * f64::from(between(&a, then)) + q.1 * f64::from(between(&b, then)))) as f32;
        }
    }
    let power = y.iter().map(|&v| f64::from(v * v)).sum::<f64>() / len as f64;
    // Signal to noise as reports give it, in 2.5 kHz.
    let db = if strong { r.between(21.0, 45.0) } else { r.between(3.0, 21.0) };
    let noise = (power * 10f64.powf(-db / 10.0) * (RATE / 2.0) / 2500.0).sqrt();
    if noises.is_empty() || r.unit() < 0.5 {
        y.iter_mut().for_each(|v| *v += (noise * r.normal()) as f32);
    } else {
        // Already through a receiver's filter: all of its power lies in the voice channel.
        let (real, size) = (r.pick(noises), (power * 10f64.powf(-db / 10.0)).sqrt() as f32);
        let from = r.below(real.len());
        y.iter_mut().zip(real[from..].iter().chain(real.iter().cycle())).for_each(|(v, n)| *v += size * n);
    }
    if r.unit() < 0.5 {
        let crashes = r.between(0.05, 1.2) * y.len() as f64 / RATE;
        for _ in 0..crashes as usize {
            let (at, long, big) = (r.below(y.len()), r.between(0.002, 0.05) * RATE, noise * r.between(3.0, 14.0));
            for (i, v) in y[at..].iter_mut().take(long as usize).enumerate() { *v += (big * r.normal() * (-3.0 * i as f64 / long).exp()) as f32; }
        }
    }
    if !strong { others(&mut y, rgba, noise, power, r); }
    let (low, high) = *r.pick(&[(200.0, 2900.0), (300.0, 2700.0), (300.0, 2700.0), (300.0, 2500.0), (650.0, 2290.0)]);
    let mut y = band(&y, low, high);
    if r.unit() < 0.3 { hold(&mut y, r); }
    if r.unit() < 0.2 { y = wander(&y, r); }
    if r.unit() < 0.2 { stumble(&mut y, r); }
    y
}

fn receive(audio: &[f32]) -> Option<Card> {
    let mut receiver = Receiver::unseen();
    receiver.push(audio, RATE);
    receiver.finish();
    receiver.events().find_map(|e| if let Event::End(Some(card)) = e { Some(*card) } else { None })
}

/// Writes a card, all of it or nothing; false if that failed.
fn keep(file: &Path, plain: &[u8]) -> bool {
    // Another of these programs may be at the same card.
    let new = file.with_extension(format!("{}.new", std::process::id()));
    stored::pack(plain).and_then(|bytes| std::fs::write(&new, bytes)).and_then(|()| std::fs::rename(&new, file)).is_ok()
}

/// What to make.
pub struct Order<'a> {
    pub photos: &'a Path,
    /// Recordings of the band; without them all noise is made up.
    pub noise: Option<&'a Path>,
    pub out: &'a Path,
    pub count: usize,
    pub seed: u64,
    /// With all cards made, go on replacing them, the oldest first, until stopped.
    pub renew: bool,
}

pub fn make(order: &Order) -> Result<(), String> {
    let &Order { photos, noise, out, count, seed, renew } = order;
    let noises = noise.map_or(Ok(Vec::new()), noises)?;
    let (mut paths, fonts) = (Vec::new(), fonts());
    files(photos, &["jpg", "jpeg", "png", "webp"], &mut paths);
    if paths.is_empty() { return Err(format!("no photographs in {}", photos.display())); }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} photographs, {} typefaces, {} recordings of noise", paths.len(), fonts.len(), noises.len());
    // The common modes, the quick ones more often: they need it more.
    let modes: Vec<&Mode> = ["S1", "S1", "M1", "M1", "M2", "M2", "M2", "S2", "S2", "SDX"].iter().filter_map(|id| MODES.iter().find(|m| m.id == *id)).collect();
    let (next, made, renewing) = (AtomicUsize::new(0), AtomicUsize::new(0), OnceLock::new());
    let started = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs());
    std::thread::scope(|scope| {
        for _ in 0..crate::cores() {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count && !renew { break; }
                let file = out.join(format!("{seed}_{:06}.card", i % count));
                if i < count {
                    if stored::is_packed(&file) { continue; }
                    // One from before they were packed.
                    if let Some(plain) = std::fs::read(&file).ok().filter(|b| b.len() == stored::PLAIN) { keep(&file, &plain); continue; }
                } else {
                    // One a second is new enough: more would only wear out the processor and the disk.
                    let due = *renewing.get_or_init(Instant::now) + Duration::from_secs((i - count) as u64);
                    std::thread::sleep(due.saturating_duration_since(Instant::now()));
                }
                // New ones for old must be new, also when this is started again.
                let seed = if i < count { seed } else { seed.wrapping_add(started).wrapping_add(u64::from(std::process::id()) << 32) };
                let mut r = Rng(seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64).wrapping_mul(0xD134_2543_DE82_EF95));
                let Some(sent) = picture(&paths[i % paths.len()], &fonts, &mut r) else { continue };
                let rgba: Vec<u8> = sent.pixels().flat_map(|p| [p.0[0], p.0[1], p.0[2], 255]).collect();
                let mode = *r.pick(&modes);
                // Only cards received whole: their dots lie where they were sent from.
                let Some(card) = receive(&path(mode, &rgba, &noises, &mut r)).filter(|c| c.complete && c.mode.id == mode.id && c.rows == H) else { continue };
                let Some(Evidence { trust, sound, dot }) = card.evidence else { continue };
                let mut bytes = Vec::with_capacity(stored::PLAIN);
                for picture in [&rgba, &card.cleaned, &card.received] { for c in 0..3 { bytes.extend(picture.iter().skip(c).step_by(4)); } }
                trust.iter().for_each(|t| bytes.extend(t));
                bytes.extend(sound);
                bytes.extend(dot.to_le_bytes());
                if keep(&file, &bytes) {
                    let n = made.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_multiple_of(50) { println!("{n} cards"); }
                }
            });
        }
    });
    println!("{} new cards in {}", made.load(Ordering::Relaxed), out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone read off between its samples is still that tone, and a clock that wanders comes back.
    #[test]
    fn time_can_be_bent() {
        let tone = |at: f64| (TAU * 1900.0 * at / RATE).sin() as f32;
        let y: Vec<f32> = (0..12_000).map(|i| tone(i as f64)).collect();
        for at in [100.0, 100.25, 733.5, 5000.9] { assert!((between(&y, at) - tone(at)).abs() < 0.1, "at {at}: {}, not {}", between(&y, at), tone(at)); }
        let slow: Vec<f32> = (0..12_000).map(|i| i as f32).collect();
        let bent = wander(&slow, &mut Rng(2));
        let most = bent.iter().zip(&slow).skip(50).take(11_900).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(most > 1.0 && most <= 36.5, "aside by {most} samples");
    }

    /// Two channels at 48 kHz: the left one, at our rate and of size one, without what follows the sound.
    #[test]
    fn recordings_are_read() {
        let dir = std::env::temp_dir().join("postcard-noise");
        std::fs::create_dir_all(&dir).unwrap();
        let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
        wav.extend([48_000u32.to_le_bytes(), 192_000u32.to_le_bytes(), [4, 0, 16, 0]].concat());
        wav.extend(b"data");
        wav.extend((4 * 96_000u32).to_le_bytes());
        for i in 0..96_000 {
            let left = (8000.0 * (TAU * 1000.0 * f64::from(i) / 48_000.0).sin()) as i16;
            wav.extend([left.to_le_bytes(), 9999i16.to_le_bytes()].concat());
        }
        wav.extend(b"LIST\x04\0\0\0\xff\x7f\xff\x7f");
        std::fs::write(dir.join("band.wav"), wav).unwrap();
        let sound = noises(&dir).unwrap();
        assert_eq!((sound.len(), sound[0].len()), (1, 24_000));
        // A sine of size one reaches the root of two, twelve samples a turn.
        assert!((sound[0].iter().copied().fold(0.0, f32::max) - 2f32.sqrt()).abs() < 0.03);
        assert!((0..12_000).all(|i| (sound[0][i] - sound[0][i + 12]).abs() < 0.01));
    }
}
