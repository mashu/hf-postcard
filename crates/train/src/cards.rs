//! Cards to learn from: photographs with the lettering operators put on them,
//! sent by Postcard's transmitter over made-up HF paths, and received by its
//! receiver. The damage is thus the damage that real cards have.
//!
//! One file a card, planes of bytes one after the other: the picture sent (3),
//! as cleaned (3), as received (3), the trust in each colour (3).

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use image::{RgbImage, imageops};
use postcard_core::{Air, Card, Event, MODES, Mode, Receiver, transmit};

use crate::{H, Rng, W};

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
fn band(x: &[f64], low: f64, high: f64) -> Vec<f32> {
    let h: Vec<f64> = (-60i32..=60).map(|t| {
        let t = f64::from(t);
        let w = 0.54 + 0.46 * (PI * t / 61.0).cos();
        w * if t == 0.0 { 2.0 * (high - low) / RATE } else { ((TAU * high / RATE * t).sin() - (TAU * low / RATE * t).sin()) / (PI * t) }
    }).collect();
    let mut padded = vec![0.0; 60];
    padded.extend_from_slice(x);
    padded.resize(x.len() + 120, 0.0);
    padded.windows(121).map(|w| w.iter().zip(&h).map(|(a, b)| a * b).sum::<f64>() as f32).collect()
}

/// The audio of a picture after an HF path: two ways through the ionosphere
/// that fade, noise, static crashes, now and then a carrier. One in five is
/// strong and steady: the network must also learn to leave a good card good.
fn path(mode: &Mode, rgba: &[u8], r: &mut Rng) -> Vec<f32> {
    let air = Air { rate: RATE, offset: r.between(-60.0, 60.0), ppm: r.between(-80.0, 80.0), phase: 0.0 };
    let (a, b) = (transmit(mode, rgba, air), transmit(mode, rgba, Air { phase: PI / 2.0, ..air }));
    let (lead, len) = (7000, a.len());
    let mut y = vec![0f64; len + 2 * lead];
    let strong = r.unit() < 0.2;
    let calm = strong || r.unit() < 0.2;
    let spread = r.between(0.05f64.ln(), 0.9f64.ln()).exp();
    let (one, two) = (gain(len, spread, r), gain(len, spread, r));
    let steady = r.between(0.3, 1.3);
    let late = (r.between(0.4, 3.0) * RATE / 1000.0) as usize;
    let second = if r.unit() < 0.35 { r.between(0.3, 0.9) } else { r.between(0.0, 0.3) };
    for i in 0..len {
        let at = |i: usize| (f64::from(a[i]), f64::from(b[i]));
        let (now, then) = (at(i), at(i.saturating_sub(late)));
        let (p, q) = (one(i), two(i));
        y[lead + i] = if calm { now.0 } else { (steady + p.0) * now.0 + p.1 * now.1 + second * (q.0 * then.0 + q.1 * then.1) };
    }
    let power = y.iter().map(|v| v * v).sum::<f64>() / len as f64;
    // Signal to noise as reports give it, in 2.5 kHz.
    let db = if strong { r.between(21.0, 45.0) } else { r.between(3.0, 21.0) };
    let noise = (power * 10f64.powf(-db / 10.0) * (RATE / 2.0) / 2500.0).sqrt();
    y.iter_mut().for_each(|v| *v += noise * r.normal());
    if r.unit() < 0.5 {
        let crashes = r.between(0.05, 1.2) * y.len() as f64 / RATE;
        for _ in 0..crashes as usize {
            let (at, long, big) = (r.below(y.len()), r.between(0.002, 0.05) * RATE, noise * r.between(3.0, 14.0));
            for (i, v) in y[at..].iter_mut().take(long as usize).enumerate() { *v += big * r.normal() * (-3.0 * i as f64 / long).exp(); }
        }
    }
    if r.unit() < 0.15 {
        let (f, loud) = (r.between(400.0, 2700.0), noise * r.between(0.4, 1.8));
        y.iter_mut().enumerate().for_each(|(i, v)| *v += loud * (TAU * f * i as f64 / RATE).sin());
    }
    let (low, high) = *r.pick(&[(200.0, 2900.0), (300.0, 2700.0), (300.0, 2700.0), (300.0, 2500.0), (650.0, 2290.0)]);
    band(&y, low, high)
}

fn receive(audio: &[f32]) -> Option<Card> {
    let mut receiver = Receiver::new();
    receiver.push(audio, RATE);
    receiver.finish();
    receiver.events().find_map(|e| if let Event::End(Some(card)) = e { Some(*card) } else { None })
}

pub fn make(photos: &Path, out: &Path, count: usize, seed: u64) -> Result<(), String> {
    let (mut paths, fonts) = (Vec::new(), fonts());
    files(photos, &["jpg", "jpeg", "png", "webp"], &mut paths);
    if paths.is_empty() { return Err(format!("no photographs in {}", photos.display())); }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} photographs, {} typefaces", paths.len(), fonts.len());
    // The common modes, the quick ones more often: they need it more.
    let modes: Vec<&Mode> = ["S1", "S1", "M1", "M1", "M2", "M2", "M2", "S2", "S2"].iter().filter_map(|id| MODES.iter().find(|m| m.id == *id)).collect();
    let (next, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count { break; }
                let file = out.join(format!("{seed}_{i:06}.card"));
                if file.exists() { continue; }
                let mut r = Rng(seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64).wrapping_mul(0xD134_2543_DE82_EF95));
                let Some(sent) = picture(&paths[i % paths.len()], &fonts, &mut r) else { continue };
                let rgba: Vec<u8> = sent.pixels().flat_map(|p| [p.0[0], p.0[1], p.0[2], 255]).collect();
                let mode = *r.pick(&modes);
                // Only cards received whole: their dots lie where they were sent from.
                let Some(card) = receive(&path(mode, &rgba, &mut r)).filter(|c| c.complete && c.mode.id == mode.id && c.rows == H) else { continue };
                let Some(trust) = card.trust else { continue };
                let mut bytes = Vec::with_capacity(12 * W * H);
                for picture in [&rgba, &card.cleaned, &card.received] { for c in 0..3 { bytes.extend(picture.iter().skip(c).step_by(4)); } }
                trust.iter().for_each(|t| bytes.extend(t));
                if std::fs::write(file.with_extension("new"), bytes).and_then(|()| std::fs::rename(file.with_extension("new"), &file)).is_ok() {
                    let n = made.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_multiple_of(50) { println!("{n} cards"); }
                }
            });
        }
    });
    println!("{} cards in {}", made.load(Ordering::Relaxed), out.display());
    Ok(())
}
