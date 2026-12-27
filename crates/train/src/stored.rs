//! A card's file. As plain numbers a card takes 7.6 MB, most of it what the
//! sound said; packed it takes about 2. Each number is stored as how far it is
//! from what those beside it lead one to expect, and then deflated. The pictures
//! come back exactly. The tones, which are uncertain by more than that anyway,
//! are rounded to 1.5 dB, and the brightnesses heard to 4 of 255.
//!
//! Strips of 32 rows are packed by themselves: a part can be read alone.

use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
use postcard_core::hear::EARS;

use crate::{H, W};

/// Bytes of a card as plain numbers: planes one after the other, the picture
/// sent (3), as cleaned (3), as received (3), the trust in each colour (3);
/// what the sound said, row by row; and how many milliseconds a dot lasts.
pub const PLAIN: usize = (PLANES + 3 * EARS) * W * H + 4;
const PLANES: usize = 12;
const MARK: &[u8; 8] = b"card v3\n";
const ROWS: usize = 32;
const STRIPS: usize = H / ROWS;
/// The mark, how long a dot is, and the size of each strip.
const HEAD: usize = 12 + 4 * STRIPS;

/// Some rows of a card.
pub struct Part {
    /// Twelve planes.
    pub pictures: Vec<u8>,
    /// Row by row, red, green and blue, `EARS` lines each.
    pub sound: Vec<u8>,
    pub dot: f32,
}

fn step(ear: usize) -> u16 { if ear < EARS - 3 { 8 } else { 4 } }

/// What to expect of a dot, from those to the left, above, and between the two.
fn expected(left: u8, above: u8, corner: u8) -> u8 {
    let (low, high) = (left.min(above), left.max(above));
    if corner >= high { low } else if corner <= low { high } else { left.wrapping_add(above).wrapping_sub(corner) }
}

pub fn pack(plain: &[u8]) -> Result<Vec<u8>> {
    let mut out = [MARK, &plain[PLAIN - 4..]].concat();
    out.resize(HEAD, 0);
    for strip in 0..STRIPS {
        let (top, mut rest) = (strip * ROWS, Vec::with_capacity((PLANES + 3 * EARS) * ROWS * W));
        for plane in 0..PLANES {
            for y in top..top + ROWS {
                let row = &plain[(plane * H + y) * W..][..W];
                let above = if y > top { &plain[(plane * H + y - 1) * W..][..W] } else { &[0; W] };
                let (mut left, mut corner) = (0, 0);
                for (&v, &above) in row.iter().zip(above) {
                    rest.push(v.wrapping_sub(if y > top { expected(left, above, corner) } else { left }));
                    (left, corner) = (v, above);
                }
            }
        }
        for ear in 0..EARS {
            for line in 3 * top..3 * (top + ROWS) {
                let mut left = 0;
                for &v in &plain[(PLANES * H + line * EARS + ear) * W..][..W] {
                    let v = ((u16::from(v) + step(ear) / 2) / step(ear)) as u8;
                    rest.push(v.wrapping_sub(left));
                    left = v;
                }
            }
        }
        let mut deflate = DeflateEncoder::new(Vec::new(), Compression::new(4));
        deflate.write_all(&rest)?;
        let packed = deflate.finish()?;
        out[12 + 4 * strip..][..4].copy_from_slice(&(packed.len() as u32).to_le_bytes());
        out.extend(packed);
    }
    Ok(out)
}

/// Whether this is a card's file as `pack` makes them.
pub fn is_packed(path: &Path) -> bool {
    let mut mark = [0; 8];
    File::open(path).and_then(|f| f.read_exact_at(&mut mark, 0)).is_ok() && mark == *MARK
}

/// `h` rows from `top` on.
pub fn read(path: &Path, top: usize, h: usize) -> Result<Part> {
    let (file, mut head) = (File::open(path)?, [0; HEAD]);
    file.read_exact_at(&mut head, 0)?;
    if head[..8] != *MARK { return Err(Error::new(ErrorKind::InvalidData, "not a card of this version")); }
    let number = |at: usize| [head[at], head[at + 1], head[at + 2], head[at + 3]];
    let mut part = Part { pictures: vec![0; PLANES * h * W], sound: vec![0; h * 3 * EARS * W], dot: f32::from_le_bytes(number(8)) };
    let (mut at, mut packed, mut rest) = (HEAD as u64, Vec::new(), Vec::new());
    for strip in 0..STRIPS {
        let (size, from) = (u32::from_le_bytes(number(12 + 4 * strip)) as usize, at);
        at += size as u64;
        let (first, end) = (strip * ROWS, (strip + 1) * ROWS);
        if end <= top || first >= top + h { continue; }
        packed.resize(size, 0);
        file.read_exact_at(&mut packed, from)?;
        rest.resize((PLANES + 3 * EARS) * ROWS * W, 0);
        DeflateDecoder::new(&packed[..]).read_exact(&mut rest)?;
        let (pictures, sound) = rest.split_at_mut(PLANES * ROWS * W);
        let wanted = |y: usize| (top..top + h).contains(&y).then(|| y - top);
        for (plane, rows) in pictures.chunks_exact_mut(ROWS * W).enumerate() {
            let mut above = [0; W];
            for (y, row) in (first..end).zip(rows.chunks_exact_mut(W)) {
                let (mut left, mut corner) = (0u8, 0);
                for (v, &above) in row.iter_mut().zip(&above) {
                    *v = v.wrapping_add(if y > first { expected(left, above, corner) } else { left });
                    (left, corner) = (*v, above);
                }
                above.copy_from_slice(row);
                if let Some(y) = wanted(y) { part.pictures[(plane * h + y) * W..][..W].copy_from_slice(row); }
            }
        }
        for (ear, lines) in sound.chunks_exact(3 * ROWS * W).enumerate() {
            for (line, row) in (3 * first..3 * end).zip(lines.chunks_exact(W)) {
                let Some(y) = wanted(line / 3) else { continue };
                let mut left = 0u8;
                for (to, &v) in part.sound[((3 * y + line % 3) * EARS + ear) * W..][..W].iter_mut().zip(row) {
                    left = left.wrapping_add(v);
                    *to = (u16::from(left) * step(ear)).min(255) as u8;
                }
            }
        }
    }
    Ok(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_comes_back_as_it_was() {
        let mut rng = crate::Rng(3);
        let mut plain: Vec<u8> = (0..PLAIN).map(|i| ((i % W) as f64 * 0.7 + 12.0 * rng.normal()).clamp(0.0, 255.0) as u8).collect();
        plain[5000..5400].fill(255);
        plain[(PLANES * H + 700) * W..][..900].fill(255);
        let path = std::env::temp_dir().join(format!("postcard-{}.card", std::process::id()));
        std::fs::write(&path, pack(&plain).expect("packed")).expect("written");
        assert!(is_packed(&path));
        for (top, h) in [(0, H), (0, 128), (46, 128), (128, 128), (31, 2)] {
            let part = read(&path, top, h).expect("read");
            for plane in 0..PLANES { assert_eq!(part.pictures[plane * h * W..][..h * W], plain[(plane * H + top) * W..][..h * W]); }
            for (i, (&a, &b)) in part.sound.iter().zip(&plain[(PLANES * H + top * 3 * EARS) * W..]).enumerate() {
                assert!(u16::from(a.abs_diff(b)) <= step(i / W % EARS) / 2, "{b} came back as {a}");
            }
            assert_eq!(part.dot.to_le_bytes(), plain[PLAIN - 4..]);
        }
        std::fs::remove_file(&path).expect("removed");
    }
}
