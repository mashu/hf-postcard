//! Sound as FLAC: every sample kept exactly, in about half the room. One
//! channel of 16 bits. The format is that of RFC 9639.

/// Samples coded together.
const BLOCK: usize = 4096;
/// Samples that the next one is foretold from. What comes through an SSB
/// filter leaves much of the band empty, and so can be foretold well.
const ORDER: usize = 12;
/// Bits of each weight, its sign included.
const FINE: u32 = 15;

#[derive(Default)]
struct Bits {
    out: Vec<u8>,
    held: u64,
    n: u32,
}
impl Bits {
    /// The lowest `n` bits of `v`, 32 at most.
    fn put(&mut self, v: u32, n: u32) {
        self.held = self.held << n | u64::from(v) & ((1 << n) - 1);
        self.n += n;
        while self.n >= 8 {
            self.n -= 8;
            self.out.push((self.held >> self.n) as u8);
        }
    }
    fn signed(&mut self, v: i32, n: u32) {
        self.put(v as u32, n);
    }
    /// So many noughts, and a one.
    fn unary(&mut self, mut zeros: u32) {
        while zeros >= 32 {
            self.put(0, 32);
            zeros -= 32;
        }
        self.put(1, zeros + 1);
    }
    fn whole(&mut self) {
        if self.n > 0 {
            self.put(0, 8 - self.n);
        }
    }
}

/// A cyclic check, highest bit first: eight bits of it or sixteen.
fn check(bytes: &[u8], poly: u32, width: u32) -> u32 {
    let top = 1 << (width - 1);
    bytes.iter().fold(0, |sum, &b| {
        (0..8).fold(sum ^ u32::from(b) << (width - 8), |s, _| if s & top != 0 { s << 1 ^ poly } else { s << 1 }) & ((top << 1) - 1)
    })
}

/// A frame's number, written as UTF-8 writes a character's.
fn number(bits: &mut Bits, v: u32) {
    if v < 0x80 {
        return bits.put(v, 8);
    }
    let more = (1..6).find(|&k| v < 1 << (6 - k + 6 * k)).unwrap_or(6);
    bits.put((0xFF00 >> (more + 1)) & 0xFF | v >> (6 * more), 8);
    for k in (0..more).rev() {
        bits.put(0x80 | v >> (6 * k) & 0x3F, 8);
    }
}

/// The weights that foretell a block best, as whole numbers, and how far their sum is shifted down.
fn weights(x: &[i32]) -> Option<([i32; ORDER], u32)> {
    if x.len() <= 4 * ORDER {
        return None;
    }
    let half = (x.len() - 1) as f64 / 2.0;
    let seen: Vec<f64> = x.iter().enumerate().map(|(i, &v)| f64::from(v) * (1.0 - ((i as f64 - half) / (half + 1.0)).powi(2))).collect();
    let alike: Vec<f64> = (0..=ORDER).map(|lag| seen.iter().zip(&seen[lag..]).map(|(a, b)| a * b).sum()).collect();
    // Levinson and Durbin's way through the equations.
    let mut left = alike[0] * (1.0 + 1e-9);
    if left <= 0.0 {
        return None;
    }
    let mut w = [0f64; ORDER];
    for i in 0..ORDER {
        let k = (alike[i + 1] - (0..i).map(|j| w[j] * alike[i - j]).sum::<f64>()) / left;
        let before = w;
        for j in 0..i {
            w[j] -= k * before[i - 1 - j];
        }
        w[i] = k;
        left *= 1.0 - k * k;
        if left.is_nan() || left <= 0.0 {
            return None;
        }
    }
    let largest = w.iter().fold(0f64, |m, v| m.max(v.abs()));
    let limit = f64::from((1 << (FINE - 1)) - 1);
    let shift = (0..=15).rev().find(|&s| largest * f64::from(1 << s) < limit)?;
    // What rounding leaves over is passed on to the next.
    let mut over = 0.0;
    Some((w.map(|v| {
        let v = v * f64::from(1 << shift) + over;
        let whole = v.round().clamp(-limit, limit);
        over = v - whole;
        whole as i32
    }), shift))
}

/// What is left of each sample after the first ones, folded so that small is small whatever its sign.
fn left(x: &[i32], w: &[i32], shift: u32) -> Option<Vec<u32>> {
    (w.len()..x.len()).map(|i| {
        let told = x[i - w.len()..i].iter().rev().zip(w).map(|(&v, &w)| i64::from(v) * i64::from(w)).sum::<i64>() >> shift;
        let v = i32::try_from(i64::from(x[i]) - told).ok().filter(|v| v.abs() < 1 << 24)?;
        Some((v << 1 ^ v >> 31) as u32)
    }).collect()
}

/// The remainders in Rice's code: parts of a block, each with the split that suits it, and their size in bits.
struct Coded {
    parts: Vec<(u32, Vec<u32>)>,
    size: u64,
}
fn code(rest: Vec<u32>, n: usize, order: usize) -> Coded {
    let parts = if n % 16 == 0 && n / 16 > order { 16 } else { 1 };
    let mut at = 0;
    let mut size = 0;
    let parts = (0..parts).map(|p| {
        let to = (p + 1) * n / parts - order;
        let part = rest[at..to].to_vec();
        at = to;
        let cost = |k: u32| part.iter().map(|&v| u64::from(v >> k) + 1 + u64::from(k)).sum::<u64>();
        let best = (0..=14).min_by_key(|&k| cost(k)).unwrap_or(0);
        size += 4 + cost(best);
        (best, part)
    }).collect();
    Coded { parts, size }
}

fn block(out: &mut Vec<u8>, x: &[i32], rate: u32, no: u32) {
    let mut bits = Bits::default();
    bits.put(0xFFF8, 16);
    let full = x.len() == BLOCK;
    bits.put(if full { 0b1100 } else { 0b0111 }, 4);
    bits.put(0b1101, 4); // the rate follows, in Hz
    bits.put(0b0000_1000, 8); // one channel, 16 bits
    number(&mut bits, no);
    if !full {
        bits.put(x.len() as u32 - 1, 16);
    }
    bits.put(rate, 16);
    let sum = check(&bits.out, 0x07, 8);
    bits.put(sum, 8);

    let plain = left(x, &[], 0).map(|rest| code(rest, x.len(), 0));
    let told = weights(x).and_then(|(w, shift)| Some((w, shift, code(left(x, &w, shift)?, x.len(), ORDER))));
    let coded = match told {
        Some((w, shift, coded)) if plain.as_ref().is_none_or(|p| coded.size + 16 * ORDER as u64 + 9 + u64::from(FINE) * (ORDER as u64) < p.size) => {
            bits.put(0b0100_0000 | (ORDER as u32 - 1) << 1, 8);
            x[..ORDER].iter().for_each(|&v| bits.signed(v, 16));
            bits.put(FINE - 1, 4);
            bits.put(shift, 5);
            w.iter().for_each(|&w| bits.signed(w, FINE));
            Some(coded)
        }
        _ => {
            bits.put(0b0001_0000, 8);
            plain
        }
    };
    if let Some(coded) = coded {
        bits.put(0, 2);
        bits.put(coded.parts.len().ilog2(), 4);
        for (k, part) in coded.parts {
            bits.put(k, 4);
            for v in part {
                bits.unary(v >> k);
                bits.put(v, k);
            }
        }
    }
    bits.whole();
    let sum = check(&bits.out, 0x8005, 16);
    bits.put(sum, 16);
    out.append(&mut bits.out);
}

/// A whole FLAC file. The rate is in Hz, 65535 at most.
pub fn encode(audio: &[i16], rate: u32) -> Vec<u8> {
    let mut head = Bits::default();
    head.out.extend(b"fLaC");
    head.put(0x80, 8); // what the stream is: the only block, and the last
    head.put(34, 24);
    head.put(BLOCK as u32, 16);
    head.put(BLOCK as u32, 16);
    head.put(0, 24); // the sizes of the frames, not told
    head.put(0, 24);
    head.put(rate, 20);
    head.put(0, 3);
    head.put(15, 5);
    head.put((audio.len() as u64 >> 32) as u32, 4);
    head.put(audio.len() as u32, 32);
    let mut out = head.out;
    out.extend([0; 16]); // nor is the MD5 of it all: each frame has its own check
    for (no, piece) in audio.chunks(BLOCK).enumerate() {
        let piece: Vec<i32> = piece.iter().map(|&v| i32::from(v)).collect();
        block(&mut out, &piece, rate, no as u32);
    }
    out
}
