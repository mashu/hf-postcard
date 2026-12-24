//! The network that mends a card: a small U-Net with one block of attention.
//! The trainer (crates/train) has the same network in Burn; a test there holds
//! the two together.

use crate::baseband::dot;

/// Planes one after the other.
struct Maps {
    c: usize,
    h: usize,
    w: usize,
    v: Vec<f32>,
}

pub struct Mender {
    pub widths: [usize; 4],
    sharp: f32,
    layers: Vec<Vec<f32>>,
}

fn whole(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (power, rest) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    sign * if power == 0 { rest * 2f32.powi(-24) } else { (1024.0 + rest) * 2f32.powi(power - 25) }
}

/// The list of numbers under a name in the file's one line of JSON.
fn list(head: &str, name: &str) -> Option<Vec<f64>> {
    let rest = &head[head.find(&format!("\"{name}\":"))? + name.len() + 3..];
    let rest = rest.trim_start();
    let inside = match rest.strip_prefix('[') {
        Some(rest) => &rest[..rest.find(']')?],
        None => &rest[..rest.find([',', '}'])?],
    };
    inside.split(',').map(|n| n.trim().parse().ok()).collect()
}

fn relu(mut x: Maps) -> Maps {
    x.v.iter_mut().for_each(|v| *v = v.max(0.0));
    x
}
fn copy(x: &Maps) -> Maps {
    Maps { c: x.c, h: x.h, w: x.w, v: x.v.clone() }
}
fn add(mut x: Maps, y: &Maps) -> Maps {
    x.v.iter_mut().zip(&y.v).for_each(|(a, b)| *a += b);
    x
}
/// Twice as wide and high, each dot four times.
fn larger(x: &Maps) -> Maps {
    let mut v = Vec::with_capacity(4 * x.v.len());
    for plane in x.v.chunks_exact(x.h * x.w) {
        for row in plane.chunks_exact(x.w) {
            for _ in 0..2 {
                v.extend(row.iter().flat_map(|&d| [d, d]));
            }
        }
    }
    Maps { c: x.c, h: 2 * x.h, w: 2 * x.w, v }
}

/// A 3 by 3 convolution with noughts about the edge.
fn conv(x: &Maps, to: usize, step: usize, w: &[f32], bias: &[f32]) -> Maps {
    let (wide, high) = (x.w + 2, x.h + 2);
    let mut edged = vec![0f32; x.c * wide * high];
    for (into, plane) in edged.chunks_exact_mut(wide * high).zip(x.v.chunks_exact(x.w * x.h)) {
        for (y, row) in plane.chunks_exact(x.w).enumerate() {
            into[(y + 1) * wide + 1..][..x.w].copy_from_slice(row);
        }
    }
    let (h, width) = (x.h / step, x.w / step);
    let mut v = vec![0f32; to * h * width];
    for (o, out) in v.chunks_exact_mut(h * width).enumerate() {
        out.fill(bias[o]);
        for (i, plane) in edged.chunks_exact(wide * high).enumerate() {
            let k: &[f32] = &w[(o * x.c + i) * 9..][..9];
            for (y, out) in out.chunks_exact_mut(width).enumerate() {
                let row = |r: usize| &plane[(y * step + r) * wide..][..wide];
                let rows = [row(0), row(1), row(2)];
                if step == 1 {
                    // Rows of equal length, which the compiler does four dots at a time.
                    let n = out.len();
                    for (r, row) in rows.iter().enumerate() {
                        let (a, b, c) = (&row[..n], &row[1..=n], &row[2..n + 2]);
                        let (k0, k1, k2) = (k[3 * r], k[3 * r + 1], k[3 * r + 2]);
                        for i in 0..n {
                            out[i] += k0 * a[i] + k1 * b[i] + k2 * c[i];
                        }
                    }
                } else {
                    for (i, out) in out.iter_mut().enumerate() {
                        let at = i * step;
                        *out += (0..3).map(|r| dot(&k[3 * r..3 * r + 3], &rows[r][at..at + 3])).sum::<f32>();
                    }
                }
            }
        }
    }
    Maps { c: to, h, w: width, v }
}

/// Rows times a square matrix.
fn times(rows: &[f32], m: &[f32], c: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows.len()];
    for (row, out) in rows.chunks_exact(c).zip(out.chunks_exact_mut(c)) {
        for (&r, line) in row.iter().zip(m.chunks_exact(c)) {
            out.iter_mut().zip(line).for_each(|(o, l)| *o += r * l);
        }
    }
    out
}
fn unit(mut rows: Vec<f32>, c: usize) -> Vec<f32> {
    for row in rows.chunks_exact_mut(c) {
        let length = (dot(row, row) + 1e-6).sqrt();
        row.iter_mut().for_each(|v| *v /= length);
    }
    rows
}

impl Mender {
    /// From its file: a line of JSON, then 16-bit floats.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let end = bytes.iter().position(|&b| b == b'\n')?;
        let head = std::str::from_utf8(&bytes[..end]).ok()?;
        if !head.contains("\"postcard_net\":1") {
            return None;
        }
        let widths = list(head, "widths")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?;
        let mut rest = bytes[end + 1..].chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
        let sizes: Vec<usize> = list(head, "sizes")?.iter().map(|&n| n as usize).collect();
        let layers: Vec<Vec<f32>> = sizes.iter().map(|&n| rest.by_ref().take(n).collect()).collect();
        let whole = layers.iter().zip(&sizes).all(|(l, &n)| l.len() == n) && layers.len() == 52;
        whole.then_some(Self { widths, sharp: *list(head, "sharp")?.first()? as f32, layers })
    }

    fn look(&self, x: &Maps, m: [&[f32]; 4]) -> Maps {
        let (n, c) = (x.h * x.w, x.c);
        let rows: Vec<f32> = (0..n).flat_map(|t| (0..c).map(move |i| x.v[i * n + t])).collect();
        let (q, k, v) = (unit(times(&rows, m[0], c), c), unit(times(&rows, m[1], c), c), times(&rows, m[2], c));
        let mut seen = vec![0f32; n * c];
        for (q, out) in q.chunks_exact(c).zip(seen.chunks_exact_mut(c)) {
            let weights: Vec<f32> = k.chunks_exact(c).map(|k| (self.sharp * dot(q, k)).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for (g, v) in weights.iter().zip(v.chunks_exact(c)) {
                out.iter_mut().zip(v).for_each(|(o, v)| *o += g / sum * v);
            }
        }
        let said = times(&seen, m[3], c);
        let mut out = copy(x);
        for t in 0..n {
            for i in 0..c {
                out.v[i * n + t] += said[t * c + i];
            }
        }
        out
    }

    /// The card mended. `cleaned` and `received` are RGBA, `trust` a byte a dot
    /// for red, green and blue. Edges are repeated up to a multiple of 16.
    pub fn mend(&self, cleaned: &[u8], received: &[u8], trust: &[Vec<u8>; 3], w: usize, h: usize) -> Vec<u8> {
        let (hw, hh) = (w.next_multiple_of(16) / 2, h.next_multiple_of(16) / 2);
        let mut x = Maps { c: 36, h: hh, w: hw, v: vec![0.0; 36 * hh * hw] };
        for y in 0..2 * hh {
            for i in 0..2 * hw {
                let s = y.min(h - 1) * w + i.min(w - 1);
                let (at, part) = ((y / 2) * hw + i / 2, 2 * (y % 2) + i % 2);
                for c in 0..3 {
                    for (p, v) in [cleaned[4 * s + c], received[4 * s + c], trust[c][s]].into_iter().enumerate() {
                        x.v[(4 * (3 * p + c) + part) * hh * hw + at] = f32::from(v) / 127.5 - 1.0;
                    }
                }
            }
        }
        let mut layers = self.layers.iter().map(Vec::as_slice);
        let mut next = || layers.next().unwrap_or(&[]);
        let [a, b, c, d] = self.widths;
        macro_rules! conv { ($x:expr, $to:expr, $step:expr) => {{ let (w, bias) = (next(), next()); conv($x, $to, $step, w, bias) }}; }
        macro_rules! block { ($x:expr) => {{ let x = $x; let y = conv!(&relu(copy(&x)), x.c, 1); add(conv!(&relu(y), x.c, 1), &x) }}; }
        let x0 = block!(conv!(&x, a, 1));
        let x1 = block!(conv!(&relu(copy(&x0)), b, 2));
        let x2 = block!(conv!(&relu(copy(&x1)), c, 2));
        let x3 = block!(conv!(&relu(copy(&x2)), d, 2));
        let look = [next(), next(), next(), next()];
        let x3 = block!(self.look(&x3, look));
        let y2 = block!(add(conv!(&larger(&relu(x3)), c, 1), &x2));
        let y1 = block!(add(conv!(&larger(&relu(y2)), b, 1), &x1));
        let y0 = block!(add(conv!(&larger(&relu(y1)), a, 1), &x0));
        let z = conv!(&relu(y0), 12, 1);
        let mut out = cleaned.to_vec();
        for y in 0..h {
            for i in 0..w {
                for c in 0..3 {
                    let add = 127.5 * z.v[(4 * c + 2 * (y % 2) + i % 2) * hh * hw + (y / 2) * hw + i / 2];
                    let dot = &mut out[4 * (y * w + i) + c];
                    *dot = (f32::from(*dot) + add).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }
}
