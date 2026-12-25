//! The network that decodes a card: a small U-Net with one block of attention.
//!
//! It goes by the sound: how strong 24 tones were at every dot (hear.rs). Two
//! small layers, the same for red, green and blue, turn those into planes that
//! stand beside the picture as cleaned and as received and how far each dot can
//! be trusted. The U-Net works on all that at half the size, for the picture at
//! large; four layers after it work at full size, for what is fine. Both say
//! what to add to the cleaned picture.
//!
//! The trainer (crates/train) has the same network in Burn; a test there holds
//! the two together. A network from before, which has only the pictures to go
//! by, is still understood.

use crate::baseband::dot;
use crate::hear::EARS;

/// Planes one after the other.
struct Maps {
    c: usize,
    h: usize,
    w: usize,
    v: Vec<f32>,
}

/// What the sound said, as the network takes it: tones, then brightnesses.
pub fn scaled(ear: usize, v: u8) -> f32 {
    if ear < 24 { f32::from(v) / 64.0 - 1.0 } else { f32::from(v) / 127.5 - 1.0 }
}

/// What the network goes by besides the pictures.
pub struct Evidence {
    /// How far each dot of red, green and blue can be trusted.
    pub trust: [Vec<u8>; 3],
    /// What the sound said at each dot (hear.rs).
    pub sound: Vec<u8>,
    /// How long a dot lasts, in milliseconds.
    pub dot: f32,
}

pub struct Mender {
    pub widths: [usize; 4],
    /// The widths of the two layers that hear, and of those that work at full
    /// size; none in a network from before.
    ears: Option<([usize; 2], usize)>,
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

/// Four dots become one of four times the depth, which is cheaper to work on.
fn fold(x: &Maps) -> Maps {
    let (h, w) = (x.h / 2, x.w / 2);
    let mut v = vec![0f32; x.v.len()];
    for (i, out) in v.chunks_exact_mut(h * w).enumerate() {
        let plane = &x.v[i / 4 * x.h * x.w..];
        for (at, out) in out.iter_mut().enumerate() {
            *out = plane[(2 * (at / w) + i % 4 / 2) * x.w + 2 * (at % w) + i % 2];
        }
    }
    Maps { c: 4 * x.c, h, w, v }
}
/// And back.
fn unfold(x: &Maps) -> Maps {
    let (h, w, n) = (2 * x.h, 2 * x.w, x.h * x.w);
    let v = (0..x.c / 4 * h * w).map(|i| {
        let (plane, y, i) = (i / (h * w), i / w % h, i % w);
        x.v[(4 * plane + 2 * (y % 2) + i % 2) * n + y / 2 * x.w + i / 2]
    }).collect();
    Maps { c: x.c / 4, h, w, v }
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

/// Every dot on its own: each new plane is a sum of the old ones.
fn mix(x: &Maps, to: usize, w: &[f32], bias: &[f32]) -> Maps {
    const SOME: usize = 1024; // dots at a time, which the processor keeps at hand
    let n = x.h * x.w;
    let mut v = vec![0f32; to * n];
    for from in (0..n).step_by(SOME) {
        let some = from..(from + SOME).min(n);
        for ((out, bias), w) in v.chunks_exact_mut(n).zip(bias).zip(w.chunks_exact(x.c)) {
            let out = &mut out[some.clone()];
            out.fill(*bias);
            for (plane, k) in x.v.chunks_exact(n).zip(w) {
                out.iter_mut().zip(&plane[some.clone()]).for_each(|(o, p)| *o += k * p);
            }
        }
    }
    Maps { c: to, h: x.h, w: x.w, v }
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
        let ears = match *list(head, "postcard_net")?.first()? as u8 {
            1 => None,
            2 => Some((list(head, "ears")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?, *list(head, "fine")?.first()? as usize)),
            _ => return None,
        };
        let widths = list(head, "widths")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?;
        let mut rest = bytes[end + 1..].chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
        let sizes: Vec<usize> = list(head, "sizes")?.iter().map(|&n| n as usize).collect();
        let layers: Vec<Vec<f32>> = sizes.iter().map(|&n| rest.by_ref().take(n).collect()).collect();
        let whole = layers.iter().zip(&sizes).all(|(l, &n)| l.len() == n) && layers.len() == if ears.is_some() { 64 } else { 52 };
        whole.then_some(Self { widths, ears, sharp: *list(head, "sharp")?.first()? as f32, layers })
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

    /// The card as the network makes it out. `cleaned` and `received` are RGBA.
    /// Edges are repeated up to a multiple of 16.
    pub fn mend(&self, cleaned: &[u8], received: &[u8], evidence: &Evidence, w: usize, h: usize) -> Vec<u8> {
        let (wide, high) = (w.next_multiple_of(16), h.next_multiple_of(16));
        // Where in the card each dot of a plane is.
        let from: Vec<usize> = (0..wide * high).map(|i| (i / wide).min(h - 1) * w + (i % wide).min(w - 1)).collect();
        let mut layers = self.layers.iter().map(Vec::as_slice);
        let mut next = || layers.next().unwrap_or(&[]);
        let mut x = Maps { c: 0, h: high, w: wide, v: Vec::new() };
        if let Some(([one, two], _)) = self.ears {
            let [w1, b1, w2, b2] = [next(), next(), next(), next()];
            for c in 0..3 {
                let mut told = Maps { c: EARS + 1, h: high, w: wide, v: Vec::with_capacity((EARS + 1) * from.len()) };
                for ear in 0..EARS {
                    told.v.extend(from.iter().map(|s| scaled(ear, evidence.sound[((s / w * 3 + c) * EARS + ear) * w + s % w])));
                }
                told.v.resize((EARS + 1) * from.len(), evidence.dot.log2());
                x.v.extend(relu(mix(&relu(mix(&told, one, w1, b1)), two, w2, b2)).v);
            }
            x.c += 3 * two;
        }
        let level = |v: u8| f32::from(v) / 127.5 - 1.0;
        for picture in [cleaned, received] {
            for c in 0..3 {
                x.v.extend(from.iter().map(|s| level(picture[4 * s + c])));
            }
        }
        for trust in &evidence.trust {
            x.v.extend(from.iter().map(|&s| level(trust[s])));
        }
        x.c += 9;
        let y = self.think(&fold(&x), &mut next);
        let mut more = unfold(&conv(&y, 12, 1, next(), next()));
        if let Some((_, fine)) = self.ears {
            let y = unfold(&y);
            x.c += y.c;
            x.v.extend(y.v);
            for _ in 0..3 {
                x = relu(conv(&x, fine, 1, next(), next()));
            }
            more = add(more, &conv(&x, 3, 1, next(), next()));
        }
        let mut out = cleaned.to_vec();
        for (i, dot) in out.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                let more = 127.5 * more.v[(c * high + i / w) * wide + i % w];
                dot[c] = (f32::from(dot[c]) + more).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    /// The U-Net, but for its last layer.
    fn think<'a>(&self, x: &Maps, next: &mut impl FnMut() -> &'a [f32]) -> Maps {
        let [a, b, c, d] = self.widths;
        macro_rules! conv { ($x:expr, $to:expr, $step:expr) => {{ let (w, bias) = (next(), next()); conv($x, $to, $step, w, bias) }}; }
        macro_rules! block { ($x:expr) => {{ let x = $x; let y = conv!(&relu(copy(&x)), x.c, 1); add(conv!(&relu(y), x.c, 1), &x) }}; }
        let x0 = block!(conv!(x, a, 1));
        let x1 = block!(conv!(&relu(copy(&x0)), b, 2));
        let x2 = block!(conv!(&relu(copy(&x1)), c, 2));
        let x3 = block!(conv!(&relu(copy(&x2)), d, 2));
        let look = [next(), next(), next(), next()];
        let x3 = block!(self.look(&x3, look));
        let y2 = block!(add(conv!(&larger(&relu(x3)), c, 1), &x2));
        let y1 = block!(add(conv!(&larger(&relu(y2)), b, 1), &x1));
        relu(block!(add(conv!(&larger(&relu(y1)), a, 1), &x0)))
    }
}
