//! The network that decodes a card: a small U-Net with one block of attention,
//! or a Conformer laid over the picture.
//!
//! It goes by the sound: how strong 24 tones were at every dot (hear.rs). Two
//! small layers, the same for red, green and blue, turn those into planes that
//! stand beside the picture as cleaned and as received and how far each dot can
//! be trusted. The body works on all that at half the size, for the picture at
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
    /// The U-Net's, from the outside in; or the Conformer's outer and inner
    /// width, its blocks, and the heads of its attention.
    pub widths: [usize; 4],
    conformer: bool,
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

/// Rows of `c` numbers times a matrix that makes `to` of them.
fn times(rows: &[f32], m: &[f32], c: usize, to: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows.len() / c * to];
    for (row, out) in rows.chunks_exact(c).zip(out.chunks_exact_mut(to)) {
        for (&r, line) in row.iter().zip(m.chunks_exact(to)) {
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

/// How far the filters of the Conformer reach along a row, and down a column.
pub const REACH: [usize; 2] = [7, 3];
/// Its attention tells places by turning them: the first pair of numbers by one
/// radian a place, the slowest by almost this many times less.
pub const TURN: f32 = 100.0;

/// Every place on its own, as rows of planes: each new plane is a sum of the old ones.
fn sums(x: &[f32], w: &[f32], bias: &[f32]) -> Vec<f32> {
    let mut out = times(x, w, w.len() / bias.len(), bias.len());
    out.chunks_exact_mut(bias.len()).for_each(|row| row.iter_mut().zip(bias).for_each(|(v, b)| *v += b));
    out
}
/// Brings every place to a mean of nought and a spread of one, and from there to what was learned.
fn even(x: &[f32], more: &[f32], mean: &[f32]) -> Vec<f32> {
    let (d, mut out) = (mean.len(), x.to_vec());
    for row in out.chunks_exact_mut(d) {
        let middle = row.iter().sum::<f32>() / d as f32;
        row.iter_mut().for_each(|v| *v -= middle);
        let spread = (dot(row, row) / d as f32 + 1e-5).sqrt();
        row.iter_mut().zip(more).zip(mean).for_each(|((v, more), mean)| *v = *v / spread * (more + 1.0) + mean);
    }
    out
}
/// Adds so much of `y` to `x`.
fn put(x: &mut [f32], y: &[f32], much: f32) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += much * y);
}
fn gate(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
fn silu(mut x: Vec<f32>) -> Vec<f32> {
    x.iter_mut().for_each(|v| *v *= gate(*v));
    x
}
/// Columns become rows.
fn across(x: &[f32], h: usize, w: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for i in 0..w {
        for y in 0..h {
            out.extend_from_slice(&x[(y * w + i) * d..][..d]);
        }
    }
    out
}

/// Within lines of `long` places every place looks at every other. Each place
/// asks (q), is asked for (k) and tells (v), one after the other in `asked`.
fn seen(asked: &[f32], long: usize, d: usize, heads: usize) -> Vec<f32> {
    let (part, half) = (d / heads, d / heads / 2);
    let turns: Vec<(f32, f32)> = (0..long * half).map(|i| ((i / half) as f32 * TURN.powf(-((i % half) as f32) / half as f32)).sin_cos()).collect();
    let mut out = vec![0f32; asked.len() / 3];
    let (mut q, mut k, mut weights) = (vec![0f32; long * part], vec![0f32; long * part], vec![0f32; long]);
    for (line, out) in asked.chunks_exact(3 * d * long).zip(out.chunks_exact_mut(d * long)) {
        for head in 0..heads {
            for (into, first) in [(&mut q, 0), (&mut k, d)] {
                for place in 0..long {
                    let from = &line[place * 3 * d + first + head * part..][..part];
                    for (i, (s, c)) in turns[place * half..][..half].iter().enumerate() {
                        into[place * part + i] = from[i] * c - from[half + i] * s;
                        into[place * part + half + i] = from[i] * s + from[half + i] * c;
                    }
                }
            }
            let soft = 1.0 / (part as f32).sqrt();
            for place in 0..long {
                let q = &q[place * part..][..part];
                weights.iter_mut().zip(k.chunks_exact(part)).for_each(|(g, k)| *g = soft * dot(q, k));
                let most = weights.iter().fold(f32::MIN, |a, &b| a.max(b));
                weights.iter_mut().for_each(|g| *g = (*g - most).exp());
                let sum: f32 = weights.iter().sum();
                let out = &mut out[place * d + head * part..][..part];
                for (other, g) in weights.iter().enumerate() {
                    let v = &line[other * 3 * d + 2 * d + head * part..][..part];
                    out.iter_mut().zip(v).for_each(|(o, v)| *o += g / sum * v);
                }
            }
        }
    }
    out
}

/// A filter for each plane along lines of `long` places, with noughts beyond their ends.
fn filter(x: &[f32], long: usize, d: usize, w: &[f32]) -> Vec<f32> {
    let n = w.len() / d;
    // By place first, so that all planes can be done together.
    let w: Vec<f32> = (0..n * d).map(|i| w[i % d * n + i / d]).collect();
    let mut out = vec![0f32; x.len()];
    for (line, out) in x.chunks_exact(d * long).zip(out.chunks_exact_mut(d * long)) {
        for (place, out) in out.chunks_exact_mut(d).enumerate() {
            for (k, w) in w.chunks_exact(d).enumerate() {
                let Some(from) = (place + k).checked_sub(n / 2).filter(|&from| from < long) else { continue };
                out.iter_mut().zip(&line[from * d..][..d]).zip(w).for_each(|((o, x), w)| *o += x * w);
            }
        }
    }
    out
}

impl Mender {
    /// From its file: a line of JSON, then 16-bit floats.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let end = bytes.iter().position(|&b| b == b'\n')?;
        let head = std::str::from_utf8(&bytes[..end]).ok()?;
        let version = *list(head, "postcard_net")?.first()? as u8;
        let ears = match version {
            1 => None,
            2 | 3 => Some((list(head, "ears")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?, *list(head, "fine")?.first()? as usize)),
            _ => return None,
        };
        let widths: [usize; 4] = list(head, "widths")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?;
        let mut rest = bytes[end + 1..].chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
        let sizes: Vec<usize> = list(head, "sizes")?.iter().map(|&n| n as usize).collect();
        let layers: Vec<Vec<f32>> = sizes.iter().map(|&n| rest.by_ref().take(n).collect()).collect();
        let whole = layers.iter().zip(&sizes).all(|(l, &n)| l.len() == n) && layers.len() == match version { 1 => 52, 2 => 64, _ => 30 + 35 * widths[2] };
        whole.then_some(Self { widths, conformer: version == 3, ears, sharp: *list(head, "sharp")?.first()? as f32, layers })
    }

    fn look(&self, x: &Maps, m: [&[f32]; 4]) -> Maps {
        let (n, c) = (x.h * x.w, x.c);
        let rows: Vec<f32> = (0..n).flat_map(|t| (0..c).map(move |i| x.v[i * n + t])).collect();
        let (q, k, v) = (unit(times(&rows, m[0], c, c), c), unit(times(&rows, m[1], c, c), c), times(&rows, m[2], c, c));
        let mut seen = vec![0f32; n * c];
        for (q, out) in q.chunks_exact(c).zip(seen.chunks_exact_mut(c)) {
            let weights: Vec<f32> = k.chunks_exact(c).map(|k| (self.sharp * dot(q, k)).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for (g, v) in weights.iter().zip(v.chunks_exact(c)) {
                out.iter_mut().zip(v).for_each(|(o, v)| *o += g / sum * v);
            }
        }
        let said = times(&seen, m[3], c, c);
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
        let y = if self.conformer { self.think_in_lines(&fold(&x), &mut next) } else { self.think(&fold(&x), &mut next) };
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

    /// The Conformer, but for the last layer: its blocks work at half the size again.
    fn think_in_lines<'a>(&self, x: &Maps, next: &mut impl FnMut() -> &'a [f32]) -> Maps {
        let [a, d, blocks, heads] = self.widths;
        macro_rules! conv { ($x:expr, $to:expr, $step:expr) => {{ let (w, bias) = (next(), next()); conv($x, $to, $step, w, bias) }}; }
        macro_rules! block { ($x:expr) => {{ let x = $x; let y = conv!(&relu(copy(&x)), x.c, 1); add(conv!(&relu(y), x.c, 1), &x) }}; }
        macro_rules! sums { ($x:expr) => {{ let x = $x; let (w, bias) = (next(), next()); sums(x, w, bias) }}; }
        macro_rules! even { ($x:expr) => {{ let x = $x; let (more, mean) = (next(), next()); even(x, more, mean) }}; }
        macro_rules! think { ($x:expr) => {{ let y = silu(sums!(&even!($x))); sums!(&y) }}; }
        let x0 = block!(conv!(x, a, 1));
        let small = conv!(&relu(copy(&x0)), d, 2);
        let (h, w, n) = (small.h, small.w, small.h * small.w);
        let mut x: Vec<f32> = (0..n * d).map(|i| small.v[i % d * n + i / d]).collect();
        for _ in 0..blocks {
            let y = think!(&x);
            put(&mut x, &y, 0.5);
            let asked = sums!(&even!(&x));
            put(&mut x, &sums!(&seen(&asked, w, d, heads)), 1.0);
            let asked = sums!(&even!(&x));
            put(&mut x, &sums!(&across(&seen(&across(&asked, h, w, 3 * d), h, d, heads), w, h, d)), 1.0);
            let y = sums!(&even!(&x));
            let y: Vec<f32> = y.chunks_exact(2 * d).flat_map(|y| (0..d).map(|i| y[i] * gate(y[d + i]))).collect();
            let y = filter(&y, w, d, next());
            let mut y = across(&filter(&across(&y, h, w, d), h, d, next()), w, h, d);
            let bias = next();
            y.chunks_exact_mut(d).for_each(|row| row.iter_mut().zip(bias).for_each(|(v, b)| *v += b));
            let y = silu(even!(&y));
            put(&mut x, &sums!(&y), 1.0);
            let y = think!(&x);
            put(&mut x, &y, 0.5);
        }
        let x = even!(&x);
        let x = Maps { c: d, h, w, v: (0..n * d).map(|i| x[i % n * d + i / n]).collect() };
        relu(block!(add(conv!(&larger(&x), a, 1), &x0)))
    }
}
