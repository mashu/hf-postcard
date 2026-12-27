//! The network that decodes a card: a small U-Net with one block of attention,
//! or a Conformer laid over the picture.
//!
//! It goes by the sound: how strong 24 tones were at every dot (hear.rs). Two
//! small layers, the same for red, green and blue, turn those into planes that
//! stand beside the picture as cleaned and as received and how far each dot can
//! be trusted. The body works on all that at half the size, for the picture at
//! large; four layers after it work at full size, for what is fine. Both say
//! what to add to the cleaned picture; or, in a network trained that way, to
//! the picture as received.
//!
//! The trainer (crates/train) has the same network in Burn; a test there holds
//! the two together. A network from before, which has only the pictures to go
//! by, is still understood.
//!
//! What it makes is its best guess, and that is soft where little was heard. A
//! second network may stand behind it in the file, which takes the guess, in
//! some steps, to a picture that looks like a photograph (posterior-mean
//! rectified flow, arXiv 2410.00418). What it adds is likely, not heard: that
//! picture is one to look at, not one to read a callsign from.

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
    /// It says what to add to the picture as received, not to the cleaned one.
    received: bool,
    /// The widths of the two layers that hear, and of those that work at full
    /// size; none in a network from before.
    ears: Option<([usize; 2], usize)>,
    sharp: f32,
    layers: Vec<Vec<f32>>,
    flow: Option<Flow>,
}

/// The network that takes a mended picture to one that looks like a photograph.
struct Flow {
    widths: [usize; 4],
    sharp: f32,
    steps: usize,
    /// How far off the mended picture is, on average, by how far a dot can be
    /// trusted (16 levels) and how much goes on around it (8 for each of those).
    off: Vec<f32>,
    /// So many times that much noise the way begins with.
    noise: f32,
    layers: Vec<Vec<f32>>,
}

/// For so many levels of trust it is known how far off they are, and at each for so much that goes on.
pub const LEVELS: [usize; 2] = [16, 8];
/// Noise is this many times as large where the network is told of it.
pub const LOUD: f32 = 4.0;

/// The mean of the dots around each, so many to every side, of those that there are.
pub fn around(plane: &[f32], w: usize, h: usize, reach: usize) -> Vec<f32> {
    let ends = |at: usize, n: usize| (at.saturating_sub(reach), (at + reach + 1).min(n));
    let mut rows = Vec::with_capacity(plane.len());
    for row in plane.chunks_exact(w) {
        rows.extend((0..w).map(|x| { let (a, b) = ends(x, w); row[a..b].iter().sum::<f32>() / (b - a) as f32 }));
    }
    let mut out = vec![0f32; plane.len()];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        let (a, b) = ends(y, h);
        for row in rows[a * w..b * w].chunks_exact(w) { out.iter_mut().zip(row).for_each(|(o, r)| *o += r); }
        out.iter_mut().for_each(|o| *o /= (b - a) as f32);
    }
    out
}

/// A mended picture is off by more where less can be trusted, and by more where
/// much goes on than in a clear sky. Tells for each dot, of the planes red,
/// green and blue, which four places of that table it lies between, and what
/// share each has. The picture is from -1 to 1, the trust from 0 to 1.
pub fn places(picture: &[f32], trust: &[f32], w: usize, h: usize, mut tell: impl FnMut(usize, [(usize, f32); 4])) {
    let n = w * h;
    let mut busy = vec![0f32; n];
    for plane in picture.chunks_exact(n) {
        busy.iter_mut().zip(plane).zip(around(plane, w, h, 1)).for_each(|((busy, v), mean)| *busy += (v - mean).abs() * 127.5 / 3.0);
    }
    let [levels, much] = LEVELS;
    // From half a step of brightness up to thirteen.
    let split = |at: f32, count: usize| { let i = (at as usize).min(count - 2); (i, at - i as f32) };
    let busy: Vec<(usize, f32)> = around(&busy, w, h, 2).iter().map(|b| split((1.5 * (b / 0.5 + 1e-6).log2()).clamp(0.0, (much - 1) as f32), much)).collect();
    for (at, trust) in trust.iter().enumerate() {
        let ((i, f), (j, g)) = (split(trust.clamp(0.0, 1.0) * (levels - 1) as f32, levels), busy[at % n]);
        let place = i * much + j;
        tell(at, [(place, (1.0 - f) * (1.0 - g)), (place + 1, (1.0 - f) * g), (place + much, f * (1.0 - g)), (place + much + 1, f * g)]);
    }
}
/// How far off each dot is thought to be, by such a table.
pub fn off(table: &[f32], picture: &[f32], trust: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; trust.len()];
    places(picture, trust, w, h, |at, four| out[at] = four.iter().map(|&(place, share)| share * table[place]).sum());
    out
}
/// What is finer than three dots in a picture on its way counts as this many
/// times how far off it is thought to be, at most. If all of it were grain, it
/// would be what the picture set out with; the time that is left is at least
/// `LEFT` there.
pub const FINE: f32 = 3.0;
pub const LEFT: f32 = 0.1;
/// Noise with a spread of one, always the same: the same sound is to give the same picture.
pub fn grain(count: usize) -> Vec<f32> {
    let mut seed = 0u64;
    let mut unit = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
    };
    (0..count).map(|_| (-2.0 * (1.0 - unit()).ln()).sqrt() * (std::f32::consts::TAU * unit()).cos()).collect()
}

/// A picture on its way.
pub struct Way {
    now: Maps,
    /// How far off it was thought to be at first, planes of red, green and blue.
    off: Vec<f32>,
    step: usize,
    w: usize,
    h: usize,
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

/// The weights that a line of JSON tells the sizes of, and what comes after them.
fn layers<'a>(head: &str, bytes: &'a [u8]) -> Option<(Vec<Vec<f32>>, &'a [u8])> {
    let (mut all, mut rest) = (Vec::new(), bytes);
    for n in list(head, "sizes")? {
        let (these, after) = rest.split_at_checked(2 * n as usize)?;
        all.push(these.chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]]))).collect());
        rest = after;
    }
    Some((all, rest))
}
fn head(bytes: &[u8]) -> Option<(&str, &[u8])> {
    let end = bytes.iter().position(|&b| b == b'\n')?;
    Some((std::str::from_utf8(&bytes[..end]).ok()?, &bytes[end + 1..]))
}
fn four(head: &str) -> Option<[usize; 4]> {
    list(head, "widths")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()
}

fn level(v: u8) -> f32 {
    f32::from(v) / 127.5 - 1.0
}
/// The width and height that the networks work at, multiples of 16, and where in the card each dot of a plane is.
fn edged(w: usize, h: usize) -> (usize, usize, Vec<usize>) {
    let (wide, high) = (w.next_multiple_of(16), h.next_multiple_of(16));
    (wide, high, (0..wide * high).map(|i| (i / wide).min(h - 1) * w + (i % wide).min(w - 1)).collect())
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

/// Every place looks at every other.
fn look(x: &Maps, m: [&[f32]; 4], sharp: f32) -> Maps {
    let (n, c) = (x.h * x.w, x.c);
    let rows: Vec<f32> = (0..n).flat_map(|t| (0..c).map(move |i| x.v[i * n + t])).collect();
    let (q, k, v) = (unit(times(&rows, m[0], c, c), c), unit(times(&rows, m[1], c, c), c), times(&rows, m[2], c, c));
    let mut seen = vec![0f32; n * c];
    for (q, out) in q.chunks_exact(c).zip(seen.chunks_exact_mut(c)) {
        let weights: Vec<f32> = k.chunks_exact(c).map(|k| (sharp * dot(q, k)).exp()).collect();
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

/// The U-Net, but for its last layer.
fn think<'a>([a, b, c, d]: [usize; 4], sharp: f32, x: &Maps, next: &mut impl FnMut() -> &'a [f32]) -> Maps {
    macro_rules! conv { ($x:expr, $to:expr, $step:expr) => {{ let (w, bias) = (next(), next()); conv($x, $to, $step, w, bias) }}; }
    macro_rules! block { ($x:expr) => {{ let x = $x; let y = conv!(&relu(copy(&x)), x.c, 1); add(conv!(&relu(y), x.c, 1), &x) }}; }
    let x0 = block!(conv!(x, a, 1));
    let x1 = block!(conv!(&relu(copy(&x0)), b, 2));
    let x2 = block!(conv!(&relu(copy(&x1)), c, 2));
    let x3 = block!(conv!(&relu(copy(&x2)), d, 2));
    let x3 = look(&x3, [next(), next(), next(), next()], sharp);
    let x3 = block!(x3);
    let y2 = block!(add(conv!(&larger(&relu(x3)), c, 1), &x2));
    let y1 = block!(add(conv!(&larger(&relu(y2)), b, 1), &x1));
    relu(block!(add(conv!(&larger(&relu(y1)), a, 1), &x0)))
}

impl Mender {
    /// From its file: a line of JSON, then 16-bit floats; and once more for the flow, if it has one.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (head, rest) = head(bytes)?;
        let version = *list(head, "postcard_net")?.first()? as u8;
        let ears = match version {
            1 => None,
            2..=5 => Some((list(head, "ears")?.iter().map(|&n| n as usize).collect::<Vec<_>>().try_into().ok()?, *list(head, "fine")?.first()? as usize)),
            _ => return None,
        };
        let widths = four(head)?;
        let (layers, rest) = layers(head, rest)?;
        let conformer = version % 2 == 1 && version > 1;
        let whole = layers.len() == match version { 1 => 52, _ if conformer => 30 + 35 * widths[2], _ => 64 };
        let flow = if rest.is_empty() { None } else { Some(Flow::from_bytes(rest)?) };
        whole.then_some(Self { widths, conformer, received: version > 3, ears, sharp: *list(head, "sharp")?.first()? as f32, layers, flow })
    }

    /// The card as the network makes it out. `cleaned` and `received` are RGBA.
    /// Edges are repeated up to a multiple of 16.
    pub fn mend(&self, cleaned: &[u8], received: &[u8], evidence: &Evidence, w: usize, h: usize) -> Vec<u8> {
        let (wide, high, from) = edged(w, h);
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
        for picture in [cleaned, received] {
            for c in 0..3 {
                x.v.extend(from.iter().map(|s| level(picture[4 * s + c])));
            }
        }
        for trust in &evidence.trust {
            x.v.extend(from.iter().map(|&s| level(trust[s])));
        }
        x.c += 9;
        let y = if self.conformer { self.think_in_lines(&fold(&x), &mut next) } else { think(self.widths, self.sharp, &fold(&x), &mut next) };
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
        let mut out = if self.received { received } else { cleaned }.to_vec();
        for (i, dot) in out.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                let more = 127.5 * more.v[(c * high + i / w) * wide + i % w];
                dot[c] = (f32::from(dot[c]) + more).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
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
    /// Sets out from a mended picture, RGBA; nothing if there is no flow in the file.
    pub fn set_out(&self, mended: &[u8], trust: &[Vec<u8>; 3], w: usize, h: usize) -> Option<Way> {
        let flow = self.flow.as_ref()?;
        let (wide, high, from) = edged(w, h);
        let guess: Vec<f32> = (0..3).flat_map(|c| from.iter().map(move |s| level(mended[4 * s + c]))).collect();
        let trust: Vec<f32> = trust.iter().flat_map(|trust| from.iter().map(|&s| f32::from(trust[s]) / 255.0)).collect();
        let off = off(&flow.off, &guess, &trust, wide, high);
        let v = guess.iter().zip(&off).zip(grain(off.len())).map(|((v, off), grain)| v + flow.noise * off * grain).collect();
        Some(Way { now: Maps { c: 3, h: high, w: wide, v }, off, step: 0, w, h })
    }

    /// One step further; the picture, RGBA, once it has arrived.
    pub fn go_on(&self, way: &mut Way) -> Option<Vec<u8>> {
        let flow = self.flow.as_ref()?;
        if way.step < flow.steps {
            flow.step(&mut way.now, &way.off, way.step as f32 / flow.steps as f32);
            way.step += 1;
        }
        if way.step < flow.steps { return None; }
        let plane = way.now.h * way.now.w;
        Some((0..way.w * way.h).flat_map(|i| {
            let at = i / way.w * way.now.w + i % way.w;
            let [r, g, b] = [0, 1, 2].map(|c| ((way.now.v[c * plane + at] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
            [r, g, b, 255]
        }).collect())
    }
}

impl Flow {
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (head, rest) = head(bytes)?;
        if *list(head, "postcard_flow")?.first()? != 1.0 { return None; }
        let (layers, rest) = layers(head, rest)?;
        let one = |name: &str| Some(*list(head, name)?.first()? as f32);
        let off: Vec<f32> = list(head, "off")?.iter().map(|&n| n as f32).collect();
        (rest.is_empty() && layers.len() == 52 && off.len() == LEVELS[0] * LEVELS[1]).then_some(Self { widths: four(head)?, sharp: one("sharp")?, steps: one("steps")? as usize, off, noise: one("noise")?, layers })
    }

    /// The network says which way each dot is to go at this time, from nought to
    /// one, in units of how far off it was: so it has as much to say where a
    /// little is wrong as where a lot is. And it says how much of what is fine in
    /// the picture is grain, which is taken away.
    fn step(&self, now: &mut Maps, off: &[f32], time: f32) {
        let mut x = Maps { c: 10, h: now.h, w: now.w, v: now.v.clone() };
        x.v.extend(off.iter().map(|off| LOUD * (1.0 - time) * self.noise * off));
        x.v.resize(7 * now.h * now.w, time);
        let soft = now.v.chunks_exact(now.h * now.w).flat_map(|plane| around(plane, now.w, now.h, 1));
        let fine: Vec<f32> = now.v.iter().zip(soft).zip(off).map(|((now, soft), off)| ((now - soft) / off / (1.0 - time).max(LEFT)).clamp(-FINE, FINE)).collect();
        x.v.extend(&fine);
        let mut layers = self.layers.iter().map(Vec::as_slice);
        let mut next = || layers.next().unwrap_or(&[]);
        let y = think(self.widths, self.sharp, &fold(&x), &mut next);
        let said = unfold(&conv(&y, 24, 1, next(), next())).v;
        let (way, grain) = said.split_at(now.v.len());
        now.v.iter_mut().zip(way.iter().zip(grain).zip(&fine)).zip(off).for_each(|((v, ((way, grain), fine)), off)| *v += off * (way - grain * fine) / self.steps as f32);
    }
}
