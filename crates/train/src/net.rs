//! The network that decodes: two layers that hear, a body that has the picture
//! at large in view, and four layers for what is fine.
//!
//! It is given what the sound said at every dot of every colour (how strong 24
//! tones were, see hear.rs in the core) and how long a dot lasts; beside that
//! the card as cleaned, as received, and how far each dot can be trusted. The
//! body sees that at half the size, which is cheap; four layers after it work at
//! full size. Both say what to add to the cleaned card, at the start nothing.
//!
//! There are two bodies to choose from: a small U-Net with one block of
//! attention at its narrowest, and a Conformer as it is used for speech, laid
//! over a picture: attention along the rows and along the columns, and
//! convolutions between.
//!
//! The page runs it in plain Rust (mend.rs in the core): what is changed here
//! must be changed there.

use burn::module::{Module, Param};
use burn::tensor::activation::{relu, sigmoid, silu, softmax};
use burn::tensor::module::{avg_pool2d, conv2d};
use burn::tensor::ops::{AvgPoolOptions, ConvOptions};
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use postcard_core::hear::EARS;
use postcard_core::mend::{FINE, LEFT, LOUD, REACH, TURN};

/// The card as cleaned, as received, and the trust, in three colours.
pub const PLANES: usize = 9;

/// Weights on their way in or out, in the order the layers are made in.
pub enum Weights {
    /// Fresh ones, at random.
    Fresh,
    /// From a file, the next first.
    Kept(std::vec::IntoIter<Vec<f32>>),
}

impl Weights {
    fn take<const D: usize>(&mut self, shape: [usize; D], std: f64, device: &Device) -> Param<Tensor<D>> {
        let tensor = match self {
            Self::Fresh if std > 0.0 => Tensor::random(shape, Distribution::Normal(0.0, std), device),
            Self::Fresh => Tensor::zeros(shape, device),
            Self::Kept(rest) => Tensor::from_data(TensorData::new(rest.next().unwrap_or_default(), shape), device),
        };
        Param::from_tensor(tensor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind { UNet, Conformer }

fn numbers<const D: usize>(t: &Param<Tensor<D>>) -> Vec<f32> {
    t.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default()
}

/// How many planes each layer makes: more learn more, and take the page longer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Widths {
    pub kind: Kind,
    /// Whether it says what to add to the card as received, or to the cleaned one. It is given both.
    pub received: bool,
    /// The two layers that hear, dot by dot.
    pub ears: [usize; 2],
    /// The U-Net, from the outside in; or the Conformer's outer and inner width,
    /// its blocks, and the heads of its attention. The first must divide by 4,
    /// the Conformer's second by twice its heads.
    pub net: [usize; 4],
    /// The layers that work at full size.
    pub fine: usize,
}

/// A 3 by 3 convolution, or one that takes every dot on its own.
#[derive(Module, Debug)]
pub struct Conv {
    w: Param<Tensor<4>>,
    b: Param<Tensor<1>>,
    size: usize,
    stride: usize,
}

impl Conv {
    fn new(from: usize, to: usize, stride: usize, gain: f64, weights: &mut Weights, device: &Device) -> Self {
        Self::sized(3, from, to, stride, gain, weights, device)
    }
    fn sized(size: usize, from: usize, to: usize, stride: usize, gain: f64, weights: &mut Weights, device: &Device) -> Self {
        let std = gain * (2.0 / (size * size * from) as f64).sqrt();
        Self { w: weights.take([to, from, size, size], std, device), b: weights.take([to], 0.0, device), size, stride }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let options = ConvOptions::new([self.stride; 2], [self.size / 2; 2], [1, 1], 1);
        conv2d(x, self.w.val(), Some(self.b.val()), options)
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { out.extend([numbers(&self.w), numbers(&self.b)]); }
}

/// Two convolutions beside a way past them.
#[derive(Module, Debug)]
pub struct Block {
    one: Conv,
    two: Conv,
}

impl Block {
    fn new(width: usize, weights: &mut Weights, device: &Device) -> Self {
        Self { one: Conv::new(width, width, 1, 1.0, weights, device), two: Conv::new(width, width, 1, 0.1, weights, device) }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        x.clone() + self.two.forward(relu(self.one.forward(relu(x))))
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { self.one.weights(out); self.two.weights(out); }
}

/// Every place looks at every other: what the sky is like where it was heard
/// well helps where it was not.
#[derive(Module, Debug)]
pub struct Look {
    q: Param<Tensor<2>>,
    k: Param<Tensor<2>>,
    v: Param<Tensor<2>>,
    o: Param<Tensor<2>>,
}

/// How sharply attention picks: queries and keys have length one.
pub const SHARP: f32 = 12.0;

impl Look {
    fn new(width: usize, weights: &mut Weights, device: &Device) -> Self {
        let std = (1.0 / width as f64).sqrt();
        let mut take = |std| weights.take([width, width], std, device);
        Self { q: take(std), k: take(std), v: take(std), o: take(0.1 * std) }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        let rows = x.clone().reshape([n, c, h * w]).swap_dims(1, 2);
        let by = |m: &Param<Tensor<2>>| rows.clone().matmul(m.val().unsqueeze::<3>());
        let unit = |t: Tensor<3>| {
            let length = (t.clone().powi_scalar(2).sum_dim(2) + 1e-6).sqrt();
            t / length
        };
        let seen = softmax(unit(by(&self.q)).matmul(unit(by(&self.k)).swap_dims(1, 2)) * SHARP, 2);
        let said = seen.matmul(by(&self.v)).matmul(self.o.val().unsqueeze::<3>());
        x + said.swap_dims(1, 2).reshape([n, c, h, w])
    }
}

/// Twice as wide and high, each dot four times.
fn larger(x: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    x.reshape([n, c, h, 1, w, 1]).expand([n, c, h, 2, w, 2]).reshape([n, c, 2 * h, 2 * w])
}

/// Four dots become one of four times the depth, which is cheaper to work on; and back.
fn folded(x: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    x.reshape([n, c, h / 2, 2, w / 2, 2]).permute([0, 1, 3, 5, 2, 4]).reshape([n, 4 * c, h / 2, w / 2])
}
fn unfolded(x: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    x.reshape([n, c / 4, 2, 2, h, w]).permute([0, 1, 4, 2, 5, 3]).reshape([n, c / 4, 2 * h, 2 * w])
}

/// The mean of each dot and those next to it.
fn soft(x: Tensor<4>) -> Tensor<4> {
    avg_pool2d(x, AvgPoolOptions { stride: [1, 1], padding: [(1, 1); 2], count_include_pad: false, ..AvgPoolOptions::new([3, 3]) })
}

/// Cards, or pieces of them, `height` by `width`: both must divide by 16.
#[derive(Clone)]
pub struct Heard {
    /// `[3 * cards, EARS, height, width]`: red, green and blue one after the other.
    pub sound: Tensor<4>,
    /// `[cards, 9, height, width]`, from -1 to 1, the cleaned card first.
    pub pictures: Tensor<4>,
    /// `[cards]`, in milliseconds.
    pub dot: Tensor<1>,
}

#[derive(Module, Debug)]
pub struct UNet {
    first: Conv,
    r0: Block,
    d1: Conv,
    r1: Block,
    d2: Conv,
    r2: Block,
    d3: Conv,
    r3: Block,
    look: Look,
    s3: Block,
    u2: Conv,
    s2: Block,
    u1: Conv,
    s1: Block,
    u0: Conv,
    s0: Block,
}

impl UNet {
    fn new(from: usize, [a, b, c, d]: [usize; 4], g: &mut Weights, device: &Device) -> Self {
        Self {
            first: Conv::new(from, a, 1, 1.0, g, device),
            r0: Block::new(a, g, device),
            d1: Conv::new(a, b, 2, 1.0, g, device),
            r1: Block::new(b, g, device),
            d2: Conv::new(b, c, 2, 1.0, g, device),
            r2: Block::new(c, g, device),
            d3: Conv::new(c, d, 2, 1.0, g, device),
            r3: Block::new(d, g, device),
            look: Look::new(d, g, device),
            s3: Block::new(d, g, device),
            u2: Conv::new(d, c, 1, 1.0, g, device),
            s2: Block::new(c, g, device),
            u1: Conv::new(c, b, 1, 1.0, g, device),
            s1: Block::new(b, g, device),
            u0: Conv::new(b, a, 1, 1.0, g, device),
            s0: Block::new(a, g, device),
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x0 = self.r0.forward(self.first.forward(x));
        let x1 = self.r1.forward(self.d1.forward(relu(x0.clone())));
        let x2 = self.r2.forward(self.d2.forward(relu(x1.clone())));
        let x3 = self.s3.forward(self.look.forward(self.r3.forward(self.d3.forward(relu(x2.clone())))));
        let y2 = self.s2.forward(self.u2.forward(larger(relu(x3))) + x2);
        let y1 = self.s1.forward(self.u1.forward(larger(relu(y2))) + x1);
        relu(self.s0.forward(self.u0.forward(larger(relu(y1))) + x0))
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) {
        self.first.weights(out);
        self.r0.weights(out);
        self.d1.weights(out);
        self.r1.weights(out);
        self.d2.weights(out);
        self.r2.weights(out);
        self.d3.weights(out);
        self.r3.weights(out);
        out.extend([&self.look.q, &self.look.k, &self.look.v, &self.look.o].map(numbers));
        self.s3.weights(out);
        self.u2.weights(out);
        self.s2.weights(out);
        self.u1.weights(out);
        self.s1.weights(out);
        self.u0.weights(out);
        self.s0.weights(out);
    }
}

/// Every place on its own, `[cards, places, planes]`: each new plane is a sum of the old ones.
#[derive(Module, Debug)]
pub struct Mix {
    w: Param<Tensor<2>>,
    b: Param<Tensor<1>>,
}
impl Mix {
    fn new(from: usize, to: usize, g: &mut Weights, device: &Device) -> Self {
        Self { w: g.take([from, to], (1.0 / (3 * from) as f64).sqrt(), device), b: g.take([to], 0.0, device) }
    }
    fn forward(&self, x: Tensor<3>) -> Tensor<3> { x.matmul(self.w.val().unsqueeze::<3>()) + self.b.val().unsqueeze::<3>() }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { out.extend([numbers(&self.w), numbers(&self.b)]); }
}

/// Brings the planes of every place to a mean of nought and a spread of one, and from there to what it has learned.
#[derive(Module, Debug)]
pub struct Even {
    /// How much more than one.
    spread: Param<Tensor<1>>,
    mean: Param<Tensor<1>>,
}
impl Even {
    fn new(width: usize, g: &mut Weights, device: &Device) -> Self { Self { spread: g.take([width], 0.0, device), mean: g.take([width], 0.0, device) } }
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = x.clone() - x.mean_dim(2);
        let spread = (x.clone().powi_scalar(2).mean_dim(2) + 1e-5).sqrt();
        x / spread * (self.spread.val().unsqueeze::<3>() + 1.0) + self.mean.val().unsqueeze::<3>()
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { out.extend([numbers(&self.spread), numbers(&self.mean)]); }
}

/// Every place thinks for itself.
#[derive(Module, Debug)]
pub struct Think {
    even: Even,
    wide: Mix,
    back: Mix,
}
impl Think {
    fn new(d: usize, g: &mut Weights, device: &Device) -> Self { Self { even: Even::new(d, g, device), wide: Mix::new(d, 2 * d, g, device), back: Mix::new(2 * d, d, g, device) } }
    fn forward(&self, x: Tensor<3>) -> Tensor<3> { self.back.forward(silu(self.wide.forward(self.even.forward(x)))) }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { self.even.weights(out); self.wide.weights(out); self.back.weights(out); }
}

/// What a line of places needs: the turns by which attention tells where they
/// are, and which weight of a filter joins each two of them.
struct Line {
    cos: Tensor<4>,
    sin: Tensor<4>,
    joins: Tensor<1, Int>,
}
impl Line {
    fn new(long: usize, part: usize, reach: usize, device: &Device) -> Self {
        let half = part / 2;
        let turns: Vec<f32> = (0..long * half).map(|i| (i / half) as f32 * TURN.powf(-((i % half) as f32) / half as f32)).collect();
        let make = |f: fn(f32) -> f32| Tensor::from_data(TensorData::new(turns.iter().map(|&t| f(t)).collect::<Vec<f32>>(), [1, 1, long, half]), device);
        // From place i to place o; the last weight, one too many, is nought.
        let joins: Vec<i32> = (0..long * long).map(|at| { let k = (at / long + reach) as i32 - (at % long) as i32; if (0..=2 * reach as i32).contains(&k) { k } else { 2 * reach as i32 + 1 } }).collect();
        Self { cos: make(f32::cos), sin: make(f32::sin), joins: Tensor::from_data(TensorData::new(joins, [long * long]), device) }
    }
    /// Turns what belongs to a place by where it is: how well two match then depends on how far apart they are.
    fn turn(&self, x: Tensor<4>) -> Tensor<4> {
        let half = x.dims()[3] / 2;
        let (a, b) = (x.clone().narrow(3, 0, half), x.narrow(3, half, half));
        Tensor::cat(vec![a.clone() * self.cos.clone() - b.clone() * self.sin.clone(), a * self.sin.clone() + b * self.cos.clone()], 3)
    }
    /// A filter for each plane, `[planes, 2 * reach + 1]`, along lines of `[planes, lines, places]`.
    /// As a product of matrices: gradients of a convolution in groups are made
    /// group by group, which takes a graphics card very long.
    fn filter(&self, x: Tensor<3>, w: Tensor<2>) -> Tensor<3> {
        let ([d, _, long], device) = (x.dims(), x.device());
        let w = Tensor::cat(vec![w, Tensor::zeros([d, 1], &device)], 1);
        x.matmul(w.select(1, self.joins.clone()).reshape([d, long, long]))
    }
}

/// Every place looks at every other in its row, or in its column.
#[derive(Module, Debug)]
pub struct Along {
    even: Even,
    ask: Mix,
    tell: Mix,
    heads: usize,
    down: bool,
}
impl Along {
    fn new(d: usize, heads: usize, down: bool, g: &mut Weights, device: &Device) -> Self {
        Self { even: Even::new(d, g, device), ask: Mix::new(d, 3 * d, g, device), tell: Mix::new(d, d, g, device), heads, down }
    }
    fn forward(&self, x: Tensor<3>, h: usize, w: usize, line: &Line) -> Tensor<3> {
        let ([n, _, d], heads) = (x.dims(), self.heads);
        let (lines, long, part) = if self.down { (w, h, d / heads) } else { (h, w, d / heads) };
        let asked = self.ask.forward(self.even.forward(x)).reshape([n, h, w, 3 * d]);
        let asked = if self.down { asked.swap_dims(1, 2) } else { asked };
        let one = |i: usize| asked.clone().narrow(3, i * d, d).reshape([n * lines, long, heads, part]).swap_dims(1, 2);
        let (q, k, v) = (line.turn(one(0)), line.turn(one(1)), one(2));
        let seen = softmax(q.matmul(k.swap_dims(2, 3)) / (part as f32).sqrt(), 3).matmul(v);
        let seen = seen.swap_dims(1, 2).reshape([n, lines, long, d]);
        let seen = if self.down { seen.swap_dims(1, 2) } else { seen };
        self.tell.forward(seen.reshape([n, h * w, d]))
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) { self.even.weights(out); self.ask.weights(out); self.tell.weights(out); }
}

/// A gate, and for each plane a filter along the rows and one down the columns.
#[derive(Module, Debug)]
pub struct Near {
    even: Even,
    gate: Mix,
    across: Param<Tensor<2>>,
    down: Param<Tensor<2>>,
    b: Param<Tensor<1>>,
    again: Even,
    back: Mix,
}
impl Near {
    fn new(d: usize, g: &mut Weights, device: &Device) -> Self {
        let filter = |g: &mut Weights, reach: usize| g.take([d, 2 * reach + 1], (1.0 / (3 * (2 * reach + 1)) as f64).sqrt(), device);
        Self {
            even: Even::new(d, g, device),
            gate: Mix::new(d, 2 * d, g, device),
            across: filter(g, REACH[0]),
            down: filter(g, REACH[1]),
            b: g.take([d], 0.0, device),
            again: Even::new(d, g, device),
            back: Mix::new(d, d, g, device),
        }
    }
    fn forward(&self, x: Tensor<3>, h: usize, w: usize, [rows, columns]: &[Line; 2]) -> Tensor<3> {
        let [n, _, d] = x.dims();
        let y = self.gate.forward(self.even.forward(x));
        let y = y.clone().narrow(2, 0, d) * sigmoid(y.narrow(2, d, d));
        let y = rows.filter(y.reshape([n, h, w, d]).permute([3, 0, 1, 2]).reshape([d, n * h, w]), self.across.val());
        let y = columns.filter(y.reshape([d, n, h, w]).swap_dims(2, 3).reshape([d, n * w, h]), self.down.val());
        let y = y.reshape([d, n, w, h]).permute([1, 3, 2, 0]).reshape([n, h * w, d]) + self.b.val().unsqueeze::<3>();
        self.back.forward(silu(self.again.forward(y)))
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) {
        self.even.weights(out);
        self.gate.weights(out);
        out.extend([numbers(&self.across), numbers(&self.down), numbers(&self.b)]);
        self.again.weights(out);
        self.back.weights(out);
    }
}

/// One block of a Conformer.
#[derive(Module, Debug)]
pub struct Round {
    before: Think,
    rows: Along,
    columns: Along,
    near: Near,
    after: Think,
}
impl Round {
    fn new(d: usize, heads: usize, g: &mut Weights, device: &Device) -> Self {
        Self {
            before: Think::new(d, g, device),
            rows: Along::new(d, heads, false, g, device),
            columns: Along::new(d, heads, true, g, device),
            near: Near::new(d, g, device),
            after: Think::new(d, g, device),
        }
    }
    fn forward(&self, x: Tensor<3>, h: usize, w: usize, lines: &[Line; 2]) -> Tensor<3> {
        let x = x.clone() + self.before.forward(x) * 0.5;
        let x = x.clone() + self.rows.forward(x, h, w, &lines[0]);
        let x = x.clone() + self.columns.forward(x, h, w, &lines[1]);
        let x = x.clone() + self.near.forward(x, h, w, lines);
        x.clone() + self.after.forward(x) * 0.5
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) {
        self.before.weights(out);
        self.rows.weights(out);
        self.columns.weights(out);
        self.near.weights(out);
        self.after.weights(out);
    }
}

/// Its blocks work at a quarter of the card's size, between layers at half of it.
#[derive(Module, Debug)]
pub struct Conformer {
    first: Conv,
    r0: Block,
    down: Conv,
    rounds: Vec<Round>,
    even: Even,
    up: Conv,
    s0: Block,
    part: usize,
}
impl Conformer {
    fn new(from: usize, [a, d, blocks, heads]: [usize; 4], g: &mut Weights, device: &Device) -> Self {
        Self {
            first: Conv::new(from, a, 1, 1.0, g, device),
            r0: Block::new(a, g, device),
            down: Conv::new(a, d, 2, 1.0, g, device),
            rounds: (0..blocks).map(|_| Round::new(d, heads, g, device)).collect(),
            even: Even::new(d, g, device),
            up: Conv::new(d, a, 1, 1.0, g, device),
            s0: Block::new(a, g, device),
            part: d / heads,
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x0 = self.r0.forward(self.first.forward(x));
        let y = self.down.forward(relu(x0.clone()));
        let ([n, d, h, w], device) = (y.dims(), y.device());
        let lines = [Line::new(w, self.part, REACH[0], &device), Line::new(h, self.part, REACH[1], &device)];
        let y = self.rounds.iter().fold(y.reshape([n, d, h * w]).swap_dims(1, 2), |y, round| round.forward(y, h, w, &lines));
        let y = self.even.forward(y).swap_dims(1, 2).reshape([n, d, h, w]);
        relu(self.s0.forward(self.up.forward(larger(y)) + x0))
    }
    fn weights(&self, out: &mut Vec<Vec<f32>>) {
        self.first.weights(out);
        self.r0.weights(out);
        self.down.weights(out);
        self.rounds.iter().for_each(|r| r.weights(out));
        self.even.weights(out);
        self.up.weights(out);
        self.s0.weights(out);
    }
}

#[derive(Module, Debug)]
pub enum Body {
    UNet(UNet),
    Conformer(Conformer),
}

#[derive(Module, Debug)]
pub struct Net {
    ear: Conv,
    sense: Conv,
    body: Body,
    last: Conv,
    f1: Conv,
    f2: Conv,
    f3: Conv,
    f4: Conv,
    /// The first plane of the picture that it adds to.
    start: usize,
}

impl Net {
    pub fn new(widths: Widths, mut weights: Weights, device: &Device) -> Self {
        let Widths { kind, received, ears: [one, two], net, fine } = widths;
        let (g, a) = (&mut weights, net[0]);
        Self {
            ear: Conv::sized(1, EARS + 1, one, 1, 1.0, g, device),
            sense: Conv::sized(1, one, two, 1, 1.0, g, device),
            body: match kind {
                Kind::UNet => Body::UNet(UNet::new(12 * two + 4 * PLANES, net, g, device)),
                Kind::Conformer => Body::Conformer(Conformer::new(12 * two + 4 * PLANES, net, g, device)),
            },
            last: Conv::new(a, 12, 1, 0.0, g, device),
            f1: Conv::new(3 * two + PLANES + a / 4, fine, 1, 1.0, g, device),
            f2: Conv::new(fine, fine, 1, 1.0, g, device),
            f3: Conv::new(fine, fine, 1, 1.0, g, device),
            f4: Conv::new(fine, 3, 1, 0.0, g, device),
            start: if received { 3 } else { 0 },
        }
    }

    pub fn forward(&self, heard: Heard) -> Tensor<4> {
        let Heard { sound, pictures, dot } = heard;
        let [n, _, h, w] = pictures.dims();
        let start = pictures.clone().narrow(1, self.start, 3);
        let long = dot.log().div_scalar(std::f32::consts::LN_2).reshape([n, 1, 1, 1]).expand([n, 3, h, w]).reshape([3 * n, 1, h, w]);
        // The same two layers for every dot of every colour, and only then all together.
        let x = relu(self.sense.forward(relu(self.ear.forward(Tensor::cat(vec![sound, long], 1)))));
        let [_, c, ..] = x.dims();
        let all = Tensor::cat(vec![x.reshape([n, 3 * c, h, w]), pictures], 1);
        let x = folded(all.clone());
        let y = match &self.body { Body::UNet(body) => body.forward(x), Body::Conformer(body) => body.forward(x) };
        let large = unfolded(self.last.forward(y.clone()));
        let f = relu(self.f1.forward(Tensor::cat(vec![all, unfolded(y)], 1)));
        let f = relu(self.f3.forward(relu(self.f2.forward(f))));
        start + large + self.f4.forward(f)
    }

    /// All weights, in the order in which `new` takes them.
    pub fn weights(&self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.ear.weights(&mut out);
        self.sense.weights(&mut out);
        match &self.body { Body::UNet(body) => body.weights(&mut out), Body::Conformer(body) => body.weights(&mut out) }
        for c in [&self.last, &self.f1, &self.f2, &self.f3, &self.f4] {
            c.weights(&mut out);
        }
        out
    }
}

/// The network of the flow, a U-Net: it is shown a picture on its way, how much
/// noise that still has, the time, and what is fine in the picture; and says
/// where each dot is to go, in units of how far off it was thought to be at
/// first. To take the noise away it need only say how much of what is fine is
/// noise, and need not bring that itself through all of its layers.
#[derive(Module, Debug)]
pub struct Flow {
    body: UNet,
    last: Conv,
}

impl Flow {
    pub fn new(widths: [usize; 4], mut weights: Weights, device: &Device) -> Self {
        Self { body: UNet::new(4 * 10, widths, &mut weights, device), last: Conv::new(widths[0], 24, 1, 0.0, &mut weights, device) }
    }
    /// `now` and how far `off` it was at first are `[cards, 3, height, width]`, `noise` is how
    /// many times that much it began with, `time` is `[cards]`, from nought to one.
    pub fn forward(&self, now: Tensor<4>, off: Tensor<4>, noise: f32, time: Tensor<1>) -> Tensor<4> {
        let [n, _, h, w] = now.dims();
        let time = time.reshape([n, 1, 1, 1]);
        let left = off.clone() * (time.clone().neg() + 1.0) * (LOUD * noise);
        let fine = ((now.clone() - soft(now.clone())) / off / (time.clone().neg() + 1.0).clamp_min(LEFT)).clamp(-FINE, FINE);
        let said = unfolded(self.last.forward(self.body.forward(folded(Tensor::cat(vec![now, left, time.expand([n, 1, h, w]), fine.clone()], 1)))));
        said.clone().narrow(1, 0, 3) - said.narrow(1, 3, 3) * fine
    }
    /// All weights, in the order in which `new` takes them.
    pub fn weights(&self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.body.weights(&mut out);
        self.last.weights(&mut out);
        out
    }
}
