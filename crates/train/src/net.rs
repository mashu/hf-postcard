//! The network that decodes: a small U-Net with one block of attention at its
//! narrowest, behind two layers that hear.
//!
//! It is given what the sound said at every dot of every colour (how strong 24
//! tones were, see hear.rs in the core) and how long a dot lasts; beside that
//! the card as cleaned, as received, and how far each dot can be trusted. The
//! U-Net sees that at half the size, which is cheap, and has the picture at
//! large in view; four layers after it work at full size, for what is fine.
//! Both say what to add to the cleaned card, at the start nothing.
//!
//! The page runs it in plain Rust (mend.rs in the core): what is changed here
//! must be changed there.

use burn::module::{Module, Param};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Distribution, Tensor, TensorData};
use postcard_core::hear::EARS;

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

/// How many planes each layer makes: more learn more, and take the page longer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Widths {
    /// The two layers that hear, dot by dot.
    pub ears: [usize; 2],
    /// The U-Net, from the outside in; the first must divide by 4.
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
pub struct Net {
    ear: Conv,
    sense: Conv,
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
    last: Conv,
    f1: Conv,
    f2: Conv,
    f3: Conv,
    f4: Conv,
}

impl Net {
    pub fn new(widths: Widths, mut weights: Weights, device: &Device) -> Self {
        let Widths { ears: [one, two], net: [a, b, c, d], fine } = widths;
        let g = &mut weights;
        Self {
            ear: Conv::sized(1, EARS + 1, one, 1, 1.0, g, device),
            sense: Conv::sized(1, one, two, 1, 1.0, g, device),
            first: Conv::new(12 * two + 4 * PLANES, a, 1, 1.0, g, device),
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
            last: Conv::new(a, 12, 1, 0.0, g, device),
            f1: Conv::new(3 * two + PLANES + a / 4, fine, 1, 1.0, g, device),
            f2: Conv::new(fine, fine, 1, 1.0, g, device),
            f3: Conv::new(fine, fine, 1, 1.0, g, device),
            f4: Conv::new(fine, 3, 1, 0.0, g, device),
        }
    }

    pub fn forward(&self, heard: Heard) -> Tensor<4> {
        let Heard { sound, pictures, dot } = heard;
        let [n, _, h, w] = pictures.dims();
        let clean = pictures.clone().narrow(1, 0, 3);
        let long = dot.log().div_scalar(std::f32::consts::LN_2).reshape([n, 1, 1, 1]).expand([n, 3, h, w]).reshape([3 * n, 1, h, w]);
        // The same two layers for every dot of every colour, and only then all together.
        let x = relu(self.sense.forward(relu(self.ear.forward(Tensor::cat(vec![sound, long], 1)))));
        let [_, c, ..] = x.dims();
        let all = Tensor::cat(vec![x.reshape([n, 3 * c, h, w]), pictures], 1);
        let x = folded(all.clone());
        let x0 = self.r0.forward(self.first.forward(x));
        let x1 = self.r1.forward(self.d1.forward(relu(x0.clone())));
        let x2 = self.r2.forward(self.d2.forward(relu(x1.clone())));
        let x3 = self.s3.forward(self.look.forward(self.r3.forward(self.d3.forward(relu(x2.clone())))));
        let y2 = self.s2.forward(self.u2.forward(larger(relu(x3))) + x2);
        let y1 = self.s1.forward(self.u1.forward(larger(relu(y2))) + x1);
        let y0 = self.s0.forward(self.u0.forward(larger(relu(y1))) + x0);
        let y = relu(y0);
        let large = unfolded(self.last.forward(y.clone()));
        let f = relu(self.f1.forward(Tensor::cat(vec![all, unfolded(y)], 1)));
        let f = relu(self.f3.forward(relu(self.f2.forward(f))));
        clean + large + self.f4.forward(f)
    }

    /// All weights, in the order in which `new` takes them.
    pub fn weights(&self) -> Vec<Vec<f32>> {
        fn numbers<const D: usize>(t: &Param<Tensor<D>>) -> Vec<f32> {
            t.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default()
        }
        let conv = |c: &Conv, out: &mut Vec<Vec<f32>>| out.extend([numbers(&c.w), numbers(&c.b)]);
        let block = |b: &Block, out: &mut Vec<Vec<f32>>| { conv(&b.one, out); conv(&b.two, out); };
        let mut out = Vec::new();
        conv(&self.ear, &mut out);
        conv(&self.sense, &mut out);
        conv(&self.first, &mut out);
        block(&self.r0, &mut out);
        conv(&self.d1, &mut out);
        block(&self.r1, &mut out);
        conv(&self.d2, &mut out);
        block(&self.r2, &mut out);
        conv(&self.d3, &mut out);
        block(&self.r3, &mut out);
        out.extend([&self.look.q, &self.look.k, &self.look.v, &self.look.o].map(numbers));
        block(&self.s3, &mut out);
        conv(&self.u2, &mut out);
        block(&self.s2, &mut out);
        conv(&self.u1, &mut out);
        block(&self.s1, &mut out);
        conv(&self.u0, &mut out);
        block(&self.s0, &mut out);
        for c in [&self.last, &self.f1, &self.f2, &self.f3, &self.f4] {
            conv(c, &mut out);
        }
        out
    }
}
