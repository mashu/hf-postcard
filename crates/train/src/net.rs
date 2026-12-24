//! The network: a small U-Net with one block of attention at its narrowest.
//!
//! It is given the card as cleaned, as received, and how far each dot can be
//! trusted, and says what to add to the cleaned card. At the start it adds
//! nothing, so that it can only learn to improve on what is there. Postcard
//! runs it in plain JavaScript (`mend` in engine.js): what is changed here
//! must be changed there.

use burn::module::{Module, Param};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Distribution, Tensor, TensorData};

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

/// A 3 by 3 convolution.
#[derive(Module, Debug)]
pub struct Conv {
    w: Param<Tensor<4>>,
    b: Param<Tensor<1>>,
    stride: usize,
}

impl Conv {
    fn new(from: usize, to: usize, stride: usize, gain: f64, weights: &mut Weights, device: &Device) -> Self {
        let std = gain * (2.0 / (9 * from) as f64).sqrt();
        Self { w: weights.take([to, from, 3, 3], std, device), b: weights.take([to], 0.0, device), stride }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let options = ConvOptions::new([self.stride; 2], [1, 1], [1, 1], 1);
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

#[derive(Module, Debug)]
pub struct Net {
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
}

impl Net {
    pub fn new(widths: [usize; 4], mut weights: Weights, device: &Device) -> Self {
        let [a, b, c, d] = widths;
        let g = &mut weights;
        Self {
            first: Conv::new(4 * PLANES, a, 1, 1.0, g, device),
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
        }
    }

    /// `x` is `[cards, 9, height, width]`, brightness and trust about -1 to 1,
    /// the cleaned card first; height and width must divide by 16.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [n, p, h, w] = x.dims();
        let clean = x.clone().narrow(1, 0, 3);
        // Four dots become one of four times the depth, which is cheaper.
        let x = x.reshape([n, p, h / 2, 2, w / 2, 2]).permute([0, 1, 3, 5, 2, 4]).reshape([n, 4 * p, h / 2, w / 2]);
        let x0 = self.r0.forward(self.first.forward(x));
        let x1 = self.r1.forward(self.d1.forward(relu(x0.clone())));
        let x2 = self.r2.forward(self.d2.forward(relu(x1.clone())));
        let x3 = self.s3.forward(self.look.forward(self.r3.forward(self.d3.forward(relu(x2.clone())))));
        let y2 = self.s2.forward(self.u2.forward(larger(relu(x3))) + x2);
        let y1 = self.s1.forward(self.u1.forward(larger(relu(y2))) + x1);
        let y0 = self.s0.forward(self.u0.forward(larger(relu(y1))) + x0);
        let y = self.last.forward(relu(y0));
        clean + y.reshape([n, 3, 2, 2, h / 2, w / 2]).permute([0, 1, 4, 2, 5, 3]).reshape([n, 3, h, w])
    }

    /// All weights, in the order in which `new` takes them.
    pub fn weights(&self) -> Vec<Vec<f32>> {
        fn numbers<const D: usize>(t: &Param<Tensor<D>>) -> Vec<f32> {
            t.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default()
        }
        let conv = |c: &Conv, out: &mut Vec<Vec<f32>>| out.extend([numbers(&c.w), numbers(&c.b)]);
        let block = |b: &Block, out: &mut Vec<Vec<f32>>| { conv(&b.one, out); conv(&b.two, out); };
        let mut out = Vec::new();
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
        conv(&self.last, &mut out);
        out
    }
}
