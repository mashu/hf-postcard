//! How much pictures look like photographs. Closeness in dB does not tell: the
//! mean of all pictures that the sound allows is the closest, and it is soft.
//! Fine detail alone does not tell either, for noise is that too. So it is
//! measured in two places: where the photograph is calm there should be none,
//! and where much goes on, as much as in the photograph.

use postcard_core::mend::around;

use crate::{H, W};

/// What is finer than three dots.
fn fine(plane: &[f32]) -> Vec<f32> { plane.iter().zip(around(plane, W, H, 1)).map(|(v, mean)| v - mean).collect() }

/// Sums over cards.
#[derive(Default)]
pub struct Looks {
    cards: f64,
    close: f64,
    /// What is fine in calm places, squared: in the picture, in what was sent; and how many dots.
    calm: [f64; 3],
    /// And in busy ones: in the picture, in what was sent, and the product of both.
    busy: [f64; 3],
}

impl Looks {
    /// Planes of red, green and blue, from -1 to 1.
    pub fn add(&mut self, picture: &[f32], sent: &[f32]) {
        let e = picture.iter().zip(sent).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / sent.len() as f64;
        self.close += 10.0 * (4.0 / e.max(1e-9)).log10();
        self.cards += 1.0;
        for (picture, sent) in picture.chunks_exact(W * H).zip(sent.chunks_exact(W * H)) {
            let [a, b] = [picture, sent].map(|plane| fine(&plane.iter().map(|v| v * 127.5).collect::<Vec<_>>()));
            let much = around(&b.iter().map(|v| v * v).collect::<Vec<_>>(), W, H, 4);
            for ((a, b), much) in a.iter().zip(&b).zip(much) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                if much < 1.5 * 1.5 { for (sum, v) in self.calm.iter_mut().zip([a * a, b * b, 1.0]) { *sum += v; } }
                if much > 6.0 * 6.0 { for (sum, v) in self.busy.iter_mut().zip([a * a, b * b, a * b]) { *sum += v; } }
            }
        }
    }
    /// In dB.
    pub fn close(&self) -> f64 { self.close / self.cards.max(1.0) }
    /// In calm places, in steps of brightness: in the picture, and in what was sent.
    pub fn grain(&self) -> [f64; 2] { [0, 1].map(|i| (self.calm[i] / self.calm[2].max(1.0)).sqrt()) }
    /// In busy places: how much there is, one being as much as was sent; and how much of it is what was sent.
    pub fn detail(&self) -> [f64; 2] { let [a, b, both] = self.busy.map(|v| v.max(1e-9)); [(a / b).sqrt(), both / (a * b).sqrt()] }
}

/// Of every card what was sent, decoded and enhanced, as RGBA.
pub fn tell(cards: &[Vec<Vec<u8>>]) {
    let planes = |rgba: &[u8]| (0..3).flat_map(|c| rgba.iter().skip(c).step_by(4).map(|&v| f32::from(v) / 127.5 - 1.0)).collect::<Vec<_>>();
    let mut all = [Looks::default(), Looks::default()];
    for card in cards {
        let sent = planes(&card[0]);
        for (looks, picture) in all.iter_mut().zip(&card[1..]) { looks.add(&planes(picture), &sent); }
    }
    let [a, b] = &all;
    println!("                        network  enhanced   sent");
    println!("closeness, dB          {:8.2}  {:8.2}", a.close(), b.close());
    println!("grain in calm places   {:8.2}  {:8.2}  {:5.2}  steps of brightness", a.grain()[0], b.grain()[0], a.grain()[1]);
    println!("detail in busy places  {:8.2}  {:8.2}   1.00", a.detail()[0], b.detail()[0]);
    println!("  how much of it true  {:8.2}  {:8.2}   1.00", a.detail()[1], b.detail()[1]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    /// A soft picture lacks detail, a noisy one has grain; the photograph itself neither.
    #[test]
    fn soft_and_noisy_are_told_apart() {
        let mut rng = Rng(2);
        // Calm on the left, busy on the right.
        let sent: Vec<f32> = (0..3 * W * H).map(|i| if i % W > W / 2 && (i % W / 2 + i / W / 3) % 2 == 0 { 0.5 } else { -0.3 }).collect();
        let soft: Vec<f32> = sent.chunks_exact(W * H).flat_map(|plane| around(plane, W, H, 1)).collect();
        let noisy: Vec<f32> = sent.iter().map(|v| v + 0.08 * rng.normal() as f32).collect();
        let [itself, soft, noisy] = [&sent, &soft, &noisy].map(|picture| { let mut looks = Looks::default(); looks.add(picture, &sent); (looks.grain()[0], looks.detail()) });
        assert!(itself.0 < 0.01 && itself.1.iter().all(|v| (v - 1.0).abs() < 1e-6), "{itself:?}");
        assert!(soft.0 < 0.5 && soft.1[0] < 0.7, "{soft:?}");
        assert!((noisy.0 - 0.08 * 127.5).abs() < 1.0 && noisy.1[0] > 1.0 && noisy.1[1] < 0.99, "{noisy:?}");
    }
}
