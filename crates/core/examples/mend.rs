//! Decodes the trainer's cards with a network: `mend NET OUT CARD...` writes
//! OUT/CARD.rgb, planes of red, green and blue, and says how close each came to
//! what was sent, in dB: as received, as cleaned, by the network.
use postcard_core::{Evidence, Mender};
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let net = Mender::from_bytes(&std::fs::read(&args[0]).expect("a network")).expect("a network of Postcard's");
    let n = 320 * 256;
    for path in &args[2..] {
        let card = std::fs::read(path).expect("a card");
        let rgba = |p: usize| (0..n).flat_map(|i| [card[p * n + i], card[(p + 1) * n + i], card[(p + 2) * n + i], 255]).collect::<Vec<u8>>();
        let (sound, dot) = card[12 * n..].split_at(card.len() - 12 * n - 4);
        let evidence = Evidence {
            trust: [9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()),
            sound: sound.to_vec(),
            dot: f32::from_le_bytes(dot.try_into().expect("four bytes")),
        };
        let (sent, cleaned, received) = (rgba(0), rgba(3), rgba(6));
        let out = net.mend(&cleaned, &received, &evidence, 320, 256);
        let close = |a: &[u8]| {
            let e: f64 = a.iter().zip(&sent).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>() / (3 * n) as f64;
            10.0 * (65_025.0 / e.max(1e-9)).log10()
        };
        let planes: Vec<u8> = (0..3).flat_map(|c| out.iter().skip(c).step_by(4).copied().collect::<Vec<_>>()).collect();
        let name = std::path::Path::new(path).file_name().expect("a name").to_string_lossy().into_owned();
        println!("{name} {:.2} {:.2} {:.2}", close(&received), close(&cleaned), close(&out));
        std::fs::write(format!("{}/{name}.rgb", args[1]), planes).expect("written");
    }
}
