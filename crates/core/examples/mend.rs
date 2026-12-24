//! Mends the trainer's cards: `mend NET OUT CARD...` writes OUT/CARD.rgb, planes of red, green and blue.
use postcard_core::Mender;
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let net = Mender::from_bytes(&std::fs::read(&args[0]).expect("a network")).expect("a network of Postcard's");
    let n = 320 * 256;
    for path in &args[2..] {
        let card = std::fs::read(path).expect("a card");
        let rgba = |p: usize| (0..n).flat_map(|i| [card[p * n + i], card[(p + 1) * n + i], card[(p + 2) * n + i], 255]).collect::<Vec<u8>>();
        let out = net.mend(&rgba(3), &rgba(6), &[9, 10, 11].map(|p| card[p * n..(p + 1) * n].to_vec()), 320, 256);
        let planes: Vec<u8> = (0..3).flat_map(|c| out.iter().skip(c).step_by(4).copied().collect::<Vec<_>>()).collect();
        let name = std::path::Path::new(path).file_name().expect("a name").to_string_lossy().into_owned();
        std::fs::write(format!("{}/{name}.rgb", args[1]), planes).expect("written");
    }
}
