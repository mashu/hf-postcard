//! The network's file: a line of JSON, then every weight as a 16-bit float.

use std::fs;
use std::path::Path;

use postcard_core::hear::EARS;

use crate::Rng;
use crate::net::{Kind, PLANES, Widths};

fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let power = (bits >> 23 & 0xff) as i32 - 112;
    let rest = bits & 0x7f_ffff;
    if power <= 0 {
        if power < -10 { return sign; }
        let whole = (rest | 0x80_0000) >> (14 - power);
        return sign | whole as u16 + (((rest | 0x80_0000) >> (13 - power)) & 1) as u16;
    }
    if power >= 31 { return sign | 0x7bff; }
    (sign | (power as u16) << 10 | (rest >> 13) as u16) + (rest >> 12 & 1) as u16
}

fn whole(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (power, rest) = ((h >> 10 & 31) as i32, f32::from(h & 1023));
    sign * if power == 0 { rest * 2f32.powi(-24) } else { (1024.0 + rest) * 2f32.powi(power - 25) }
}

pub fn save(path: &Path, widths: Widths, said: &str, weights: &[Vec<f32>]) -> Result<(), String> {
    let sizes: Vec<String> = weights.iter().map(|w| w.len().to_string()).collect();
    let version = match widths.kind { Kind::UNet => 2, Kind::Conformer => 3 };
    let mut bytes = format!("{{\"postcard_net\":{version},\"ears\":{:?},\"fine\":{},\"widths\":{:?},\"sharp\":{:?},\"sizes\":[{}],\"note\":\"{said}\"}}\n", widths.ears, widths.fine, widths.net, crate::net::SHARP, sizes.join(",")).into_bytes();
    for w in weights.iter().flatten() { bytes.extend(half(*w).to_le_bytes()); }
    // Written beside and moved over, so that a stop in between loses nothing.
    let new = path.with_extension("new");
    fs::write(&new, bytes).and_then(|()| fs::rename(&new, path)).map_err(|e| format!("{}: {e}", path.display()))
}

/// A network from before had only the pictures to go by, at half their size. It
/// is given ears and the layers for what is fine, but nothing that listens to
/// them yet: it starts out as good as it was.
fn add_to(mut weights: Vec<Vec<f32>>, Widths { ears: [one, two], net, fine, .. }: Widths) -> Vec<Vec<f32>> {
    let mut rng = Rng(1);
    let mut fresh = |from: usize, to: usize| -> Vec<f32> { (0..from * to).map(|_| (rng.normal() * (2.0 / from as f64).sqrt()) as f32).collect() };
    let mut all = vec![fresh(EARS + 1, one), vec![0.0; one], fresh(one, two), vec![0.0; two]];
    weights[0] = weights[0].chunks_exact(9 * 4 * PLANES).flat_map(|old| [vec![0.0; 9 * 12 * two], old.to_vec()].concat()).collect();
    all.append(&mut weights);
    for from in [3 * two + PLANES + net[0] / 4, fine, fine] { all.extend([fresh(9 * from, fine), vec![0.0; fine]]); }
    all.extend([vec![0.0; 9 * fine * 3], vec![0.0; 3]]);
    all
}

/// The network in a file. One from before takes from `new` what it does not have.
pub fn load(path: &Path, new: Widths) -> Result<(Widths, Vec<Vec<f32>>), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let end = bytes.iter().position(|&b| b == b'\n').ok_or("not a network of Postcard's")?;
    let head = String::from_utf8_lossy(&bytes[..end]).into_owned();
    let list = |name: &str| -> Result<Vec<usize>, String> {
        let from = head.find(&format!("\"{name}\":[")).ok_or(format!("no {name} in the file"))? + name.len() + 4;
        let to = from + head[from..].find(']').ok_or("a broken file")?;
        head[from..to].split(',').map(|n| n.trim().parse().map_err(|_| "a broken file".to_string())).collect()
    };
    let net = list("widths")?.try_into().map_err(|_| "four widths were expected")?;
    let mut rest = bytes[end + 1..].chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
    let weights: Vec<Vec<f32>> = list("sizes")?.into_iter().map(|n| rest.by_ref().take(n).collect()).collect();
    if !head.contains("\"ears\":") { let widths = Widths { kind: Kind::UNet, net, ..new }; return Ok((widths, add_to(weights, widths))); }
    let fine = head.split("\"fine\":").nth(1).and_then(|rest| rest.split(',').next()?.parse().ok()).ok_or("a broken file")?;
    let kind = if head.contains("\"postcard_net\":3") { Kind::Conformer } else { Kind::UNet };
    Ok((Widths { kind, ears: list("ears")?.try_into().map_err(|_| "two widths of ears were expected")?, net, fine }, weights))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_floats_survive() {
        // Every one there is but the infinite and what is no number.
        for h in (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00) { assert_eq!(half(whole(h)), h); }
    }
}
