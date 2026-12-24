//! The network's file: a line of JSON, then every weight as a 16-bit float.

use std::fs;
use std::path::Path;

fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let power = (bits >> 23 & 0xff) as i32 - 112;
    let rest = bits & 0x7f_ffff;
    if power <= 0 {
        if power < -10 { return sign; }
        let whole = (rest | 0x80_0000) >> (13 - power);
        return sign | whole as u16 + (((rest | 0x80_0000) >> (12 - power)) & 1) as u16;
    }
    if power >= 31 { return sign | 0x7bff; }
    (sign | (power as u16) << 10 | (rest >> 13) as u16) + (rest >> 12 & 1) as u16
}

fn whole(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (power, rest) = ((h >> 10 & 31) as i32, f32::from(h & 1023));
    sign * if power == 0 { rest * 2f32.powi(-24) } else { (1024.0 + rest) * 2f32.powi(power - 25) }
}

pub fn save(path: &Path, widths: [usize; 4], said: &str, weights: &[Vec<f32>]) -> Result<(), String> {
    let sizes: Vec<String> = weights.iter().map(|w| w.len().to_string()).collect();
    let mut bytes = format!("{{\"postcard_net\":1,\"widths\":{widths:?},\"sharp\":{:?},\"sizes\":[{}],\"note\":\"{said}\"}}\n", crate::net::SHARP, sizes.join(",")).into_bytes();
    for w in weights.iter().flatten() { bytes.extend(half(*w).to_le_bytes()); }
    // Written beside and moved over, so that a stop in between loses nothing.
    let new = path.with_extension("new");
    fs::write(&new, bytes).and_then(|()| fs::rename(&new, path)).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load(path: &Path) -> Result<([usize; 4], Vec<Vec<f32>>), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let end = bytes.iter().position(|&b| b == b'\n').ok_or("not a network of Postcard's")?;
    let head = String::from_utf8_lossy(&bytes[..end]).into_owned();
    let list = |name: &str| -> Result<Vec<usize>, String> {
        let from = head.find(&format!("\"{name}\":[")).ok_or(format!("no {name} in the file"))? + name.len() + 4;
        let to = from + head[from..].find(']').ok_or("a broken file")?;
        head[from..to].split(',').map(|n| n.trim().parse().map_err(|_| "a broken file".to_string())).collect()
    };
    let widths: [usize; 4] = list("widths")?.try_into().map_err(|_| "four widths were expected")?;
    let mut rest = bytes[end + 1..].chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
    let weights: Vec<Vec<f32>> = list("sizes")?.into_iter().map(|n| rest.by_ref().take(n).collect()).collect();
    Ok((widths, weights))
}
