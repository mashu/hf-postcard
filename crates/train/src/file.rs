//! The network's file: a line of JSON, then every weight as a 16-bit float. A
//! flow stands behind the network that it goes on from, in the same way.

use std::fs;
use std::path::Path;

use postcard_core::hear::EARS;

use crate::Rng;
use crate::net::{Kind, PLANES, Widths};

pub fn half(x: f32) -> u16 {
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
    let version = match widths.kind { Kind::UNet => 2, Kind::Conformer => 3 } + if widths.received { 2 } else { 0 };
    let mut bytes = format!("{{\"postcard_net\":{version},\"ears\":{:?},\"fine\":{},\"widths\":{:?},\"sharp\":{:?},{},\"note\":\"{said}\"}}\n", widths.ears, widths.fine, widths.net, crate::net::SHARP, sizes(weights)).into_bytes();
    for w in weights.iter().flatten() { bytes.extend(half(*w).to_le_bytes()); }
    write(path, &bytes)
}

fn sizes(weights: &[Vec<f32>]) -> String { format!("\"sizes\":{:?}", weights.iter().map(Vec::len).collect::<Vec<_>>()).replace(' ', "") }

/// Written beside and moved over, so that a stop in between loses nothing.
fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let new = path.with_extension("new");
    fs::write(&new, bytes).and_then(|()| fs::rename(&new, path)).map_err(|e| format!("{}: {e}", path.display()))
}

/// A flow, as it is kept.
pub struct Flow {
    pub widths: [usize; 4],
    /// In how many steps the page goes.
    pub steps: usize,
    pub off: Vec<f32>,
    pub noise: f32,
    pub weights: Vec<Vec<f32>>,
}

/// The network in `net`, and behind it the flow that goes on from it.
pub fn save_flow(path: &Path, net: &Path, flow: &Flow, said: &str) -> Result<(), String> {
    let mut bytes = fs::read(net).map_err(|e| format!("{}: {e}", net.display()))?;
    bytes.truncate(end(&bytes)?);
    bytes.extend(format!("{{\"postcard_flow\":1,\"widths\":{:?},\"steps\":{},\"off\":{:?},\"noise\":{:?},\"sharp\":{:?},{},\"note\":\"{said}\"}}\n", flow.widths, flow.steps, flow.off, flow.noise, crate::net::SHARP, sizes(&flow.weights)).into_bytes());
    for w in flow.weights.iter().flatten() { bytes.extend(half(*w).to_le_bytes()); }
    write(path, &bytes)
}

/// The flow in a file, if there is one.
pub fn load_flow(path: &Path) -> Result<Option<Flow>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = &bytes[end(&bytes)?..];
    if bytes.is_empty() { return Ok(None); }
    let (head, rest) = head(bytes)?;
    let number = |name: &str| -> Result<f32, String> { head.split(&format!("\"{name}\":")).nth(1).and_then(|rest| rest.split(',').next()?.parse().ok()).ok_or("a broken file".into()) };
    Ok(Some(Flow {
        widths: list(&head, "widths")?.try_into().map_err(|_| "four widths were expected")?,
        steps: number("steps")? as usize,
        off: list(&head, "off")?,
        noise: number("noise")?,
        weights: weights(&list(&head, "sizes")?, rest),
    }))
}

/// The line of JSON that comes first, and the rest.
fn head(bytes: &[u8]) -> Result<(String, &[u8]), String> {
    let end = bytes.iter().position(|&b| b == b'\n').ok_or("not a network of Postcard's")?;
    Ok((String::from_utf8_lossy(&bytes[..end]).into_owned(), &bytes[end + 1..]))
}
fn list<T: std::str::FromStr>(head: &str, name: &str) -> Result<Vec<T>, String> {
    let from = head.find(&format!("\"{name}\":[")).ok_or(format!("no {name} in the file"))? + name.len() + 4;
    let to = from + head[from..].find(']').ok_or("a broken file")?;
    head[from..to].split(',').map(|n| n.trim().parse().map_err(|_| "a broken file".to_string())).collect()
}
fn weights(sizes: &[usize], bytes: &[u8]) -> Vec<Vec<f32>> {
    let mut rest = bytes.chunks_exact(2).map(|b| whole(u16::from_le_bytes([b[0], b[1]])));
    sizes.iter().map(|&n| rest.by_ref().take(n).collect()).collect()
}
/// Where the network ends, and its flow begins if it has one.
fn end(bytes: &[u8]) -> Result<usize, String> {
    let (head, rest) = head(bytes)?;
    let end = bytes.len() - rest.len() + 2 * list::<usize>(&head, "sizes")?.iter().sum::<usize>();
    if end <= bytes.len() { Ok(end) } else { Err("the file is cut off".into()) }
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
    let (head, rest) = head(&bytes)?;
    let net = list(&head, "widths")?.try_into().map_err(|_| "four widths were expected")?;
    let weights = weights(&list(&head, "sizes")?, rest);
    if !head.contains("\"ears\":") { let widths = Widths { kind: Kind::UNet, received: false, net, ..new }; return Ok((widths, add_to(weights, widths))); }
    let fine = head.split("\"fine\":").nth(1).and_then(|rest| rest.split(',').next()?.parse().ok()).ok_or("a broken file")?;
    let (kind, received) = match head.split("\"postcard_net\":").nth(1).and_then(|rest| rest.split(',').next()) {
        Some("2") => (Kind::UNet, false),
        Some("3") => (Kind::Conformer, false),
        Some("4") => (Kind::UNet, true),
        Some("5") => (Kind::Conformer, true),
        _ => return Err("a network of a kind that this version doesn't know".into()),
    };
    Ok((Widths { kind, received, ears: list(&head, "ears")?.try_into().map_err(|_| "two widths of ears were expected")?, net, fine }, weights))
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
