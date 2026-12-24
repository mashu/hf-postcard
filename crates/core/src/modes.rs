//! The modes: every time in milliseconds, from the start of a line.
//! After the Dayton paper (Barber, 2000), and for Wraase SC2-120 PySSTV.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Red, green and blue, one after the other.
    Rgb,
    /// Brightness, then both colours (Robot 72).
    Yuv,
    /// Two lines of brightness with their colours between them (PD).
    Pd,
    /// Brightness, and one colour a line in turn (Robot 36).
    R36,
}

/// One colour's stretch of a line. `Z` is the second line's brightness in a
/// PD mode, `C` whichever colour's turn it is in Robot 36.
#[derive(Clone, Copy, Debug)]
pub struct Scan {
    pub channel: char,
    pub at: f64,
    pub len: f64,
}

#[derive(Clone, Debug)]
pub struct Mode {
    pub id: &'static str,
    pub name: &'static str,
    /// The seven-bit code in the header.
    pub vis: u8,
    pub width: usize,
    pub height: usize,
    pub kind: Kind,
    pub period: f64,
    pub sync_at: f64,
    pub sync_len: f64,
    /// What Scottie sends once, before its first line.
    pub lead: f64,
    /// Rows of the picture in one period.
    pub rows: usize,
    pub scans: Vec<Scan>,
}

impl Mode {
    pub fn lines(&self) -> usize {
        self.height / self.rows
    }
    pub fn seconds(&self) -> f64 {
        self.lines() as f64 * self.period / 1000.0
    }
    pub(crate) fn scan(&self, channel: char) -> Scan {
        self.scans.iter().copied().find(|s| s.channel == channel).unwrap_or(self.scans[0])
    }
}

fn scans(list: &[(char, f64, f64)]) -> Vec<Scan> {
    list.iter().map(|&(channel, at, len)| Scan { channel, at, len }).collect()
}

type Named = (&'static str, &'static str, u8, usize, usize);

/// Sync, porch, then three scans with gaps between them and `after` the last.
fn rgb((id, name, vis, width, height): Named, sync: f64, porch: f64, gap: f64, after: f64, scan: f64, order: &str) -> Mode {
    let scans: Vec<Scan> =
        order.chars().enumerate().map(|(i, channel)| Scan { channel, at: sync + porch + i as f64 * (scan + gap), len: scan }).collect();
    let period = scans[2].at + scan + after;
    Mode { id, name, vis, width, height, kind: Kind::Rgb, period, sync_at: 0.0, sync_len: sync, lead: 0.0, rows: 1, scans }
}

fn scottie(id: &'static str, name: &'static str, vis: u8, scan: f64) -> Mode {
    Mode {
        id, name, vis, width: 320, height: 256, kind: Kind::Rgb, rows: 1, lead: 9.0,
        period: 3.0 * scan + 13.5, sync_at: 3.0 + 2.0 * scan, sync_len: 9.0,
        scans: scans(&[('G', 1.5, scan), ('B', 3.0 + scan, scan), ('R', 13.5 + 2.0 * scan, scan)]),
    }
}

fn pd((id, name, vis, width, height): Named, scan: f64) -> Mode {
    let at = |i: f64| 22.08 + i * scan;
    Mode {
        id, name, vis, width, height, kind: Kind::Pd, rows: 2, lead: 0.0, period: at(4.0), sync_at: 0.0, sync_len: 20.0,
        scans: scans(&[('Y', at(0.0), scan), ('V', at(1.0), scan), ('U', at(2.0), scan), ('Z', at(3.0), scan)]),
    }
}

pub static MODES: std::sync::LazyLock<Vec<Mode>> = std::sync::LazyLock::new(|| {
    let martin = |id, name, vis, scan| rgb((id, name, vis, 320, 256), 4.862, 0.572, 0.572, 0.572, scan, "GBR");
    let pasokon = |id, name, vis, unit: f64| rgb((id, name, vis, 640, 496), 25.0 * unit, 5.0 * unit, 5.0 * unit, 5.0 * unit, 640.0 * unit, "RGB");
    let wraase = |id, name, vis, scan| rgb((id, name, vis, 320, 256), 5.5225, 0.5, 0.0, 0.0, scan, "RGB");
    let robot = |id, name, vis, kind, period, scans| Mode {
        id, name, vis, width: 320, height: 240, kind, rows: 1, lead: 0.0, period, sync_at: 0.0, sync_len: 9.0, scans,
    };
    vec![
        martin("M1", "Martin M1", 44, 146.432),
        martin("M2", "Martin M2", 40, 73.216),
        scottie("S1", "Scottie S1", 60, 138.24),
        scottie("S2", "Scottie S2", 56, 88.064),
        scottie("SDX", "Scottie DX", 76, 345.6),
        robot("R36", "Robot 36", 8, Kind::R36, 150.0, scans(&[('Y', 12.0, 88.0), ('C', 106.0, 44.0)])),
        robot("R72", "Robot 72", 12, Kind::Yuv, 300.0, scans(&[('Y', 12.0, 138.0), ('V', 156.0, 69.0), ('U', 231.0, 69.0)])),
        pd(("PD50", "PD 50", 93, 320, 256), 91.52),
        pd(("PD90", "PD 90", 99, 320, 256), 170.24),
        pd(("PD120", "PD 120", 95, 640, 496), 121.6),
        pd(("PD160", "PD 160", 98, 512, 400), 195.584),
        pd(("PD180", "PD 180", 96, 640, 496), 183.04),
        pd(("PD240", "PD 240", 97, 640, 496), 244.48),
        pd(("PD290", "PD 290", 94, 800, 616), 228.8),
        pasokon("P3", "Pasokon P3", 113, 1.0 / 4.8),
        pasokon("P5", "Pasokon P5", 114, 1.0 / 3.2),
        pasokon("P7", "Pasokon P7", 115, 1.0 / 2.4),
        wraase("SC180", "Wraase SC2-180", 55, 235.0),
        wraase("SC120", "Wraase SC2-120", 63, 156.5),
    ]
});

pub fn by_id(id: &str) -> Option<&'static Mode> {
    MODES.iter().find(|m| m.id == id)
}
pub(crate) fn by_vis(vis: u8) -> Option<&'static Mode> {
    MODES.iter().find(|m| m.vis == vis)
}
