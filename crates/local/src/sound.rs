//! The radio's sound: straight from its card with ALSA's own `arecord` and
//! `aplay`, or shared through PulseAudio or PipeWire where the card is taken.

use std::fs;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

pub const RATE: u32 = 48_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub id: String,
    pub name: String,
    card: Option<String>,
    device: String,
}

fn command(name: &str) -> Command {
    let mut c = Command::new(name);
    c.env("LC_ALL", "C.UTF-8").env("LANGUAGE", "en").stdin(Stdio::null());
    c
}
/// What a program prints, or nothing if it is missing or fails.
fn output_of(name: &str, args: &[&str]) -> String {
    command(name).args(args).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
}

/// `card 2: Device [USB Audio Device], device 0: USB Audio [USB Audio]`
fn cards(text: &str) -> Vec<Input> {
    text.lines().filter_map(|line| {
        let (number, rest) = line.strip_prefix("card ")?.split_once(": ")?;
        let (short, rest) = rest.split_once(" [")?;
        let (name, rest) = rest.split_once("], device ")?;
        let device = rest.split_once(':')?.0;
        Some(Input { id: format!("plughw:CARD={short},DEV={device}"), name: format!("{name} ({short})"), card: Some(number.into()), device: device.into() })
    }).collect()
}
/// `pactl list sources`, without those that listen to a loudspeaker.
fn sources(text: &str) -> Vec<Input> {
    let mut found: Vec<Input> = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(id) = line.strip_prefix("Name: ") {
            found.push(Input { id: format!("pulse:{id}"), name: id.into(), card: None, device: String::new() });
        } else if let (Some(last), Some(name)) = (found.last_mut(), line.strip_prefix("Description: ")) {
            last.name = name.into();
        } else if let (Some(last), Some((key, value))) = (found.last_mut(), line.split_once(" = "))
            && ["alsa.card", "api.alsa.card", "api.alsa.pcm.card"].contains(&key)
        {
            last.card = Some(value.trim_matches('"').into());
        }
    }
    found.retain(|s| !s.id.ends_with(".monitor"));
    found
}

/// Every card once, then what only the sound server has, such as Bluetooth.
pub fn inputs() -> Vec<Input> {
    let mut found = cards(&output_of("arecord", &["-l"]));
    for source in sources(&output_of("pactl", &["list", "sources"])) {
        if source.card.is_none() || !found.iter().any(|c| c.card == source.card) {
            found.push(source);
        }
    }
    found
}
pub fn outputs() -> Vec<Input> {
    cards(&output_of("aplay", &["-l"]))
}

/// The programs that are recording from a card now.
pub fn holders(input: &Input) -> Vec<String> {
    let Some(card) = &input.card else { return Vec::new() };
    let wanted = format!("/dev/snd/pcmC{card}D{}c", input.device);
    let mut names: Vec<String> = fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|p| {
        let pid = p.file_name().to_string_lossy().parse::<u32>().ok()?;
        let open = fs::read_dir(p.path().join("fd")).ok()?.flatten().any(|fd| fs::read_link(fd.path()).is_ok_and(|to| to.as_os_str() == wanted.as_str()));
        open.then(|| format!("{} (process {pid})", fs::read_to_string(p.path().join("comm")).unwrap_or_default().trim()))
    }).collect();
    names.sort();
    names
}

fn reason(input: &Input, said: &str) -> String {
    let held = holders(input);
    let server = |h: &String| ["pipewire", "pulseaudio", "wireplumber"].iter().any(|s| h.starts_with(s));
    if !held.is_empty() && held.iter().all(server) {
        let units = if held[0].starts_with("pulse") { "pulseaudio" } else { "pipewire pipewire-pulse wireplumber" };
        return format!("The system's sound server has the card but passes no sound on. Restart it: systemctl --user restart {units}, then press Listen. ({said})");
    }
    if !held.is_empty() {
        return format!("The radio's sound is held by {}. Close it, then press Listen. ({said})", held.join(", "));
    }
    if said.to_lowercase().contains("permission") {
        return format!("This user may not use the sound card. Run: sudo usermod -aG audio $USER, then log in again. ({said})");
    }
    format!("No sound could be read from {}. ({said})", input.name)
}

/// A recording under way. Dropped, it stops.
pub struct Recording {
    child: Child,
    first: Vec<u8>,
    rest: mpsc::Receiver<Vec<u8>>,
}
impl Drop for Recording {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Recording {
    /// The next piece of sound, 16-bit, one channel; none once it has ended.
    pub fn next(&mut self) -> Option<Vec<u8>> {
        if !self.first.is_empty() {
            return Some(std::mem::take(&mut self.first));
        }
        self.rest.recv_timeout(Duration::from_secs(10)).ok()
    }
    fn open(way: &Input) -> Result<Self, String> {
        let rate = RATE.to_string();
        let mut c = match way.id.strip_prefix("pulse:") {
            Some(source) => {
                let mut c = command("parec");
                c.args([&format!("--device={source}"), "--format=s16le", "--channels=1", &format!("--rate={rate}"), "--latency-msec=60"]);
                c
            }
            None => {
                let mut c = command("arecord");
                c.args(["-q", "-D", &way.id, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", &rate]);
                c
            }
        };
        let mut child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
        let (send, rest) = mpsc::sync_channel(64);
        if let Some(mut out) = child.stdout.take() {
            std::thread::spawn(move || {
                let mut piece = vec![0; 8192];
                while let Ok(n @ 1..) = out.read(&mut piece) {
                    if send.send(piece[..n].to_vec()).is_err() { break }
                }
            });
        }
        match rest.recv_timeout(Duration::from_secs(4)) {
            Ok(first) => Ok(Self { child, first, rest }),
            Err(_) => {
                let _ = child.kill();
                let mut said = String::new();
                if let Some(mut e) = child.stderr.take() { let _ = e.read_to_string(&mut said); }
                let _ = child.wait();
                let said = said.split_whitespace().collect::<Vec<_>>().join(" ");
                Err(if said.is_empty() { "it opened, but sent nothing".into() } else { said })
            }
        }
    }
}

/// Record from an input: the card itself, or, if that is taken, shared
/// through the sound server.
pub fn record(input: &Input) -> Result<Recording, String> {
    let mut said = Vec::new();
    match Recording::open(input) {
        Ok(r) => return Ok(r),
        Err(why) => said.push(why),
    }
    if !input.id.starts_with("pulse:") {
        for source in sources(&output_of("pactl", &["list", "sources"])).iter().filter(|s| s.card.is_some() && s.card == input.card) {
            match Recording::open(source) {
                Ok(r) => return Ok(r),
                Err(why) => said.push(format!("through the sound server: {why}")),
            }
        }
    }
    Err(reason(input, &said.join("; ")))
}

/// A player for 16-bit sound of one channel; its standard input is open.
pub fn player(output: &str) -> Result<Child, String> {
    let mut child = command("aplay")
        .args(["-q", "-D", output, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", &RATE.to_string(), "--buffer-time=300000"])
        .stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("aplay: {e}"))?;
    std::thread::sleep(Duration::from_millis(400));
    if let Ok(Some(_)) = child.try_wait() {
        let mut said = String::new();
        if let Some(mut e) = child.stderr.take() { let _ = e.read_to_string(&mut said); }
        return Err(format!("The radio's sound card wouldn't open for sending, so nothing was sent. Is another program using it? ({})", said.trim()));
    }
    Ok(child)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_read_as_arecord_lists_them() {
        let found = cards("**** List of CAPTURE Hardware Devices ****\ncard 0: PCH [HDA Intel PCH], device 0: ALC287 Analog [ALC287 Analog]\n  Subdevices: 0/1\ncard 2: Device [USB Audio Device], device 0: USB Audio [USB Audio]\n");
        assert_eq!(found.len(), 2);
        assert_eq!((found[1].id.as_str(), found[1].name.as_str(), found[1].card.as_deref()), ("plughw:CARD=Device,DEV=0", "USB Audio Device (Device)", Some("2")));
    }

    #[test]
    fn sources_know_their_card_and_monitors_are_left_out() {
        let found = sources("Source #1\n\tName: alsa_output.usb.monitor\n\tDescription: Monitor\nSource #2\n\tName: alsa_input.usb\n\tDescription: Urządzenie USB\n\t\talsa.card = \"2\"\n");
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].id.as_str(), found[0].name.as_str(), found[0].card.as_deref()), ("pulse:alsa_input.usb", "Urządzenie USB", Some("2")));
    }
}
