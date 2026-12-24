//! Sending. A card goes out only when the page asks for it, and only near the
//! image frequencies of the band plan.
//!
//! The transmitter is keyed by the RTS line of the radio's second serial port,
//! never by a command: the line is up only while this program holds the port,
//! so if the program ends, crashes or is killed, the system closes the port
//! and the radio goes back to receive. The key is also let go when the card
//! ends, when Stop is pressed, when the page is silent for three seconds, and
//! when the sound stops.

use std::fs;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::Child;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::sound::{RATE, player};

/// Dial frequencies, kHz: the image centres of activity in the IARU Region 1
/// band plan, and the sideband used there.
pub const SPOTS: [(f64, &str); 5] = [(3735.0, "lsb"), (7165.0, "lsb"), (14230.0, "usb"), (21340.0, "usb"), (28680.0, "usb")];
/// How far from one a card may be sent, kHz.
pub const AROUND: f64 = 3.0;
/// The slowest mode takes 407 seconds.
const LONGEST: usize = 430;
/// The page tells us it is there twice a second or so.
const SILENCE: Duration = Duration::from_secs(3);

pub fn allowed(khz: f64, side: &str) -> bool {
    SPOTS.iter().any(|(spot, its)| (khz - spot).abs() <= AROUND && side == *its)
}

pub struct Port {
    pub id: String,
    pub name: String,
    pub keys: bool,
}
/// The serial ports, by the names that stay the same from day to day.
pub fn ports() -> Vec<Port> {
    let mut found: Vec<(std::path::PathBuf, Port)> = fs::read_dir("/dev/serial/by-id").into_iter().flatten().flatten().map(|link| {
        let (id, real) = (link.path().to_string_lossy().into_owned(), fs::canonicalize(link.path()).unwrap_or_default());
        let keys = id.contains("CP2105") && id.contains("-if01");
        let kind = if keys { ", Standard: keys the radio" } else if id.contains("CP2105") { ", Enhanced: CAT" } else { "" };
        let name = format!("{}{kind}", real.file_name().unwrap_or_default().to_string_lossy());
        (real, Port { id, name, keys })
    }).collect();
    for port in fs::read_dir("/dev").into_iter().flatten().flatten().map(|p| p.path()) {
        let name = port.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if (name.starts_with("ttyUSB") || name.starts_with("ttyACM")) && !found.iter().any(|(real, _)| *real == port) {
            found.push((port.clone(), Port { id: port.to_string_lossy().into_owned(), name, keys: false }));
        }
    }
    found.sort_by(|a, b| a.1.name.cmp(&b.1.name));
    found.into_iter().map(|(_, port)| port).collect()
}

/// The radio's PTT, or something that stands in for it.
pub trait Key: Send {
    fn down(&mut self) -> Result<(), String>;
    /// Let go. Must be safe to call twice.
    fn up(&mut self);
}

/// The RTS line of a serial port. Dropped, by whatever, it is let go.
struct Rts(Option<fs::File>);
impl Rts {
    fn open(path: &str) -> Result<Self, String> {
        let file = fs::OpenOptions::new().read(true).write(true).custom_flags(libc::O_NOCTTY | libc::O_NONBLOCK).open(Path::new(path)).map_err(|e| e.to_string())?;
        lines(&file, libc::TIOCMBIC, libc::TIOCM_RTS | libc::TIOCM_DTR)?;
        // The lines drop when the port is closed, and are ours alone.
        // SAFETY: the descriptor is open for as long as `file` lives, and `settings` is ours.
        unsafe {
            let mut settings: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(file.as_raw_fd(), &mut settings) != 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
            settings.c_cflag |= libc::CLOCAL | libc::HUPCL;
            settings.c_cflag &= !libc::CRTSCTS;
            if libc::tcsetattr(file.as_raw_fd(), libc::TCSANOW, &settings) != 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
        }
        Ok(Self(Some(file)))
    }
}
fn lines(port: &fs::File, how: libc::Ioctl, which: libc::c_int) -> Result<(), String> {
    // SAFETY: TIOCMBIS and TIOCMBIC read one int, which lives through the call.
    if unsafe { libc::ioctl(port.as_raw_fd(), how, &which) } == 0 { Ok(()) } else { Err(std::io::Error::last_os_error().to_string()) }
}
impl Key for Rts {
    fn down(&mut self) -> Result<(), String> {
        self.0.as_ref().map_or(Err("the port is closed".into()), |port| lines(port, libc::TIOCMBIS, libc::TIOCM_RTS))
    }
    fn up(&mut self) {
        if let Some(port) = self.0.take() {
            let _ = lines(&port, libc::TIOCMBIC, libc::TIOCM_RTS | libc::TIOCM_DTR);
        }
    }
}
impl Drop for Rts {
    fn drop(&mut self) {
        self.up();
    }
}

#[derive(Clone, Default)]
pub struct Status {
    pub sending: bool,
    pub at: f64,
    pub of: f64,
    pub why: String,
}
struct Shared {
    status: Status,
    heard: Instant,
    stop: bool,
}
#[derive(Clone)]
pub struct Sender(Arc<Mutex<Shared>>);

impl Sender {
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(Shared { status: Status::default(), heard: Instant::now(), stop: false })))
    }
    fn with<T>(&self, f: impl FnOnce(&mut Shared) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }
    /// The page is there.
    pub fn beat(&self) -> Status {
        self.with(|s| { s.heard = Instant::now(); s.status.clone() })
    }
    pub fn halt(&self) -> Status {
        self.with(|s| { s.stop = true; s.status.clone() })
    }
    pub fn status(&self) -> Status {
        self.with(|s| s.status.clone())
    }

    /// Send 16-bit sound, or say why not: then nothing was keyed.
    pub fn start(&self, sound: Vec<u8>, port: &str, output: &str) -> Result<(), String> {
        self.start_with(sound, || player(output), || Rts::open(port).map(|k| Box::new(k) as Box<dyn Key>))
    }
    fn start_with(&self, sound: Vec<u8>, play: impl FnOnce() -> Result<Child, String>, key: impl FnOnce() -> Result<Box<dyn Key>, String>) -> Result<(), String> {
        let of = sound.len() as f64 / 2.0 / f64::from(RATE);
        if sound.is_empty() || of > LONGEST as f64 {
            return Err("That is not a card's length, so nothing was sent.".into());
        }
        if self.with(|s| std::mem::replace(&mut s.status.sending, true)) {
            return Err("A card is already being sent.".into());
        }
        // The sound card is opened first: if it won't, nothing is keyed.
        let ready = play().and_then(|mut child| match key() {
            Ok(key) => Ok((child, key)),
            Err(why) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(format!("The port that keys the radio wouldn't open, so nothing was sent. Is another program using it? ({why})"))
            }
        });
        let (child, key) = match ready {
            Ok(ready) => ready,
            Err(why) => {
                self.with(|s| s.status.sending = false);
                return Err(why);
            }
        };
        self.with(|s| { s.stop = false; s.heard = Instant::now(); s.status = Status { sending: true, at: 0.0, of, why: String::new() }; });
        let sender = self.clone();
        std::thread::spawn(move || sender.run(sound, of, child, key));
        Ok(())
    }

    fn run(&self, sound: Vec<u8>, of: f64, mut child: Child, key: Box<dyn Key>) {
        // Whatever happens below, dropping this lets go of the key and says so.
        struct Over { key: Arc<Mutex<Box<dyn Key>>>, sender: Sender, why: String }
        impl Drop for Over {
            fn drop(&mut self) {
                self.key.lock().unwrap_or_else(std::sync::PoisonError::into_inner).up();
                let why = std::mem::take(&mut self.why);
                println!("  Back to receive. {why}");
                self.sender.with(|s| { s.status.sending = false; s.status.why = why; });
            }
        }
        let key = Arc::new(Mutex::new(key));
        // A second hand on the key: were this thread ever to hang, it lets go.
        let (guard, limit) = (Arc::downgrade(&key), Duration::from_secs_f64(of + 4.0));
        std::thread::spawn(move || { std::thread::sleep(limit); if let Some(key) = guard.upgrade() { key.lock().unwrap_or_else(std::sync::PoisonError::into_inner).up(); } });
        let mut over = Over { key: key.clone(), sender: self.clone(), why: String::new() };
        // Sound is handed over by a thread of its own, which may wait for the card.
        let input = child.stdin.take();
        let keyed = key.lock().unwrap_or_else(std::sync::PoisonError::into_inner).down();
        if let Err(why) = keyed {
            over.why = format!("The radio couldn't be keyed: {why}");
        } else {
            println!("  Sending, {of:.0} s.");
            let began = Instant::now();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(250));
                if let Some(mut input) = input {
                    let _ = input.write_all(&sound);
                }
            });
            loop {
                std::thread::sleep(Duration::from_millis(20));
                let at = began.elapsed().as_secs_f64();
                let (stop, silent) = self.with(|s| { s.status.at = at.min(of); (s.stop, s.heard.elapsed() > SILENCE) });
                let ended = matches!(child.try_wait(), Ok(Some(_)) | Err(_));
                over.why = if stop { "Stopped." }
                    else if silent { "The page stopped answering, so sending was stopped." }
                    else if ended && at < of { "The sound card stopped, so sending was stopped." }
                    else if ended || at > of + 1.0 { "" }
                    else { continue }.into();
                break;
            }
        }
        drop(over); // the key first, then the rest
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    struct Told(Arc<Mutex<Vec<&'static str>>>, bool);
    impl Key for Told {
        fn down(&mut self) -> Result<(), String> { self.0.lock().unwrap().push("down"); self.1 = true; Ok(()) }
        fn up(&mut self) { if std::mem::take(&mut self.1) { self.0.lock().unwrap().push("up"); } }
    }
    fn go(seconds: f64, script: &'static str, during: impl Fn(&Sender, f64)) -> (Vec<&'static str>, Status, f64) {
        let (sender, log) = (Sender::new(), Arc::new(Mutex::new(Vec::new())));
        let key = Told(log.clone(), false);
        let sound = vec![0; (seconds * 2.0 * f64::from(RATE)) as usize];
        sender.start_with(sound, || Command::new("sh").args(["-c", script]).stdin(Stdio::piped()).spawn().map_err(|e| e.to_string()), || Ok(Box::new(key))).unwrap();
        let began = Instant::now();
        while sender.status().sending { during(&sender, began.elapsed().as_secs_f64()); std::thread::sleep(Duration::from_millis(20)); }
        let log = log.lock().unwrap().clone();
        (log, sender.status(), began.elapsed().as_secs_f64())
    }
    const PLAYS: &str = "sleep 1.3; cat > /dev/null; sleep 9";

    #[test]
    fn a_card_is_sent_whole_and_the_key_let_go() {
        let (log, status, took) = go(1.0, PLAYS, |s, _| { s.beat(); });
        assert_eq!((log, status.why.as_str()), (vec!["down", "up"], ""));
        assert!((1.0..3.0).contains(&took));
    }
    #[test]
    fn stop_lets_go_at_once() {
        let (log, status, took) = go(30.0, PLAYS, |s, at| { s.beat(); if at > 0.5 { s.halt(); } });
        assert_eq!((log, status.why.as_str()), (vec!["down", "up"], "Stopped."));
        assert!(took < 0.8);
    }
    #[test]
    fn a_page_that_is_gone_lets_go() {
        let (log, status, took) = go(30.0, PLAYS, |_, _| {});
        assert_eq!(log, ["down", "up"]);
        assert!(status.why.contains("page") && took < 3.6);
    }
    #[test]
    fn a_sound_card_that_dies_lets_go() {
        let (log, status, _) = go(30.0, "sleep 0.4", |s, _| { s.beat(); });
        assert_eq!(log, ["down", "up"]);
        assert!(status.why.contains("sound card"));
    }
    #[test]
    fn nothing_is_keyed_if_the_sound_card_will_not_open() {
        let sender = Sender::new();
        let asked = Arc::new(Mutex::new(false));
        let seen = asked.clone();
        let said = sender.start_with(vec![0; 96_000], || Err("busy".into()), move || { *seen.lock().unwrap() = true; Err(String::new()) });
        assert_eq!(said, Err("busy".into()));
        assert!(!*asked.lock().unwrap() && !sender.status().sending);
    }
    #[test]
    fn only_the_band_plans_image_frequencies() {
        for (khz, side, may) in [(14230.0, "usb", true), (14233.0, "usb", true), (14233.5, "usb", false), (14230.0, "lsb", false), (7165.0, "lsb", true), (14074.0, "usb", false), (f64::NAN, "usb", false)] {
            assert_eq!(allowed(khz, side), may, "{khz} {side}");
        }
    }
}
