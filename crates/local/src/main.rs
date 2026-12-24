//! hf-postcard: Postcard on this computer.
//!
//!     hf-postcard                  start, and open the page in a browser
//!     hf-postcard --no-open        start only
//!     hf-postcard --list           show the sound inputs, and stop
//!     hf-postcard --port 9000      another port than 8770
//!     hf-postcard --allow https://example.org    let a page hosted there use this program too
//!
//! It serves the page, and reads and plays the radio's sound for it, so that
//! the browser need not be able to. Only this computer can reach it, and only
//! its own page and the project's own site may ask it anything.

mod send;
mod sound;
include!(concat!(env!("OUT_DIR"), "/site.rs"));

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Arc;
use std::time::Duration;

/// Where the page is hosted. Pages of the same owner share this address.
const HOME: &str = "https://mashu.github.io";
const PORT: u16 = 8770;

struct Ask {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
}
impl Ask {
    fn header(&self, name: &str) -> &str {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map_or("", |(_, v)| v)
    }
    fn value(&self, name: &str) -> &str {
        self.query.iter().find(|(n, _)| n == name).map_or("", |(_, v)| v)
    }
}
fn plain(text: &str) -> String {
    let (bytes, mut out, mut i) = (text.as_bytes(), Vec::new(), 0);
    while i < bytes.len() {
        let hex = (bytes[i] == b'%').then(|| text.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())).flatten();
        out.push(hex.unwrap_or(if bytes[i] == b'+' { b' ' } else { bytes[i] }));
        i += if hex.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn read(from: &mut impl BufRead) -> Option<Ask> {
    let mut line = String::new();
    from.take(8192).read_line(&mut line).ok()?;
    let mut words = line.split_whitespace();
    let (method, target) = (words.next()?.to_string(), words.next()?.to_string());
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    let query = query.split('&').filter_map(|p| p.split_once('=')).map(|(n, v)| (plain(n), plain(v))).collect();
    let mut headers = Vec::new();
    for _ in 0..100 {
        let mut line = String::new();
        from.take(16_384).read_line(&mut line).ok()?;
        let line = line.trim_end();
        if line.is_empty() {
            return Some(Ask { method, path: path.to_string(), query, headers });
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_string(), value.trim().to_string()));
        }
    }
    None
}

fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => { out.push('\\'); out.push(c); }
            c if (c as u32) < 32 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Program {
    port: u16,
    allowed: Vec<String>,
    sender: send::Sender,
}

impl Program {
    /// Who asks. `None` if they may not: another web site must neither listen
    /// nor send through this program. Otherwise the site to be told it may.
    fn asker(&self, ask: &Ask) -> Option<Option<String>> {
        let host = ask.header("Host");
        let own = [format!("localhost:{}", self.port), format!("127.0.0.1:{}", self.port)];
        if !own.iter().any(|o| o == host) {
            return None;
        }
        let origin = ask.header("Origin");
        if origin.is_empty() {
            // A browser says of a plain GET where it comes from; typed in, it is "none".
            let safe = ask.method == "GET" && matches!(ask.header("Sec-Fetch-Site"), "" | "none" | "same-origin");
            return safe.then_some(None);
        }
        let mine = own.iter().any(|o| origin == format!("http://{o}"));
        (mine || self.allowed.iter().any(|a| a == origin)).then(|| Some(origin.to_string()))
    }

    fn serve(&self, mut stream: TcpStream) -> std::io::Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(20)))?;
        stream.set_write_timeout(Some(Duration::from_secs(20)))?;
        let mut from = BufReader::new(stream.try_clone()?);
        let Some(ask) = read(&mut from) else { return Ok(()) };
        let Some(origin) = self.asker(&ask) else { return answer(&mut stream, 403, "text/plain", b"Only the page itself may ask.", None) };
        let origin = origin.as_deref();
        let mut say = |code: u16, kind: &str, body: &[u8]| answer(&mut stream, code, kind, body, origin);
        let text = "text/plain; charset=utf-8";
        match (ask.method.as_str(), ask.path.as_str()) {
            ("OPTIONS", _) => say(204, text, b""),
            ("GET", "/inputs") => {
                let list: Vec<String> = sound::inputs().iter().map(|i| format!("{{\"id\":{},\"name\":{}}}", quoted(&i.id), quoted(&i.name))).collect();
                say(200, "application/json", format!("{{\"postcard\":1,\"rate\":{},\"inputs\":[{}]}}", sound::RATE, list.join(",")).as_bytes())
            }
            ("GET", "/station") => {
                let ports: Vec<String> = send::ports().iter().map(|p| format!("{{\"id\":{},\"name\":{},\"keys\":{}}}", quoted(&p.id), quoted(&p.name), p.keys)).collect();
                let outputs: Vec<String> = sound::outputs().iter().map(|o| format!("{{\"id\":{},\"name\":{}}}", quoted(&o.id), quoted(&o.name))).collect();
                let spots: Vec<String> = send::SPOTS.iter().map(|(k, s)| format!("\"{k}\":\"{s}\"")).collect();
                say(200, "application/json", format!("{{\"ports\":[{}],\"outputs\":[{}],\"spots\":{{{}}},\"around\":{}}}", ports.join(","), outputs.join(","), spots.join(","), send::AROUND).as_bytes())
            }
            ("GET", "/audio") => {
                let Some(input) = sound::inputs().into_iter().find(|i| i.id == ask.value("device")) else {
                    return say(404, text, b"That input isn't there now. Is the radio plugged in and on?");
                };
                match sound::record(&input) {
                    Err(why) => { println!("  {why}"); say(503, text, why.as_bytes()) }
                    Ok(mut recording) => {
                        println!("  Listening: {}", input.name);
                        let done = (|| {
                            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\n{}\r\n", permission(origin))?;
                            while let Some(piece) = recording.next() { stream.write_all(&piece)?; }
                            Ok(())
                        })();
                        println!("  Stopped listening.");
                        done
                    }
                }
            }
            ("POST", path) => {
                // A header that a page of another site can only send if we let it.
                if ask.header("X-Postcard") != "1" { return say(403, text, b"Only the page itself may ask."); }
                match path {
                    "/beat" => say(200, "application/json", told(&self.sender.beat()).as_bytes()),
                    "/halt" => say(200, "application/json", told(&self.sender.halt()).as_bytes()),
                    "/send" => match self.send(&ask, &mut from) {
                        Ok(()) => say(200, "application/json", told(&self.sender.status()).as_bytes()),
                        Err(why) => say(409, text, why.as_bytes()),
                    },
                    _ => say(404, text, b"Not here."),
                }
            }
            ("GET", path) => {
                let name = if path == "/" { "index.html" } else { path.trim_start_matches('/') };
                match SITE.iter().find(|(n, _)| *n == name) {
                    Some((_, body)) => say(200, kind(name), body),
                    None if name == "index.html" => say(404, text, b"This program was built without its page. Run ./build.sh, which makes both."),
                    None => say(404, text, b"Not here."),
                }
            }
            _ => say(405, text, b"Not that way."),
        }
    }

    fn send(&self, ask: &Ask, from: &mut impl Read) -> Result<(), String> {
        let size: usize = ask.header("Content-Length").parse().map_err(|_| "The card has no length, so nothing was sent.")?;
        if size > 430 * 2 * sound::RATE as usize { return Err("That is too long for a card, so nothing was sent.".into()); }
        let mut card = vec![0; size];
        from.read_exact(&mut card).map_err(|_| "The card didn't arrive whole, so nothing was sent.")?;
        let khz: f64 = ask.value("khz").parse().map_err(|_| "The radio's frequency isn't known, so nothing was sent.")?;
        let side = ask.value("side");
        if !send::allowed(khz, side) { return Err(format!("{khz:.1} kHz {} isn't an SSTV frequency in the band plan, so nothing was sent.", side.to_uppercase())); }
        let (port, out) = (ask.value("port"), ask.value("out"));
        if !send::ports().iter().any(|p| p.id == port) || !sound::outputs().iter().any(|o| o.id == out) {
            return Err("Choose the port that keys the radio and its sound output. One of them isn't there now.".into());
        }
        self.sender.start(card, port, out)
    }
}

fn told(s: &send::Status) -> String {
    format!("{{\"sending\":{},\"at\":{:.2},\"of\":{:.2},\"why\":{}}}", s.sending, s.at, s.of, quoted(&s.why))
}
fn kind(name: &str) -> &'static str {
    match name.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("svg") => "image/svg+xml",
        _ => "application/octet-stream",
    }
}
fn permission(origin: Option<&str>) -> String {
    origin.map_or(String::new(), |o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST\r\nAccess-Control-Allow-Headers: X-Postcard, Content-Type\r\nAccess-Control-Allow-Private-Network: true\r\nAccess-Control-Max-Age: 600\r\n"))
}
fn answer(stream: &mut TcpStream, code: u16, kind: &str, body: &[u8], origin: Option<&str>) -> std::io::Result<()> {
    let name = match code { 200 => "OK", 204 => "No Content", 403 => "Forbidden", 404 => "Not Found", 405 => "Method Not Allowed", 409 => "Conflict", _ => "Unavailable" };
    write!(stream, "HTTP/1.1 {code} {name}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n{}\r\n", body.len(), permission(origin))?;
    stream.write_all(body)?;
    stream.flush()
}

fn show(address: &str) {
    // Chrome or Chromium first: tuning the radio over CAT works only there.
    for name in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "xdg-open"] {
        if Command::new(name).arg(address).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().is_ok() { return; }
    }
}

fn main() -> ExitCode {
    let (mut port, mut open, mut list, mut allowed) = (PORT, true, false, vec![HOME.to_string()]);
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        match word.as_str() {
            "--no-open" => open = false,
            "--list" => list = true,
            "--port" => match words.next().and_then(|p| p.parse().ok()) { Some(p) => port = p, None => { eprintln!("--port needs a number"); return ExitCode::FAILURE; } },
            "--allow" => match words.next() { Some(site) => allowed.push(site.trim_end_matches('/').to_string()), None => { eprintln!("--allow needs a site, such as https://example.org"); return ExitCode::FAILURE; } },
            _ => { println!("hf-postcard [--no-open] [--list] [--port 8770] [--allow https://example.org]"); return ExitCode::from(u8::from(word != "--help")); }
        }
    }
    let found = sound::inputs();
    println!("{}", if found.is_empty() { "No sound inputs were found. Is the radio plugged in and on, and alsa-utils installed?" } else { "Sound inputs:" });
    for input in &found {
        let held = sound::holders(input);
        println!("  {}{}", input.name, if held.is_empty() { String::new() } else { format!(", in use by {}", held.join(", ")) });
    }
    if list { return ExitCode::SUCCESS; }
    let Some(listener) = (port..port.saturating_add(8)).find_map(|p| TcpListener::bind(("127.0.0.1", p)).ok()) else {
        eprintln!("No free port from {port} on. Give another with --port.");
        return ExitCode::FAILURE;
    };
    let port = listener.local_addr().map_or(port, |a| a.port());
    let address = format!("http://localhost:{port}/");
    println!("\nPostcard is at {address}\nPress Ctrl+C to stop it.");
    if open { show(&address); }
    let program = Arc::new(Program { port, allowed, sender: send::Sender::new() });
    for stream in listener.incoming().flatten() {
        let program = program.clone();
        // An error here is a page that went away.
        std::thread::spawn(move || { let _ = program.serve(stream); });
    }
    ExitCode::SUCCESS
}
