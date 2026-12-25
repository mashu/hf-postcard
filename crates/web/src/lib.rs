//! The core, for a browser. No bindings generator: a handful of functions
//! that pass numbers, and memory that both sides read (web/worker.js).
//!
//! The page asks `next` for what has happened until it says nought; `number`
//! and `data` then tell of the event last returned.

use std::cell::RefCell;

use postcard_core::{Air, Event, MODES, Mender, Mode, Receiver, Tape, flac, transmit};

#[derive(Default)]
struct Told {
    numbers: Vec<f64>,
    data: Vec<Vec<u8>>,
}

struct State {
    receiver: Receiver,
    tape: Tape,
    /// What has happened, each card with its sound as FLAC.
    waiting: std::collections::VecDeque<(Event, Vec<u8>)>,
    mender: Option<Mender>,
    told: Told,
    input: Vec<u8>,
}

impl State {
    /// A card's sound is taken off the tape while it is still there.
    fn gather(&mut self) {
        for event in self.receiver.events() {
            let sound = if let Event::End(Some(card)) = &event { flac::encode(&self.tape.last(card.ago), self.tape.rate() as u32) } else { Vec::new() };
            self.waiting.push_back((event, sound));
        }
    }
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        receiver: Receiver::new(), tape: Tape::default(), waiting: Default::default(), mender: None, told: Told::default(),
        input: Vec::new(),
    });
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(f)
}
fn place(mode: &Mode) -> f64 {
    MODES.iter().position(|m| m.id == mode.id).map_or(-1.0, |i| i as f64)
}
fn yes(b: bool) -> f64 {
    f64::from(u8::from(b))
}

/// Room for `len` bytes that the page is about to hand over.
#[unsafe(no_mangle)]
pub extern "C" fn input(len: usize) -> *mut u8 {
    with(|s| {
        s.input.clear();
        s.input.resize(len, 0);
        s.input.as_mut_ptr()
    })
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// The audio in `input`, 32-bit floats.
#[unsafe(no_mangle)]
pub extern "C" fn push(rate: f64) {
    with(|s| {
        let audio = floats(&s.input);
        s.tape.push(&audio, rate);
        s.receiver.push(&audio, rate);
    });
}
/// The network in `input`; nought if it is not one.
#[unsafe(no_mangle)]
pub extern "C" fn network() -> u32 {
    with(|s| {
        s.mender = Mender::from_bytes(&s.input);
        u32::from(s.mender.is_some())
    })
}
/// Receive in this mode; by the header if it is not the place of one.
#[unsafe(no_mangle)]
pub extern "C" fn choose(mode: i32) {
    let id = usize::try_from(mode).ok().and_then(|i| MODES.get(i)).map_or("", |m| m.id);
    with(|s| s.receiver.choose(id));
}
#[unsafe(no_mangle)]
pub extern "C" fn start() -> u32 {
    with(|s| u32::from(s.receiver.start()))
}
#[unsafe(no_mangle)]
pub extern "C" fn finish() {
    with(|s| s.receiver.finish());
}
#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    with(|s| {
        s.receiver.reset();
        s.gather();
        s.tape.clear();
    });
}

/// The next thing that happened: 1 a header, 2 a beginning, 3 rows, 4 what is
/// known, 5 an end, 6 the band; nought if nothing has.
#[unsafe(no_mangle)]
pub extern "C" fn next() -> u32 {
    with(|s| {
        s.gather();
        let Some((event, sound)) = s.waiting.pop_front() else { return 0 };
        let (kind, numbers, data) = match event {
            Event::Vis { code, mode } => (1, vec![code.into(), mode.map_or(-1.0, place)], vec![]),
            Event::Begin { mode, joined, offset } => (2, vec![place(mode), yes(joined), offset], vec![]),
            Event::Rows { y, rows, data } => (3, vec![y as f64, rows as f64], vec![data]),
            Event::Sync { line, lines, offset, ppm, snr, left } => (4, vec![line as f64, lines as f64, offset, ppm, snr, left], vec![]),
            Event::End(None) => (5, vec![0.0], vec![]),
            Event::End(Some(card)) => {
                let card = *card;
                let (w, h) = (card.mode.width, card.mode.height);
                // The network has learned from cards of this width.
                let mended = s.mender.as_ref().zip(card.evidence.as_ref()).filter(|_| w == 320).map(|(net, evidence)| {
                    let mut out = net.mend(&card.cleaned, &card.received, evidence, w, h);
                    out[4 * w * card.rows..].chunks_exact_mut(4).for_each(|dot| dot[..3].fill(0));
                    out
                });
                let numbers = vec![1.0, place(card.mode), card.rows as f64, yes(card.complete), yes(card.joined), card.offset];
                (5, numbers, vec![card.received, card.cleaned, sound, mended.unwrap_or_default()])
            }
            Event::Band { column, level } => (6, vec![level], vec![column]),
        };
        s.told = Told { numbers, data };
        kind
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn number(i: usize) -> f64 {
    with(|s| s.told.numbers.get(i).copied().unwrap_or(f64::NAN))
}
#[unsafe(no_mangle)]
pub extern "C" fn data(i: usize) -> *const u8 {
    with(|s| s.told.data.get(i).map_or(std::ptr::null(), Vec::as_ptr))
}
#[unsafe(no_mangle)]
pub extern "C" fn data_len(i: usize) -> usize {
    with(|s| s.told.data.get(i).map_or(0, Vec::len))
}

/// The modes, as JSON in `data(0)`.
#[unsafe(no_mangle)]
pub extern "C" fn modes() {
    let list: Vec<String> = MODES.iter()
        .map(|m| format!("{{\"id\":{:?},\"name\":{:?},\"vis\":{},\"w\":{},\"h\":{},\"seconds\":{}}}", m.id, m.name, m.vis, m.width, m.height, m.seconds()))
        .collect();
    with(|s| s.told = Told { numbers: vec![], data: vec![format!("[{}]", list.join(",")).into_bytes()] });
}
/// The RGBA picture in `input` as audio, 32-bit floats in `data(0)`.
#[unsafe(no_mangle)]
pub extern "C" fn sing(mode: usize, rate: f64, offset: f64, ppm: f64) {
    with(|s| {
        let audio = match MODES.get(mode) {
            Some(m) if s.input.len() == 4 * m.width * m.height => transmit(m, &s.input, Air { rate, offset, ppm, phase: 0.0 }),
            _ => Vec::new(),
        };
        s.told = Told { numbers: vec![], data: vec![audio.iter().flat_map(|v| v.to_le_bytes()).collect()] };
    });
}
