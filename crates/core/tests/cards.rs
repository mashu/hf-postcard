//! Pictures sent by the transmitter through made-up trouble, and received.

use postcard_core::{Air, Card, Event, MODES, Mode, Receiver, transmit};

const RATE: f64 = 12_000.0;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f64 + 0.5) / f64::from(1u32 << 31)
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

/// Soft colours, a few hard edges.
fn picture(mode: &Mode) -> Vec<u8> {
    let (w, h) = (mode.width, mode.height);
    (0..w * h).flat_map(|i| {
        let (x, y) = ((i % w) as f64 / w as f64, (i / w) as f64 / h as f64);
        if (0.3..0.7).contains(&x) && (0.4..0.6).contains(&y) { return [235, 235, 60, 255]; }
        if y > 0.8 { return [30, 60, 120, 255]; }
        [60.0 + 150.0 * x, 200.0 - 120.0 * y, 90.0 + 100.0 * (3.0 * x).sin().abs(), 255.0].map(|v| v as u8)
    }).collect()
}
/// With noise, by signal to noise in 2.5 kHz, a second of it before and after.
fn on_air(audio: &[f32], db: f64) -> Vec<f32> {
    let mut rng = Rng(7);
    let noise = (0.5 * 10f64.powf(-db / 10.0) * (RATE / 2.0) / 2500.0).sqrt();
    let quiet = vec![0.0; RATE as usize];
    quiet.iter().chain(audio).chain(&quiet).map(|&v| (0.2 * (f64::from(v) + noise * rng.normal())) as f32).collect()
}
fn receive(audio: &[f32]) -> Vec<Card> {
    let mut receiver = Receiver::new();
    let mut cards = Vec::new();
    for piece in audio.chunks(1500) {
        receiver.push(piece, RATE);
        cards.extend(receiver.events().filter_map(|e| if let Event::End(Some(card)) = e { Some(*card) } else { None }));
    }
    receiver.finish();
    cards.extend(receiver.events().filter_map(|e| if let Event::End(Some(card)) = e { Some(*card) } else { None }));
    cards
}
fn close(a: &[u8], b: &[u8]) -> f64 {
    let e: f64 = a.iter().zip(b).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>() / (0.75 * a.len() as f64);
    10.0 * (65_025.0 / e).log10()
}
fn mode(id: &str) -> &'static Mode {
    MODES.iter().find(|m| m.id == id).expect("a mode")
}

#[test]
fn every_mode_arrives_off_tune_and_with_a_wrong_clock() {
    for mode in MODES.iter() {
        let sent = picture(mode);
        let cards = receive(&on_air(&transmit(mode, &sent, Air { rate: RATE, offset: -85.0, ppm: 180.0, phase: 0.0 }), 15.0));
        assert_eq!(cards.len(), 1, "{}", mode.name);
        let card = &cards[0];
        assert_eq!((card.mode.id, card.rows, card.complete), (mode.id, mode.height, true));
        let (alone, cleaned) = (close(&card.received, &sent), close(&card.cleaned, &sent));
        println!("{:16} {alone:.1} dB received, {cleaned:.1} dB cleaned", mode.name);
        assert!((card.offset + 85.0).abs() < 4.0, "{} off by {}", mode.name, card.offset);
        // Beyond 30 dB no eye tells them apart.
        assert!(alone > 20.0 && (cleaned > 30.0 || cleaned > alone - 0.5), "{}: {alone:.1}, {cleaned:.1}", mode.name);
    }
}

/// How many dots to the right of where it was sent a picture lies.
fn aside(got: &[u8], sent: &[u8], w: usize) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    for (got, sent) in got.chunks_exact(4 * w).zip(sent.chunks_exact(4 * w)) {
        for i in 4 * 8..4 * (w - 8) {
            let rise = (f64::from(sent[i + 4]) - f64::from(sent[i - 4])) / 2.0;
            a -= rise * (f64::from(got[i]) - f64::from(sent[i]));
            b += rise * rise;
        }
    }
    a / b
}

/// Fine waves of three colours, and beside the sync an edge of its own brightness.
fn waves(mode: &Mode, edge: impl Fn(f64) -> f64) -> Vec<u8> {
    (0..mode.width * mode.height).flat_map(|i| {
        let (x, y) = ((i % mode.width) as f64, (i / mode.width) as f64);
        let wave = |long: f64, turn: f64| 128.0 + 70.0 * ((x + 0.3 * y) / long + turn).sin();
        let g = ((x - mode.width as f64 + 24.0) / 12.0).clamp(0.0, 1.0);
        [wave(5.0, 0.0), wave(4.0, 1.0), wave(6.0, 2.0)].map(|v| (v * (1.0 - g) + edge(y / mode.height as f64) * g) as u8).into_iter().chain([255])
    }).collect()
}

/// Whatever stands beside the sync: in some modes a colour runs right up to it.
#[test]
fn pictures_lie_where_they_were_sent() {
    std::thread::scope(|scope| {
        for id in ["M1", "M2", "S1", "S2", "R36", "PD50", "SC120"] {
            scope.spawn(move || {
                let mode = mode(id);
                for edge in [20.0, 235.0] {
                    let sent = waves(mode, |_| edge);
                    let cards = receive(&on_air(&transmit(mode, &sent, Air { rate: RATE, offset: 30.0, ppm: 40.0, phase: 0.0 }), 25.0));
                    let off = aside(&cards[0].received, &sent, mode.width);
                    println!("{id:6} beside {edge:3}: {off:+.2} dots");
                    assert!(off.abs() < 0.15, "{id} lies {off:+.2} dots aside");
                }
            });
        }
    });
}

/// How far the last quarter of a picture lies aside of the first, in dots.
fn tilt(got: &[u8], sent: &[u8], mode: &Mode) -> f64 {
    let quarter = got.len() / 16 / mode.width * 4 * mode.width;
    let last = got.len() - quarter;
    aside(&got[last..], &sent[last..], mode.width) - aside(&got[..quarter], &sent[..quarter], mode.width)
}

/// Neither what is in a picture tilts it, nor an echo that fades in and out of step.
#[test]
fn pictures_stand_upright() {
    let air = Air { rate: RATE, offset: -20.0, ppm: -30.0, phase: 0.0 };
    std::thread::scope(|scope| {
        for id in ["M1", "M2", "S1", "S2", "R36", "PD50"] {
            scope.spawn(move || {
                let mode = mode(id);
                let sent = waves(mode, |y| 20.0 + 215.0 * y);
                let off = tilt(&receive(&on_air(&transmit(mode, &sent, air), 25.0))[0].received, &sent, mode);
                println!("{id:6} dark above, bright below: {off:+.2} dots");
                assert!(off.abs() < 0.3, "{id} is tilted by {off:+.2} dots");
            });
        }
        for (id, turning) in [("S1", 0.04), ("S2", 0.1)] {
            scope.spawn(move || {
                let mode = mode(id);
                let sent = waves(mode, |_| 128.0);
                let (a, b) = (transmit(mode, &sent, air), transmit(mode, &sent, Air { phase: std::f64::consts::FRAC_PI_2, ..air }));
                let two: Vec<f32> = (0..a.len()).map(|i| {
                    let (turn, then) = (i as f64 / RATE * turning, i.saturating_sub(12)); // 1 ms
                    a[i] + 0.7 * (a[then] * turn.cos() as f32 + b[then] * turn.sin() as f32)
                }).collect();
                let off = tilt(&receive(&on_air(&two, 20.0))[0].received, &sent, mode);
                println!("{id:6} with an echo: {off:+.2} dots");
                assert!(off.abs() < 1.0, "{id} is tilted by {off:+.2} dots");
            });
        }
    });
}

#[test]
fn a_card_is_joined_part_way() {
    for id in ["S1", "M2", "R36", "PD120"] {
        let mode = mode(id);
        let audio = transmit(mode, &picture(mode), Air { rate: RATE, offset: 45.0, ppm: 90.0, phase: 0.0 });
        let cards = receive(&on_air(&audio[(20.3 * RATE) as usize..], 10.0));
        assert_eq!(cards.len(), 1, "{id}");
        assert!(cards[0].joined && cards[0].mode.id == id);
        assert!((cards[0].offset - 45.0).abs() < 8.0, "{id} off by {}", cards[0].offset);
        let left = mode.height as f64 * (1.0 - 19.4 / mode.seconds());
        assert!((cards[0].rows as f64 - left).abs() < 0.08 * mode.height as f64, "{id}: {} rows of about {left:.0}", cards[0].rows);
    }
}

#[test]
fn lost_sound_does_not_bend_the_picture() {
    let mode = mode("S1");
    let sent = picture(mode);
    let mut audio = transmit(mode, &sent, Air { rate: RATE, ..Air::default() });
    let at = 2 * audio.len() / 5;
    audio.drain(at..at + 150); // 12.5 ms
    let cards = receive(&on_air(&audio, 15.0));
    let near = close(&cards[0].received, &sent);
    assert!(near > 22.0, "{near:.1} dB");
}

#[test]
fn noise_is_no_card() {
    assert!(receive(&on_air(&vec![0.0; (300.0 * RATE) as usize], 0.0)).is_empty());
}
