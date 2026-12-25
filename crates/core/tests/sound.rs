//! The sound a card is kept with: exact, small enough, and the same card again when decoded.

use postcard_core::{Air, Card, Event, Receiver, Tape, flac, modes::by_id, transmit};

fn noise(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 33) as f64 + 0.5) / f64::from(1u32 << 30) - 1.0
}
fn unpacked(file: &[u8]) -> (u32, Vec<i16>) {
    let mut reader = claxon::FlacReader::new(file).expect("not a FLAC file");
    let info = reader.streaminfo();
    assert_eq!((info.channels, info.bits_per_sample), (1, 16));
    let samples: Vec<i16> = reader.samples().map(|v| v.expect("a damaged frame") as i16).collect();
    assert_eq!(info.samples.unwrap_or(0), samples.len() as u64); // nought is "not known"
    (info.sample_rate, samples)
}

#[test]
fn flac_keeps_every_sample() {
    let mut seed = 5;
    let mut loud = |much: f64| (much * noise(&mut seed)) as i16;
    let sounds: Vec<(&str, Vec<i16>)> = vec![
        ("nothing", vec![]),
        ("one sample", vec![-32768]),
        ("a few", (0..40).map(|i| i * 700 - 9000).collect()),
        ("silence", vec![0; 9000]),
        ("steady", vec![-321; 5000]),
        ("the loudest there is", (0..10_000).map(|i| if i / 7 % 2 == 0 { 32767 } else { -32768 }).collect()),
        ("noise", (0..20_011).map(|_| loud(32767.0)).collect()),
        ("faint", (0..8192).map(|_| loud(2.0)).collect()),
        ("a tone", (0..30_000).map(|i| (30_000.0 * (f64::from(i) * 0.9).sin()) as i16).collect()),
        ("a crash in silence", (0..6000).map(|i| if i == 3000 { 32767 } else { 0 }).collect()),
        // Frame numbers of three bytes.
        ("long", (0..4096 * 2100).map(|i| (i % 97) as i16).collect()),
    ];
    for (name, sound) in sounds {
        for rate in [8000, 12_000, 48_000] {
            let (told, back) = unpacked(&flac::encode(&sound, rate));
            assert_eq!(told, rate, "{name}");
            assert!(back == sound, "{name} came back changed");
        }
    }
}

fn receive(audio: &[f32], rate: f64) -> Vec<(Card, Vec<i16>, f64)> {
    let (mut receiver, mut tape, mut cards) = (Receiver::new(), Tape::default(), Vec::new());
    for piece in audio.chunks(2048) {
        tape.push(piece, rate);
        receiver.push(piece, rate);
        for event in receiver.events() {
            if let Event::End(Some(card)) = event {
                let sound = tape.last(card.ago);
                cards.push((*card, sound, tape.rate()));
            }
        }
    }
    cards
}
/// Mean difference of two pictures, of 255.
fn apart(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| f64::from(a.abs_diff(b))).sum::<f64>() / a.len() as f64
}

/// Received at the rates sound cards have, kept, and received again from what was kept.
#[test]
fn a_card_can_be_decoded_again() {
    let mode = by_id("R36").expect("a mode");
    let (w, h) = (mode.width, mode.height);
    let picture: Vec<u8> = (0..w * h).flat_map(|i| [(i % w * 255 / w) as u8, (i / w * 255 / h) as u8, if i / 40 % 2 == 0 { 60 } else { 180 }, 255]).collect();
    std::thread::scope(|s| {
        for (rate, kept) in [(12_000.0, 12_000.0), (44_100.0, 11_025.0), (48_000.0, 12_000.0)] {
            let picture = &picture;
            s.spawn(move || {
                let sent = transmit(mode, picture, Air { rate, offset: 40.0, ppm: 90.0, phase: 0.0 });
                let mut seed = 9;
                let quiet = vec![0f32; 4 * rate as usize];
                // After a while of nothing: only the card's own part is kept.
                let audio: Vec<f32> = quiet.iter().chain(&sent).chain(&quiet[..rate as usize]).map(|v| 0.2 * v + 0.02 * noise(&mut seed) as f32).collect();
                let [(card, sound, at)] = &receive(&audio, rate)[..] else { panic!("not one card at {rate}") };
                assert_eq!(*at, kept);
                assert!(card.complete);
                let (seconds, whole) = (sound.len() as f64 / at, mode.seconds() + 0.91);
                assert!((whole + 0.3..whole + 1.0).contains(&seconds), "{seconds} s kept of a card of {whole}");

                let (told, back) = unpacked(&flac::encode(sound, *at as u32));
                assert!(back == *sound);
                let again: Vec<f32> = back.iter().map(|&v| f32::from(v) / 32768.0).chain(vec![0.0; (at / 4.0) as usize]).collect();
                let [(second, ..)] = &receive(&again, f64::from(told))[..] else { panic!("not one card again at {rate}") };
                assert!(second.complete && !second.joined);
                assert!((second.offset - card.offset).abs() < 1.0);
                let change = apart(&card.cleaned, &second.cleaned);
                assert!(change < 1.5, "the card changed by {change} at {rate}");
            });
        }
    });
}
