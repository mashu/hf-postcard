//! Decodes raw audio: `decode AUDIO.f32 RATE OUT [NET]` writes OUT-0-received.rgba and so on.
use postcard_core::{Event, Mender, Receiver};
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let audio: Vec<f32> = std::fs::read(&args[0]).expect("audio").chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let rate: f64 = args[1].parse().expect("a rate");
    let net = args.get(3).map(|p| Mender::from_bytes(&std::fs::read(p).expect("a network")).expect("a network of Postcard's"));
    let (mut receiver, mut n, began) = (Receiver::new(), 0, std::time::Instant::now());
    let mut last = String::new();
    let mut hear = |event: Event| match event {
        Event::Vis { code, mode } => println!("header {code} {:?}", mode.map(|m| m.name)),
        Event::Begin { mode, joined, offset } => println!("begin {} joined {joined} offset {offset:.1}", mode.name),
        Event::Sync { ppm, snr, .. } => last = format!("ppm {ppm:.0} snr {snr:.1}"),
        Event::End(Some(card)) => {
            println!("end {} rows {} complete {} offset {:.1} {last}", card.mode.name, card.rows, card.complete, card.offset);
            let mended = net.as_ref().zip(card.evidence.as_ref()).map(|(net, evidence)| net.mend(&card.cleaned, &card.received, evidence, card.mode.width, card.mode.height));
            for (name, picture) in [("received", Some(&card.received)), ("cleaned", Some(&card.cleaned)), ("mended", mended.as_ref())] {
                if let Some(picture) = picture {
                    std::fs::write(format!("{}-{n}-{name}.rgba", args[2]), picture).expect("written");
                }
            }
            n += 1;
        }
        Event::End(None) => println!("end, no picture"),
        _ => {}
    };
    for piece in audio.chunks(2048) {
        receiver.push(piece, rate);
        receiver.events().for_each(&mut hear);
    }
    receiver.finish();
    receiver.events().for_each(&mut hear);
    println!("{:.1} s for {:.0} s of audio", began.elapsed().as_secs_f64(), audio.len() as f64 / rate);
}
