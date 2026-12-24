# HF Postcard

Receive and send SSTV pictures over HF, in the browser: **https://mashu.github.io/hf-postcard/**

It knows 19 modes by their code, joins a picture part-way, removes slant and mistuning, cleans noise, and mends what is left with a small neural network. The untouched picture is always kept beside the mended one. The decoder is Rust, compiled to WebAssembly.

## Radio

Browsers often can't reach a radio's USB sound card, and never its PTT. The program `hf-postcard` (Linux, needs `alsa-utils`) does both for the page:

```
./build.sh && ./target/release/hf-postcard
```

It opens the page by itself; the hosted page can also use it (choose the radio input, then *Use hf-postcard*).

Sending needs CAT (Chrome or Edge), so that the frequency is known, and is only possible within 3 kHz of the IARU Region 1 image frequencies. The radio is keyed by RTS, which drops if the program stops. On a Yaesu FTX-1: *RADIO SETTING → MODE SSB → RPTT SELECT: RTS*, on the Standard port.

## Network

```
cargo run --release -p postcard-train -- cards --photos PHOTOS --out data/train --count 5000
cargo run --release -p postcard-train -- cards --photos OTHER_PHOTOS --out data/val --count 100
cargo run --release -p postcard-train --features cuda -- train --data data/train --val data/val --out models/postcard.net
```

The network in `models/` was trained on photographs of the BSDS500 data set.

## Licence

GPL-3.0-or-later
