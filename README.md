# HF Postcard

Receive and send SSTV pictures over HF, in the browser: **https://mashu.github.io/hf-postcard/**

It knows 19 modes by their code, joins a picture part-way, removes slant and mistuning, cleans noise, and mends what is left with a small neural network. The untouched picture is always kept beside the mended one. The decoder is Rust, compiled to WebAssembly.

## Radio

Browsers often can't reach a radio's USB sound card, and never its PTT. The program `hf-postcard` (Linux, needs `alsa-utils`) does both for the page:

```
./build.sh && ./target/release/hf-postcard
```

It opens the page by itself; the hosted page can also use it (choose the radio input, then *Use hf-postcard*).

*Record* saves what is heard as a WAV file, from the radio, a browser tab or a KiwiSDR, with or without a picture in it; for an hour at most. *File* opens a sound file.

Sending needs CAT (Chrome or Edge), so that the frequency is known, and is only possible within 3 kHz of the IARU Region 1 image frequencies. The radio is keyed by RTS, which drops if the program stops. On a Yaesu FTX-1: *RADIO SETTING → MODE SSB → RPTT SELECT: RTS*, on the Standard port.

**Transmit at your own risk.** No liability is accepted for damage.

## Received cards

Each card is kept in the browser together with the sound it was made from, as FLAC (about 1 MB a minute, 11 to 16 kHz, nothing lost in it that the receiver uses). Open a card to:

- play the sound, or save it with *Save FLAC*;
- *Decode again*, in another mode or with another network. The new card is put beside the old one, so that they can be compared;
- delete it. *Undo* brings it back for ten seconds.

A saved FLAC dropped on the page is decoded again too, now or with a later version. It holds the time and the frequency it was heard at.

### Which picture

Each card is shown in up to four stages:

| Stage | Made from | Good for |
|---|---|---|
| *As received* | the sound, dot by dot | judging the reception |
| *Cleaned* | the received picture, by calculation | checking callsigns: nothing in it is invented |
| *Mended* | the sound, by the network | looking at and saving; shown first |
| *Enhanced* | the mended picture, by a second network | looks only, never callsigns |

*Mended* is there for Scottie, Martin and similar modes. *Enhanced* comes some seconds after the card has ended, and only with a network file that holds the second network too, as the one built in does.

### Which network

*Network*, under *Mode*, says which one makes the mended picture for all that is received from then on. The page has one built in; *Add a network file…* takes others, such as those from the training below, and keeps them in the browser.

No network has to be used. *U-Net only* leaves out the second one, and with it *Enhanced*; *none, cleaned only* leaves out both, and cards are then shown as received and cleaned. The page remembers the choice. A card received that way can still be mended later, with *Decode again*.

To choose between several, go by the score at the end of the training log, the higher the better: line *all*, column *network*. Then try them on your own reception: open a card, press *Decode again* once with each, and compare the lettering.

## Network

The network decodes from the sound: it is given how strong 24 tones were at every dot of every colour, not a finished picture. There are two kinds, a U-Net and a Conformer laid over the picture. To train them on an NVIDIA card, on Linux:

```
./train.sh unet
./train.sh conformer
```

Each takes 4 hours, and half an hour more the first time; `./train.sh both` does one after the other. The logs are `data/unet.log` and `data/conformer.log`, and end with a comparison of all networks there are.

The script fetches 5000 photographs (COCO 2017, 0.8 GB), puts callsigns and lettering on them, sends them over simulated HF paths (fading, echoes that shift parts of lines, noise, static crashes, Morse, other stations, a pumping AGC, uneven clocks, sound lost or played twice), receives them with Postcard's own receiver, and trains while new cards replace old ones. Started again, it goes on from the best so far. `HOURS=8 ./train.sh unet` trains for longer.

A network is given the sound and the card both cleaned and as received, and corrects the cleaned one. `START=received ./train.sh unet` trains one that corrects the card as received, and writes `data/unet-received.net` and `.log`; the U-Net in `data/unet.net` stays as it is. Give both the same hours, and compare them at the end of the log.

The graphics card trains, through CUDA; only NVIDIA's driver is needed for that, no toolkit. The processor makes the cards: until the log says "training" it is fully busy and the graphics card idle, and from then on it is only partly busy.

It learns your own band's noise from recordings without a picture on them, as WAV files in a folder: `NOISE=~/band ./train.sh unet`. *Record* in the page makes such files: listen on USB about 14.230 MHz while nobody sends a picture, some minutes at a time. The rest is explained in [train.sh](train.sh).

A network can be tried in the page at any time, also while it is still being trained: *Network → Add a network file…*, and choose `data/unet.net`. To build one into the page instead, best the one from [below](#enhanced-pictures) that holds both networks:

```
cp data/flow.net models/postcard.net
./build.sh
```

The file in `models/`, which the page uses, holds a U-Net trained this way for four hours on an RTX A6000, and what `./train.sh flow` made of it in four more. On 108 cards it never learned from its mended picture comes to 25.04 dB, where the cleaned one has 22.83. The page also still takes networks of the kind from before, which only mend the cleaned picture.

### Enhanced pictures

The network's picture is its best guess, and where little was heard that is soft. A second network can go on from there to a picture that looks like a photograph ([posterior-mean rectified flow](https://arxiv.org/abs/2410.00418)). Once the networks above are trained:

```
./train.sh flow
```

It takes the best of them, trains a copy of it a little further, and then the second network behind it. `data/flow.net` holds both. It gives the page the view *Enhanced*; the mended picture stays the one shown first.

**What the enhanced view adds is likely, not heard.** It is for looking at: read callsigns from the other views. How far it may go depends on how well each dot was heard, so that little changes where the sound was clear.

## Licence

GPL-3.0-or-later
