#!/bin/sh
# Trains the network that decodes SSTV pictures, on an NVIDIA card:
#
#     ./train.sh                  all of it; stop with Ctrl-C, start again to go on
#     HOURS=12 ./train.sh         for longer (4 hours if nothing is said; 0.2 for a trial)
#     SMALL=1 ./train.sh          start from the network in models/, which is smaller:
#                                 good sooner, a larger one trained for long is better
#     NOISE=~/band ./train.sh     half of the cards with the noise of your own band
#     MORE=1 ./train.sh           40 000 more photographs (6 GB)
#     DEVICE=wgpu ./train.sh      any other graphics card (cpu works too, but takes days)
#
# It fetches photographs, sends them over made-up HF paths, receives them with
# Postcard's own receiver, and trains the network on what the sound said. New
# cards take the place of old ones all the while. Your own photographs count
# too: put them in data/photos/train.
#
# NOISE is a folder of WAV files (16 bits) of a band without a picture on it,
# recorded as you would receive one: USB, at about 14.230 MHz, some minutes each.
#
# Needs Rust, curl, unzip, the NVIDIA driver with the CUDA 12 toolkit on the
# PATH, and room on the disk, an SSD if possible: cards are read all the time,
# and take 7.6 MB each, 31 GB for the 4000 kept. CARDS=1500 ./train.sh needs 12.
set -eu
cd "$(dirname "$0")"
HOURS=${HOURS:-4} CARDS=${CARDS:-4000} FIRST=${FIRST:-600} BATCH=${BATCH:-16} DEVICE=${DEVICE:-cuda} NOISE=${NOISE:-} MORE=${MORE:-} SMALL=${SMALL:-}
NET=data/postcard.net
if [ "$DEVICE" = cuda ]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no NVIDIA card or driver here; DEVICE=wgpu uses any other" >&2; exit 1; }
    command -v nvcc > /dev/null || echo "nvcc is not on the PATH: if the build or the training fails, install the CUDA 12 toolkit" >&2
fi
[ -z "$NOISE" ] || [ -d "$NOISE" ] || { echo "$NOISE is not a folder" >&2; exit 1; }

# Photographs: COCO 2017, 640 by 480. The last 200 are only ever used to judge.
fetch() { # name, where to
    [ ! -f "data/$1.done" ] || return 0
    mkdir -p data/photos "$2"
    echo "fetching the photographs of COCO $1"
    curl -fL --retry 5 -C - -o "data/$1.zip" "https://s3.amazonaws.com/images.cocodataset.org/zips/$1.zip"
    unzip -qoj "data/$1.zip" -d "$2"
    rm "data/$1.zip"
    touch "data/$1.done"
}
fetch val2017 data/photos/train
if [ ! -d data/photos/val ]; then
    mkdir -p data/photos/new
    ls data/photos/train | grep -E '^[0-9]{12}\.jpg$' | tail -n 200 | while read -r f; do mv "data/photos/train/$f" data/photos/new/; done
    mv data/photos/new data/photos/val
fi
[ -z "$MORE" ] || fetch test2017 data/photos/train/more

# For this machine's own processor: the receiver is then half as fast again.
# Without link-time optimization: that is for what is released, and takes long.
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target/train}"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --locked -p postcard-train --features "${DEVICE#cpu}"
train=$CARGO_TARGET_DIR/release/postcard-train

$train cards --photos data/photos/val --out data/val --count 120 --seed 99 ${NOISE:+--noise "$NOISE"}
$train cards --photos data/photos/train --out data/train --count "$FIRST" ${NOISE:+--noise "$NOISE"}
# The rest, and new ones for old, while the network trains.
nice -n 10 $train cards --photos data/photos/train --out data/train --count "$CARDS" --renew yes ${NOISE:+--noise "$NOISE"} > data/cards.log 2>&1 &
maker=$!
trap 'kill $maker 2> /dev/null || true' EXIT
trap 'exit 1' INT TERM

# Goes on from the best so far, if there is one.
from=
[ -z "$SMALL" ] || from="--from models/postcard.net"
[ ! -f "$NET" ] || from="--from $NET"
$train train --data data/train --val data/val --out "$NET" $from --steps 100000000 --minutes "$(awk "BEGIN { print 60 * $HOURS }")" --batch "$BATCH" --device "$DEVICE"

[ -f "$NET" ] || { echo "nothing better than what it started from yet, so nothing was kept: give it more HOURS" >&2; exit 1; }
echo; echo "the network now in models/:"
$train score --net models/postcard.net --val data/val
echo; echo "the one just trained:"
$train score --net "$NET" --val data/val
echo; echo "If it is better: cp $NET models/postcard.net && ./build.sh"
