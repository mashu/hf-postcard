#!/bin/sh
# Trains a network that decodes SSTV pictures, on an NVIDIA card. There are two
# kinds, and a command for each; type it and leave it running:
#
#     ./train.sh unet             4 hours, log in data/unet.log
#     ./train.sh conformer        4 hours, log in data/conformer.log
#     ./train.sh both             one after the other, for a night
#
# And then, if wanted, a second network behind the better of the two, which
# redraws its picture to look like a photograph, for the page's view "Enhanced":
#
#     ./train.sh flow             4 hours, log in data/flow.log
#
# Everything needed is fetched and made the first time, which takes about half
# an hour more. The log ends with how good the network has become, beside the
# others there are. Closing the terminal does not stop it, Ctrl-C does; started
# again, it goes on from the best so far.
#
#     HOURS=8 ./train.sh unet     for longer; 0.2 for a trial
#     NOISE=~/band ./train.sh ... half of the cards with the noise of your own band:
#                                 a folder of WAV files (16 bits) without a picture
#                                 on them, USB, about 14.230 MHz, some minutes each,
#                                 as Record in the page makes them
#     MORE=1 ./train.sh ...       40 000 more photographs (6 GB)
#     START=received ./train.sh unet
#                                 a network that corrects the picture as received
#                                 and not the cleaned one, to compare the two:
#                                 data/unet-received.net and .log
#
# What it does: it tries the graphics card with both kinds, fetches photographs,
# sends them over made-up HF paths, receives them with Postcard's own receiver,
# and trains the network on what the sound said. Both kinds get the same cards,
# and while they train new cards take the place of old ones. Your own
# photographs count too: put them in data/photos/train.
#
# Needs Linux (or WSL 2), Rust, a C++ compiler, curl, unzip, the NVIDIA driver
# (525 or later), and 12 GB on the disk, an SSD if possible. The CUDA toolkit is
# not needed, and an old one does no harm.
set -eu
cd "$(dirname "$0")"
kind=${1:-}
case $kind in unet | conformer | both | flow) ;; *) sed -n '2,29s/^# \{0,1\}//p' train.sh; exit 1 ;; esac
export START="${START:-cleaned}"
case $START in cleaned | received) ;; *) echo "START=$START: cleaned or received was expected"; exit 1 ;; esac
name=$kind
[ "$START" = cleaned ] || [ "$kind" = flow ] || name=$kind-received
trap '' HUP
if [ "$kind" = both ]; then
    ./train.sh unet || true
    exec ./train.sh conformer
fi
if [ -z "${LOGGED:-}" ]; then
    mkdir -p data
    LOGGED=1 ./train.sh "$kind" 2>&1 | tee -a "data/$name.log"
    exit
fi

HOURS=${HOURS:-4} CARDS=${CARDS:-2000} HELD=${HELD:-120} DEVICE=${DEVICE:-cuda} BATCH=${BATCH:-8 4} NOISE=${NOISE:-} MORE=${MORE:-}
NET=data/$name.net KINDS="unet conformer unet-received conformer-received"
say() { echo "$(date '+%F %H:%M')  $*"; }
fail() { say "STOPPED: $*"; exit 1; }
say "$name, for $HOURS hours"
[ "$kind" != flow ] || ls data | grep -qE '^(unet|conformer)(-received)?\.net$' || fail "the flow goes on from a trained network, and there is none yet: ./train.sh both"

# What would go wrong is to go wrong now, while someone is looking.
[ -d "$HOME/.cargo/bin" ] && PATH=$PATH:$HOME/.cargo/bin
if [ -d /usr/local/cuda/bin ]; then PATH=$PATH:/usr/local/cuda/bin; export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/cuda/lib64"; fi
for tool in cc c++ curl unzip flock; do command -v $tool > /dev/null || fail "$tool is missing: sudo apt install build-essential curl unzip util-linux"; done
command -v cargo > /dev/null || fail "Rust is missing: curl https://sh.rustup.rs -sSf | sh -s -- -y"
[ -z "$NOISE" ] || [ -d "$NOISE" ] || fail "$NOISE is not a folder"
case $DEVICE in cuda*)
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || fail "no NVIDIA card or no driver for it here (DEVICE=wgpu takes any other card)"
    # What the driver can do counts, not which toolkit is installed: left alone,
    # the build goes by nvcc, and fails if that is an old one.
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | cut -d. -f1)
    [ "$driver" -ge 525 ] || fail "the NVIDIA driver is $driver, and 525 or later is needed"
    if [ "$driver" -ge 570 ]; then export CUDARC_CUDA_VERSION=12080; else export CUDARC_CUDA_VERSION=12000; fi ;;
esac

need=$((CARDS * 3 / 1024 + 6 + ${MORE:+13} + 0 - $(du -sk data | cut -f1) / 1048576)) free=$(($(df -Pk data | awk 'NR == 2 { print $4 }') / 1048576))
[ "$free" -ge "$need" ] || fail "$need GB of free disk are needed, $free are there; CARDS=1000 needs 3 less"

# If both kinds are started at once, one gets everything ready and the other waits.
exec 9> data/lock
flock -n 9 || { say "waiting for the other one to get everything ready"; flock 9; }

# NVIDIA's sines and logarithms, the one thing of the toolkit that is needed.
case $DEVICE in cuda*)
    math=data/cuda/nvvm/libdevice/libdevice.10.bc
    if [ ! -f $math ]; then
        say "fetching NVIDIA's mathematical functions"
        mkdir -p data/cuda/nvvm/libdevice
        curl -fsSL --retry 5 -o data/cuda/nvcc.zip https://files.pythonhosted.org/packages/25/48/b54a06168a2190572a312bfe4ce443687773eb61367ced31e064953dd2f7/nvidia_cuda_nvcc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl || fail "they could not be fetched"
        echo "5d6a0d32fdc7ea39917c20065614ae93add6f577d840233237ff08e9a38f58f0  data/cuda/nvcc.zip" | sha256sum -c --quiet || fail "what came is not what was asked for"
        unzip -qoj data/cuda/nvcc.zip 'nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc' -d data/cuda/nvvm/libdevice
        rm data/cuda/nvcc.zip
    fi
    export CUDA_PATH="$PWD/data/cuda" ;;
esac

# For this machine's own processor: the receiver is then half as fast again.
# Without link-time optimization: that is for what is released, and takes long.
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
train=
most="--most 5"
[ "$DEVICE" != cpu ] || most=
[ "$kind" != flow ] || most="$most --flow yes"
for device in $DEVICE; do
    say "building for $device (takes some minutes the first time)"
    target=${TARGET:-target/train}-$device
    CARGO_TARGET_DIR=$target cargo build -q --release --locked -p postcard-train --features "${device#cpu}" 9>&- || continue
    for batch in $BATCH; do
        say "trying $device with $batch pieces at a time"
        if timeout 900 "$target/release/postcard-train" try --device "$device" --batch "$batch" $most 9>&-; then train=$target/release/postcard-train; break 2; fi
    done
done
[ -n "$train" ] || fail "the networks can't be trained on this card: the reason is above"
say "the graphics card works. From here on it can be left alone."

# Photographs: COCO 2017, 640 by 480. The last 200 are only ever used to judge.
fetch() { # name, where to
    [ ! -f "data/$1.done" ] || return 0
    mkdir -p data/photos "$2"
    say "fetching the photographs of COCO $1"
    for try in 1 2 3 4 5; do
        curl -fsSL --retry 5 -C - -o "data/$1.zip" "https://s3.amazonaws.com/images.cocodataset.org/zips/$1.zip" && break
        [ "$try" -lt 5 ] || fail "the photographs could not be fetched"
        sleep 60
    done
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

# The sort of damage that the cards have. Those of an older sort make way for
# new ones, and networks that learned from them are set aside.
sort=2
if [ "$(cat data/sort 2> /dev/null)" != $sort ]; then
    rm -f data/train/*.card data/val/*.card
    for net in $KINDS flow; do [ ! -f "data/$net.net" ] || mv "data/$net.net" "data/$net.net.before"; done
    echo $sort > data/sort
fi
say "making the cards. The processor does that; the graphics card is idle until \"training\""
rm -f data/train/*.new data/val/*.new
"$train" cards --photos data/photos/val --out data/val --count "$HELD" --seed 99 ${NOISE:+--noise "$NOISE"} 9>&-
"$train" cards --photos data/photos/train --out data/train --count "$CARDS" ${NOISE:+--noise "$NOISE"} 9>&-
exec 9>&-
# New ones for old, one a second, while the network trains.
nice -n 10 "$train" cards --photos data/photos/train --out data/train --count "$CARDS" --renew yes ${NOISE:+--noise "$NOISE"} > "data/$name-cards.log" 2>&1 &
maker=$!
trap 'kill $maker ${watcher:-} 2> /dev/null || true' EXIT
trap 'exit 1' INT TERM

# Goes on from the best so far, if there is one; also if it should break off.
say "training"
case $DEVICE in cuda*)
    # Not at a multiple of five minutes: that is when the held-out cards are looked at, which is work for the processor.
    (sleep 200 > /dev/null 2>&1; say "the graphics card is $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -lms 500 2> /dev/null | head -n 20 | awk -F, 'NR == 1 { m = $2 } { s += $1 } END { printf "%d%% busy, with%s in use", s / NR, m }')") &
    watcher=$! ;;
esac
now=$(date +%s)
end=$(awk "BEGIN { print int($now + 3600 * $HOURS) }")
learn() { # until when, the file to write and to go on from, and what postcard-train is to do
    stop=$1 file=$2; shift 2
    for again in 1 2 3; do
        from=
        [ ! -f "$file" ] || from="--from $file"
        "$train" "$@" --out "$file" $from --data data/train --val data/val --steps 100000000 --minutes "$(awk "BEGIN { print ($stop - $(date +%s)) / 60 }")" --batch "$batch" --device "$device" && return
        say "the training broke off"
        [ "$(date +%s)" -lt "$stop" ] || return 0
    done
}
if [ "$kind" != flow ]; then
    learn "$end" "$NET" train --net "$kind" --start "$START"
else
    # The best there is, and which one that was the last time.
    better() { for net in $KINDS; do [ ! -f data/$net.net ] || echo "$("$train" score --net data/$net.net --val data/val | awk '$1 == "all" { print $5 }') $net"; done | sort -rn | head -n 1 | cut -d' ' -f2; }
    best=$(better)
    [ -n "$best" ] || fail "none of the networks could be read"
    say "the flow goes on from data/$best.net"
    this="$best $(cksum < "data/$best.net")"
    if [ "$(cat data/flow.from 2> /dev/null)" != "$this" ]; then
        # What is best by the squared error is the mean of all pictures that the sound allows: there the flow begins.
        say "first a quarter of the time for that network, by the squared error"
        rm -f data/flow.from
        cp "data/$best.net" data/mean.net
        learn $((now + (end - now) / 4)) data/mean.net train --loss square --rate 0.0002 --net "${best%-received}"
        echo "$this" > data/flow.from
        say "and now the flow"
    fi
    learn "$end" "$NET" flow --net data/mean.net
fi
kill $maker 2> /dev/null || true

echo
say "RESULTS, $device, $batch pieces at a time"
for net in models/postcard $(printf 'data/%s ' $KINDS flow); do
    net=$net.net
    [ -f "$net" ] || continue
    echo; echo "$net:"
    "$train" score --net "$net" --val data/val
done
echo
echo "To use this one, choose $NET in the page: Network, Add a network file."
echo "To build it in instead: cp $NET models/postcard.net && ./build.sh"
