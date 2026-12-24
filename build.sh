#!/bin/sh
# Builds everything: the site in site/, and the program that serves it here,
# target/release/hf-postcard, which has the site inside it.
#
#     ./build.sh           both
#     ./build.sh --site    the site only, as the GitHub workflow does
#
# Needs Rust, and once: rustup target add wasm32-unknown-unknown
set -eu
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --locked -p postcard-web --target wasm32-unknown-unknown
rm -rf site && mkdir site
cp web/index.html web/style.css web/app.js web/worker.js site/
cp target/wasm32-unknown-unknown/release/postcard_web.wasm site/postcard.wasm
[ ! -f models/postcard.net ] || cp models/postcard.net site/
[ "${1:-}" = "--site" ] || cargo build --release --locked -p hf-postcard
