#!/bin/sh
# Builds everything: the site in site/, and the program that serves it here,
# target/release/hf-postcard, which has the site inside it.
#
#     ./build.sh           both
#     ./build.sh --site    the site only, as the GitHub workflow does
#
# Needs Rust. What Rust needs to build for a browser is added the first time.
# This is the page, not the training: for that there is ./train.sh.
set -eu
cd "$(dirname "$0")"
[ -d "$HOME/.cargo/bin" ] && PATH=$PATH:$HOME/.cargo/bin
command -v cargo > /dev/null || { echo "Rust is missing: curl https://sh.rustup.rs -sSf | sh -s -- -y" >&2; exit 1; }
web=wasm32-unknown-unknown
browser() { [ -d "$(rustc --print sysroot)/lib/rustlib/$web" ]; }
browser || ! command -v rustup > /dev/null || rustup target add $web
browser || { echo "This Rust ($(command -v rustc)) can't build for a browser. Install Rust with rustup: curl https://sh.rustup.rs -sSf | sh -s -- -y" >&2; exit 1; }
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --locked -p postcard-web --target $web
rm -rf site && mkdir site
cp web/index.html web/style.css web/app.js web/worker.js site/
cp target/$web/release/postcard_web.wasm site/postcard.wasm
[ ! -f models/postcard.net ] || cp models/postcard.net site/
[ "${1:-}" = "--site" ] || cargo build --release --locked -p hf-postcard
