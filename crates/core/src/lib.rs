//! SSTV over HF: a receiver that finds, straightens and cleans pictures, a
//! transmitter, and a small neural network that mends what the path spoiled.
//!
//! No dependencies and no input or output of its own: a browser (as
//! WebAssembly), a desktop program and the trainer all use it as it is.

mod baseband;
pub mod clean;
pub mod flac;
pub mod hear;
pub mod mend;
pub mod modes;
mod picture;
pub mod receive;
pub mod send;
pub mod tape;

pub use mend::{Evidence, Mender};
pub use modes::{MODES, Mode};
pub use receive::{Card, Event, Receiver};
pub use send::{Air, transmit};
pub use tape::Tape;
