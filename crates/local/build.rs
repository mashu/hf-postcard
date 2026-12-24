//! Takes in the built page, if there is one: `./build.sh` makes it.
use std::path::Path;
fn main() {
    let site = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../site");
    println!("cargo:rerun-if-changed={}", site.display());
    let mut files: Vec<_> = std::fs::read_dir(&site).map(|d| d.flatten().map(|f| f.path()).filter(|p| p.is_file()).collect()).unwrap_or_default();
    files.sort();
    let list: String = files.iter().map(|p| {
        println!("cargo:rerun-if-changed={}", p.display());
        format!("({:?}, include_bytes!({:?})),\n", p.file_name().unwrap_or_default().to_string_lossy(), p.canonicalize().unwrap_or_default())
    }).collect();
    let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    std::fs::write(Path::new(&out).join("site.rs"), format!("pub static SITE: &[(&str, &[u8])] = &[\n{list}];\n")).expect("OUT_DIR can be written to");
}
