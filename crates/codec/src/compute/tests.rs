//! The committed kernels were compiled from the codecs' source as it is: the
//! one test that needs both, so it is here and not in `rivet-kernels`.

use std::path::Path;

/// POSIX `cksum`, which `device/sources.sh` of `rivet-kernels` records.
fn cksum(data: &[u8]) -> u32 {
    let step = |crc: u32, b: u8| {
        (0..8).fold(crc ^ (u32::from(b) << 24), |c, _| {
            (c << 1) ^ if c >> 31 == 1 { 0x04C1_1DB7 } else { 0 }
        })
    };
    let mut crc = data.iter().fold(0, |c, &b| step(c, b));
    let mut n = data.len();
    while n > 0 {
        crc = step(crc, n as u8);
        n >>= 8;
    }
    !crc
}

/// Every file the kernels were compiled from is as it was then.
fn up_to_date(sources: fn(&str) -> Option<&'static str>, script: &str) {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for codec in kernels::NAMES {
        let sources = sources(codec).unwrap();
        assert!(sources.lines().count() >= 2, "{codec}");
        for line in sources.lines() {
            let mut parts = line.split(' ');
            let mut next = || parts.next().expect("sum, size, path");
            let (sum, _size, path) = (next(), next(), next());
            let text = std::fs::read_to_string(crates.join(path)).expect(path);
            assert_eq!(
                cksum(text.replace("\r\n", "\n").as_bytes()).to_string(),
                sum,
                "{path} changed: run crates/kernels/device/{script} {codec}"
            );
        }
    }
}

#[test]
fn the_ptx_is_up_to_date() {
    up_to_date(kernels::sources::ptx, "build.sh");
}

#[test]
fn the_amd_objects_are_up_to_date() {
    up_to_date(kernels::sources::amd, "build-amd.sh");
}

#[test]
fn the_spirv_is_up_to_date() {
    up_to_date(kernels::sources::spirv, "build-intel.sh");
    up_to_date(kernels::sources::mesa, "build-intel.sh");
    up_to_date(kernels::sources::vulkan, "build-intel.sh");
}
