//! rivet's kernels, compiled for the cards that run them.
//!
//! The kernels themselves are plain Rust in the codec crates (`src/gpu` of
//! `rivet-h26x` and of `rivet-av1`), which also run them on the CPU. The crate
//! under `device/` compiles them, once for each kind of card, and what it makes
//! is committed here:
//!
//! | Form | For | Loaded by | Made by |
//! |---|---|---|---|
//! | [`ptx`] | NVIDIA | `rivet-cuda` | `device/build.sh` |
//! | [`amd`] | AMD, one object for each family of chips | `rivet-hip`, `rivet-opencl` | `device/build-amd.sh` |
//! | [`spirv`] | Intel, and AMD through Mesa | `rivet-opencl` | `device/build-intel.sh` |
//!
//! So this crate needs no codec to be used, and a codec's source to be rebuilt.
//! A kernel is known by its codec's name, with `_enc` for an encoder's:
//! [`NAMES`].

/// The names of the kernels: the decoders', then the encoders'.
pub const NAMES: [&str; 6] = ["h264", "hevc", "av1", "h264_enc", "hevc_enc", "av1_enc"];

/// PTX, which NVIDIA's driver compiles for the card.
#[cfg(feature = "ptx")]
#[must_use]
pub fn ptx(name: &str) -> Option<&'static str> {
    Some(match name {
        "h264" => include_str!("ptx/h264.ptx"),
        "hevc" => include_str!("ptx/hevc.ptx"),
        "av1" => include_str!("ptx/av1.ptx"),
        "h264_enc" => include_str!("ptx/h264_enc.ptx"),
        "hevc_enc" => include_str!("ptx/hevc_enc.ptx"),
        "av1_enc" => include_str!("ptx/av1_enc.ptx"),
        _ => return None,
    })
}

/// Machine code for each family of AMD's chips, in a clang offload bundle.
///
/// # Errors
///
/// When there are no kernels of that name.
#[cfg(feature = "amd")]
pub fn amd(name: &str) -> anyhow::Result<Vec<u8>> {
    unpack(name, amd_packed(name))
}

/// SPIR-V, which an `OpenCL` driver compiles for the card.
///
/// # Errors
///
/// When there are no kernels of that name.
#[cfg(feature = "spirv")]
pub fn spirv(name: &str) -> anyhow::Result<Vec<u8>> {
    unpack(name, spirv_packed(name))
}

/// [`amd`], as committed: compressed with zlib.
#[cfg(feature = "amd")]
fn amd_packed(name: &str) -> Option<&'static [u8]> {
    Some(match name {
        "h264" => include_bytes!("amd/h264.bundle.z"),
        "hevc" => include_bytes!("amd/hevc.bundle.z"),
        "av1" => include_bytes!("amd/av1.bundle.z"),
        "h264_enc" => include_bytes!("amd/h264_enc.bundle.z"),
        "hevc_enc" => include_bytes!("amd/hevc_enc.bundle.z"),
        "av1_enc" => include_bytes!("amd/av1_enc.bundle.z"),
        _ => return None,
    })
}

/// [`spirv`], as committed: compressed with zlib.
#[cfg(feature = "spirv")]
fn spirv_packed(name: &str) -> Option<&'static [u8]> {
    Some(match name {
        "h264" => include_bytes!("spirv/h264.spv.z"),
        "hevc" => include_bytes!("spirv/hevc.spv.z"),
        "av1" => include_bytes!("spirv/av1.spv.z"),
        "h264_enc" => include_bytes!("spirv/h264_enc.spv.z"),
        "hevc_enc" => include_bytes!("spirv/hevc_enc.spv.z"),
        "av1_enc" => include_bytes!("spirv/av1_enc.spv.z"),
        _ => return None,
    })
}

#[cfg(any(feature = "amd", feature = "spirv"))]
fn unpack(name: &str, packed: Option<&[u8]>) -> anyhow::Result<Vec<u8>> {
    let packed = packed.ok_or_else(|| anyhow::anyhow!("there are no {name} kernels"))?;
    rpng::deflate::zlib_decompress(packed).map_err(|e| anyhow::anyhow!("the {name} kernels: {e}"))
}

/// What the kernels were compiled from, one file a line: the checksum and size
/// of POSIX `cksum`, and the path beside this crate's own directory.
#[cfg(feature = "sources")]
pub mod sources {
    /// For [`ptx`](super::ptx).
    #[must_use]
    pub fn ptx(name: &str) -> Option<&'static str> {
        Some(match name {
            "h264" => include_str!("ptx/h264.sources"),
            "hevc" => include_str!("ptx/hevc.sources"),
            "av1" => include_str!("ptx/av1.sources"),
            "h264_enc" => include_str!("ptx/h264_enc.sources"),
            "hevc_enc" => include_str!("ptx/hevc_enc.sources"),
            "av1_enc" => include_str!("ptx/av1_enc.sources"),
            _ => return None,
        })
    }

    /// For [`amd`](super::amd).
    #[must_use]
    pub fn amd(name: &str) -> Option<&'static str> {
        Some(match name {
            "h264" => include_str!("amd/h264.sources"),
            "hevc" => include_str!("amd/hevc.sources"),
            "av1" => include_str!("amd/av1.sources"),
            "h264_enc" => include_str!("amd/h264_enc.sources"),
            "hevc_enc" => include_str!("amd/hevc_enc.sources"),
            "av1_enc" => include_str!("amd/av1_enc.sources"),
            _ => return None,
        })
    }

    /// For [`spirv`](super::spirv).
    #[must_use]
    pub fn spirv(name: &str) -> Option<&'static str> {
        Some(match name {
            "h264" => include_str!("spirv/h264.sources"),
            "hevc" => include_str!("spirv/hevc.sources"),
            "av1" => include_str!("spirv/av1.sources"),
            "h264_enc" => include_str!("spirv/h264_enc.sources"),
            "hevc_enc" => include_str!("spirv/hevc_enc.sources"),
            "av1_enc" => include_str!("spirv/av1_enc.sources"),
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests;
