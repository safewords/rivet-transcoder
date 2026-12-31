//! What is wrong with this machine's graphics drivers, and what to do about it.
//!
//! A job runs without a card that cannot be used: another card takes it, or the
//! CPU. That is right, and it hides the reason, so a machine whose driver is
//! missing looks like a slow one. [`problems`] looks for the reasons once, and
//! [`warn`] puts them in the log, once per process. `rivet devices` and `rivet
//! capabilities` show them too.
//!
//! Nothing that is turned off is loaded for it: a card's general cores and
//! Vulkan Video are looked at only when their switch is on.

use std::sync::OnceLock;

#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
use ::gpu::driver::env_is_on;

#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
use crate::encode::{EncoderBackend, EncoderConfig, select_encoder};
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
use crate::frame::VideoCodec;
use crate::gpu::{self, GpuDevice, GpuVendor, Unusable, UnusableGpu};

/// `0` keeps [`warn`] from the log.
pub const WARNINGS_ENV: &str = "RIVET_DRIVER_WARNINGS";

/// Something that keeps a card, or a part of it, from being used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetupProblem {
    /// The card's index in [`gpu::detect_gpus`]. `None` for one that is not in
    /// that list, because nothing of it can be used.
    pub gpu: Option<u32>,
    /// The card, by its name or its place.
    pub card: String,
    /// What is wrong.
    pub problem: String,
    /// What to do about it.
    pub fix: String,
    /// Whether it is likely to be a mistake. A card that is not used beside
    /// one that is, as an integrated one often is, may be meant that way.
    pub warning: bool,
}

/// The problems of this machine's drivers, looked for once per process. The
/// first call starts an encoder on each card.
pub fn problems() -> &'static [SetupProblem] {
    static FOUND: OnceLock<Vec<SetupProblem>> = OnceLock::new();
    FOUND.get_or_init(|| {
        let cards = gpu::detect_gpus_cached();
        let mut found = Vec::new();
        for card in cards {
            of_card(card, cards, &mut found);
        }
        let used = cards.iter().any(|c| compiled(c.vendor));
        found.extend(gpu::unusable_gpus().iter().map(|u| unusable(u, used)));
        found
    })
}

/// Puts [`problems`] in the log, once per process: those that are likely to be
/// mistakes as warnings, unless [`WARNINGS_ENV`] is `0`.
pub fn warn() {
    static SAID: OnceLock<()> = OnceLock::new();
    SAID.get_or_init(|| {
        let off = std::env::var(WARNINGS_ENV)
            .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off" | "no"));
        if off {
            return;
        }
        for p in problems() {
            if p.warning {
                tracing::warn!(gpu = %p.card, fix = %p.fix, "graphics driver: {}", p.problem);
            } else {
                tracing::info!(gpu = %p.card, fix = %p.fix, "graphics driver: {}", p.problem);
            }
        }
    });
}

/// Whether this build has the vendor's libraries.
fn compiled(vendor: GpuVendor) -> bool {
    match vendor {
        GpuVendor::Nvidia => cfg!(feature = "nvidia"),
        GpuVendor::Amd => cfg!(feature = "amd"),
        GpuVendor::Intel => cfg!(feature = "qsv"),
    }
}

/// What to say of a card that no part of can be used.
fn unusable(card: &UnusableGpu, another_is_used: bool) -> SetupProblem {
    let maker = gpu::manufacturer_label(card.vendor);
    let kernel = match card.vendor {
        GpuVendor::Nvidia => "NVIDIA's own driver",
        GpuVendor::Amd => "amdgpu",
        GpuVendor::Intel => "i915 or xe",
    };
    let (problem, fix) = match &card.why {
        Unusable::NoDriver => (
            "the kernel has no driver for this card".to_string(),
            format!("install or load {kernel}"),
        ),
        Unusable::WrongDriver(driver) => (
            format!("the kernel runs this card with {driver}, which cannot be used for video"),
            format!("use {kernel} for it"),
        ),
        Unusable::NoDevice(path) => (
            format!("{path} is not there, so this process does not have the card"),
            match card.vendor {
                GpuVendor::Nvidia => "in a container, start it with NVIDIA's container toolkit \
                                      (`--gpus all`)"
                    .to_string(),
                _ => "in a container, pass it in (`--device /dev/dri`)".to_string(),
            },
        ),
        Unusable::Refused(path, why) => (
            format!("this process may not open {path} ({why})"),
            "add its user to the group that owns the file, often `render`".to_string(),
        ),
        Unusable::NoLibrary => (
            "NVIDIA's driver is loaded, but its library libcuda.so.1 is not here".to_string(),
            "in a container, start it with NVIDIA's container toolkit; elsewhere, install the \
             driver's libraries"
                .to_string(),
        ),
        Unusable::NotStarted => (
            "NVIDIA's library is here, but it finds no card".to_string(),
            "check with nvidia-smi: the library and the kernel's driver must be of one version"
                .to_string(),
        ),
    };
    SetupProblem {
        gpu: None,
        card: format!("{maker} card {} at {}", card.pci_id, card.host_pci_address),
        problem,
        fix,
        // A device that is there and refuses was given to this process.
        warning: !another_is_used || matches!(card.why, Unusable::Refused(..)),
    }
}

/// What is wrong with a card that this process has.
fn of_card(card: &GpuDevice, all: &[GpuDevice], found: &mut Vec<SetupProblem>) {
    let mut say = |problem: String, fix: String, warning: bool| {
        found.push(SetupProblem {
            gpu: Some(card.index),
            card: card.name.clone(),
            problem,
            fix,
            warning,
        });
    };
    if !compiled(card.vendor) {
        let feature = match card.vendor {
            GpuVendor::Nvidia => "nvidia",
            GpuVendor::Amd => "amd",
            GpuVendor::Intel => "qsv",
        };
        say(
            format!("this build of rivet does not have `{feature}`, so the card is not used"),
            format!("build it with the feature `{feature}`"),
            !all.iter().any(|c| compiled(c.vendor)),
        );
        return;
    }
    match card.vendor {
        GpuVendor::Nvidia => {
            #[cfg(feature = "nvidia")]
            nvidia(card, &mut say);
        }
        GpuVendor::Amd => {
            #[cfg(feature = "amd")]
            amd(card, &mut say);
        }
        GpuVendor::Intel => {
            #[cfg(feature = "qsv")]
            intel(card, &mut say);
        }
    }
    switched_on(card, &mut say);
}

/// Where the problems of a card go: what is wrong, what to do, and whether it
/// is likely to be a mistake.
type Say<'a> = dyn FnMut(String, String, bool) + 'a;

/// Starts the card's own encoder on a codec, and lets it go.
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
fn starts(card: &GpuDevice, backend: EncoderBackend, codec: VideoCodec) -> anyhow::Result<()> {
    let config = EncoderConfig {
        width: 640,
        height: 480,
        frame_rate: 30.0,
        gpu_index: Some(card.index),
        gpu_vendor: Some(card.vendor),
        codec,
        ..Default::default()
    };
    select_encoder(config, Some(backend)).map(drop)
}

#[cfg(feature = "nvidia")]
fn nvidia(card: &GpuDevice, say: &mut Say<'_>) {
    // Each may be left out: a container has them when it asks for `video`.
    let missing: Vec<&str> = [
        (
            "libnvidia-encode",
            &["libnvidia-encode.so.1", "nvEncodeAPI64.dll"],
        ),
        ("libnvcuvid", &["libnvcuvid.so.1", "nvcuvid.dll"]),
    ]
    .iter()
    .filter(|(_, names)| !gpu::library_loads(&names[..]))
    .map(|(name, _)| *name)
    .collect();
    if !missing.is_empty() {
        say(
            format!(
                "NVIDIA's {} not here, so the card's own {} not used",
                match missing[..] {
                    [one] => format!("{one} is"),
                    _ => format!("{} are", missing.join(" and ")),
                },
                match missing[..] {
                    ["libnvcuvid"] => "decoder is",
                    [_] => "encoder is",
                    _ => "encoder and decoder are",
                }
            ),
            "in a container, set NVIDIA_DRIVER_CAPABILITIES=compute,video,utility; elsewhere, \
             install the rest of the driver"
                .to_string(),
            true,
        );
    }
    if !missing.contains(&"libnvidia-encode")
        && let Err(e) = starts(card, EncoderBackend::Nvenc, VideoCodec::H264)
    {
        say(
            format!("NVENC does not start on this card: {e:#}"),
            "update the driver; some cards (GT 1030, MX, A100, H100) have no encoder, and then this can be \
             left"
                .to_string(),
            true,
        );
    }
}

#[cfg(feature = "qsv")]
fn intel(card: &GpuDevice, say: &mut Say<'_>) {
    let start = starts(card, EncoderBackend::Qsv, VideoCodec::H264)
        .or_else(|e| starts(card, EncoderBackend::Qsv, VideoCodec::H265).map_err(|_| e));
    let Err(e) = start else { return };
    if gpu::library_loads(&[
        "libvpl.so.2",
        "libvpl.so",
        "libvpl.dll",
        "libmfx.so.1",
        "libmfxhw64.dll",
    ]) {
        say(
            format!("Quick Sync does not start on this card: {e:#}"),
            "install Intel's GPU runtime for it (libmfx-gen1.2) and the VA-API driver iHD \
             (intel-media-va-driver-non-free); with more than one card, LIBVA_DRIVER_NAME=iHD"
                .to_string(),
            true,
        );
    } else {
        say(
            "Intel's libvpl is not here, so the card's own encoder and decoder are not used"
                .to_string(),
            "install libvpl2, libmfx-gen1.2 and intel-media-va-driver-non-free".to_string(),
            true,
        );
    }
}

#[cfg(feature = "amd")]
fn amd(card: &GpuDevice, say: &mut Say<'_>) {
    const DOCS: &str = "docs/codec-decode.md has which AMF and which Vulkan driver a card needs";
    let vulkan_decodes = || {
        env_is_on("RIVET_VULKAN_VIDEO_DECODE")
            && ::vulkan_video::supports(card, ::vulkan_video::Codec::H264).is_ok()
    };
    if !::amf::is_installed() {
        let (what, fix) = if vulkan_decodes() {
            ("encoder is", "")
        } else {
            (
                "encoder and decoder are",
                "; for the decoder alone, RIVET_VULKAN_VIDEO_DECODE=1 does without it",
            )
        };
        say(
            format!("AMD's AMF is not installed, so the card's own {what} not used"),
            format!("install AMF{fix}; {DOCS}"),
            true,
        );
        return;
    }
    let amf = match ::amf::installed(card.vendor_index) {
        Ok(amf) => amf,
        Err(e) => {
            let listed = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
                .iter()
                .find_map(|name| std::env::var(name).ok());
            let fix = if listed.is_some_and(|l| amds_driver_is_first(&l)) {
                "list Mesa's driver before AMD's in VK_DRIVER_FILES".to_string()
            } else {
                format!("install a Vulkan driver that this AMF works with; {DOCS}")
            };
            say(format!("AMF does not start on this card: {e:#}"), fix, true);
            return;
        }
    };
    let version = amf.version.as_deref().unwrap_or("of an unknown version");
    let refusal = [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1]
        .map(|codec| starts(card, EncoderBackend::Amf, codec));
    if let [Err(e), Err(_), Err(_)] = &refusal {
        let fix = if card.generation == "Polaris" {
            "this card needs AMF 1.4.29 or 1.4.32 with AMD's own Vulkan driver, 23.30 or older"
                .to_string()
        } else {
            format!(
                "a few cards (RX 6400, RX 6500) have no encoder, and then this can be left; {DOCS}"
            )
        };
        say(
            format!("AMF {version} has no encoder for this card: {e:#}"),
            fix,
            true,
        );
    }
    if let Some(why) = amf.no_decoding
        && !vulkan_decodes()
    {
        say(
            format!("the card's own decoder is not used: {why}"),
            "set RIVET_VULKAN_VIDEO_DECODE=1 with Mesa's Vulkan driver installed (on cards before \
             the RX 6000 RADV_PERFTEST=video_decode too), or install a newer AMF"
                .to_string(),
            true,
        );
    }
}

/// Whether a list of Vulkan's drivers has AMD's own before Mesa's. AMF then
/// does not start. A file is told by the library it names, or by its own name.
#[cfg(any(feature = "amd", test))]
fn amds_driver_is_first(list: &str) -> bool {
    let is = |file: &str, names: &[&str]| {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        (names.iter()).any(|n| file.contains(n) || text.contains(n))
    };
    let files = || list.split(if cfg!(windows) { ';' } else { ':' });
    let amd = files().position(|f| is(f, &["amdvlk", "amd_icd", "amd_pro"]));
    let mesa = files().position(|f| is(f, &["radeon_icd", "vulkan_radeon"]));
    matches!((amd, mesa), (Some(amd), Some(mesa)) if amd < mesa)
}

/// What was turned on for a card, and does not find it.
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
fn switched_on(card: &GpuDevice, say: &mut Say<'_>) {
    use crate::compute::Runtime;
    for &runtime in Runtime::of(card.vendor) {
        let (decodes, encodes) = (runtime.decodes(), runtime.encodes());
        if (decodes || encodes)
            && let Err(e) = runtime.ordinal(card)
        {
            let name = runtime.name().to_uppercase();
            let switch = match (decodes, encodes) {
                (true, true) => format!("RIVET_{name}_DECODE and RIVET_{name}_ENCODE are"),
                (true, false) => format!("RIVET_{name}_DECODE is"),
                _ => format!("RIVET_{name}_ENCODE is"),
            };
            // An Intel card behind a small BAR has a reason of its own.
            let fix = gpu::opencl_reach(card)
                .filter(|r| runtime == Runtime::OpenCl && r.works() == Some(false))
                .map_or_else(
                    || {
                        "install what it needs, or turn it off (docs/codec-decode.md, \"General \
                         cores\")"
                            .to_string()
                    },
                    |r| r.describe(),
                );
            say(
                format!("{switch} on, and it does not reach this card: {e:#}"),
                fix,
                true,
            );
        }
    }
    if env_is_on("RIVET_VULKAN_VIDEO_DECODE")
        && let Err(e) = ::vulkan_video::supports(card, ::vulkan_video::Codec::H264)
    {
        say(
            format!("RIVET_VULKAN_VIDEO_DECODE is on, and it does not reach this card: {e:#}"),
            "install libvulkan1 and the card's Vulkan driver, or turn it off".to_string(),
            true,
        );
    }
}
#[cfg(not(any(feature = "nvidia", feature = "amd", feature = "qsv")))]
fn switched_on(_: &GpuDevice, _: &mut Say<'_>) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(vendor: GpuVendor, why: Unusable) -> UnusableGpu {
        UnusableGpu {
            vendor,
            host_pci_address: "03:00.0".into(),
            pci_id: "0x1002:0x699f".into(),
            why,
        }
    }

    #[test]
    fn a_card_that_is_out_of_reach_comes_with_its_fix() {
        let refused = Unusable::Refused("/dev/dri/renderD128".into(), "permission denied".into());
        for (vendor, why, problem, fix) in [
            (GpuVendor::Amd, Unusable::NoDriver, "no driver", "amdgpu"),
            (
                GpuVendor::Nvidia,
                Unusable::WrongDriver("nouveau".into()),
                "nouveau",
                "NVIDIA's own",
            ),
            (
                GpuVendor::Intel,
                Unusable::NoDevice("/dev/dri/renderD128".into()),
                "/dev/dri/renderD128 is not there",
                "--device /dev/dri",
            ),
            (
                GpuVendor::Nvidia,
                Unusable::NoDevice("/dev/nvidiactl".into()),
                "/dev/nvidiactl",
                "--gpus all",
            ),
            (GpuVendor::Amd, refused, "permission denied", "`render`"),
            (GpuVendor::Nvidia, Unusable::NoLibrary, "libcuda", "toolkit"),
            (
                GpuVendor::Nvidia,
                Unusable::NotStarted,
                "no card",
                "nvidia-smi",
            ),
        ] {
            let said = unusable(&card(vendor, why), false);
            assert!(said.warning && said.gpu.is_none(), "{said:?}");
            assert!(said.problem.contains(problem), "{said:?}");
            assert!(said.fix.contains(fix), "{said:?}");
            assert!(said.card.contains("03:00.0"), "{said:?}");
        }
    }

    #[test]
    fn a_card_beside_one_that_is_used_is_no_warning_unless_it_was_given_and_refuses() {
        let absent = Unusable::NoDevice("/dev/dri/renderD129".into());
        assert!(!unusable(&card(GpuVendor::Intel, absent), true).warning);
        let refused = Unusable::Refused("/dev/dri/renderD129".into(), String::new());
        assert!(unusable(&card(GpuVendor::Intel, refused), true).warning);
    }

    #[test]
    fn a_vulkan_driver_of_amd_s_before_mesa_s_is_seen() {
        let (amd, mesa) = (
            "/etc/vulkan/icd.d/amd_icd64.json",
            "/x/radeon_icd.x86_64.json",
        );
        let list = |files: [&str; 2]| files.join(if cfg!(windows) { ";" } else { ":" });
        assert!(amds_driver_is_first(&list([amd, mesa])));
        assert!(!amds_driver_is_first(&list([mesa, amd])));
        // One whose name says nothing is told by what is in it.
        let named = std::env::temp_dir().join(format!("rivet-{}-1.json", std::process::id()));
        std::fs::write(&named, r#"{"ICD":{"library_path":"/opt/x/amdvlk64.so"}}"#).unwrap();
        assert!(amds_driver_is_first(&list([named.to_str().unwrap(), mesa])));
        std::fs::remove_file(named).unwrap();
        assert!(!amds_driver_is_first(amd));
        assert!(!amds_driver_is_first(mesa));
        assert!(!amds_driver_is_first(""));
    }

    #[test]
    fn this_machine_is_looked_at_without_a_panic() {
        for p in problems() {
            eprintln!("{}: {} -> {}", p.card, p.problem, p.fix);
            assert!(!p.problem.is_empty() && !p.fix.is_empty());
        }
        warn();
    }
}
