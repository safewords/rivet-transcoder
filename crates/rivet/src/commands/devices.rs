//! Implementation of `rivet devices`.

use std::fmt::Write as _;

use codec::frame::VideoCodec;

pub(crate) fn run(json: bool) {
    let devices = codec::gpu::detect_gpus();
    if json {
        println!("{}", devices_json(&devices));
        return;
    }
    if devices.is_empty() {
        println!(
            "No GPUs detected (CPU-only host). GPU transcode needs a `nvidia` / `amd` / `qsv` \
             feature build with the matching hardware; `av1-sw-fallback` provides software AV1 and \
             `h26x-fallback` software H.264 / H.265, on which the ladder runs as software leases. \
             This build: {}.",
            software_summary()
        );
        print!("{}", problems_text(codec::setup::problems()));
        return;
    }
    let util = codec::gpu::GpuUtilizationReader::new();
    println!("{} GPU(s) detected:\n", devices.len());
    for d in &devices {
        println!(
            "  [{}] {} {}",
            d.index,
            codec::gpu::manufacturer_label(d.vendor),
            d.name
        );
        println!("      generation : {}", d.generation);
        if d.vram_mib > 0 {
            println!("      VRAM       : {} MiB", d.vram_mib);
        }
        println!("      PCI        : {}", d.host_pci_address);
        if let Some(driver) = codec::gpu::kernel_driver(d) {
            println!("      driver     : {driver}");
        }
        if let Some(bar) = codec::gpu::bar_report(d) {
            println!("      PCI BAR    : {}", bar.describe());
            if let Some(reach) = codec::gpu::opencl_reach(d) {
                let verdict = match reach.works() {
                    Some(true) => "works",
                    Some(false) => "does not find this card",
                    None => "may not find this card",
                };
                println!("      OpenCL     : {verdict}: {}", reach.describe());
            }
        }
        if let Some(link) = codec::gpu::pcie_report(d) {
            println!("      PCIe link  : {}", link.bottleneck.describe());
        }
        println!("      encode     : {}", encode_verdicts(d));
        // Live load is read via NVML — meaningful on NVIDIA only.
        if matches!(d.vendor, codec::gpu::GpuVendor::Nvidia) {
            let u = util.read(d);
            print!(
                "      load       : gpu {}% · enc {}% · dec {}% · mem {}/{} MiB",
                u.util_percent,
                u.encoder_percent,
                u.decoder_percent,
                u.mem_used_mib,
                u.mem_total_mib
            );
            if let Some(t) = u.temperature_c {
                print!(" · {t}°C");
            }
            println!();
        }
        println!();
    }
    if !devices.iter().any(|d| {
        ENCODE_CODECS
            .iter()
            .any(|&c| codec::encode::encode_capable(d, c))
    }) {
        println!(
            "No detected GPU can encode in this build (detected is not usable: the vendor feature \
             may be off, or the silicon predates the codec). Software encode in this build: {}.",
            software_summary()
        );
        println!();
    }
    print!("{}", problems_text(codec::setup::problems()));
    println!("Run `rivet capabilities` for what this build can encode/decode.");
}

/// What is wrong with the drivers, and what to do about it; nothing when all is
/// well.
pub(crate) fn problems_text(problems: &[codec::setup::SetupProblem]) -> String {
    if problems.is_empty() {
        return String::new();
    }
    let mut s = String::from("\nDriver setup:\n");
    for p in problems {
        let kind = if p.warning { "warning" } else { "note" };
        let at = p.gpu.map_or_else(String::new, |i| format!("[{i}] "));
        let _ = writeln!(s, "  {kind}: {at}{}: {}", p.card, p.problem);
        let _ = writeln!(s, "      fix: {}", p.fix);
    }
    s.push('\n');
    s
}

/// The same as JSON, beside the cards.
fn problems_json(problems: &[codec::setup::SetupProblem]) -> String {
    let items: Vec<String> = problems
        .iter()
        .map(|p| {
            format!(
                "{{\"gpu\":{},\"card\":\"{}\",\"problem\":\"{}\",\"fix\":\"{}\",\"warning\":{}}}",
                p.gpu.map_or_else(|| "null".into(), |i| i.to_string()),
                super::esc(&p.card),
                super::esc(&p.problem),
                super::esc(&p.fix),
                p.warning
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// The output codecs a device is asked about, in display order.
const ENCODE_CODECS: [VideoCodec; 3] = [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265];

/// `av1 no · h264 yes · h265 yes` — the per-codec encode verdicts for one
/// device, from the same probe the encode pool uses to drop incapable cards.
pub(crate) fn encode_verdicts(d: &codec::gpu::GpuDevice) -> String {
    ENCODE_CODECS
        .iter()
        .map(|&c| {
            format!(
                "{} {}",
                codec_label(c),
                if codec::encode::encode_capable(d, c) {
                    "yes"
                } else {
                    "no"
                }
            )
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Which codecs this build can encode with no silicon at all, and how the
/// ladder would divide this machine among software encoders.
pub(crate) fn software_summary() -> String {
    let plan = rivet::multigpu::host_software_pool_plan();
    format!(
        "AV1 {} (`av1-sw-fallback`), H.264 / H.265 {} (`h26x-fallback`), VP8 / VP9 / MPEG-2 / MPEG-4 / ProRes yes (rivet's own); {} software slot(s) × {} thread(s)",
        if codec::encode::software_encode_available(VideoCodec::Av1) {
            "yes"
        } else {
            "no"
        },
        if codec::encode::software_encode_available(VideoCodec::H264) {
            "yes"
        } else {
            "no"
        },
        plan.slots,
        plan.threads,
    )
}

fn codec_label(c: VideoCodec) -> &'static str {
    rivet::spec::output_codec_label(c)
}

pub(crate) fn devices_json(devices: &[codec::gpu::GpuDevice]) -> String {
    let util = codec::gpu::GpuUtilizationReader::new();
    let items: Vec<String> = devices
        .iter()
        .map(|d| {
            let load = if matches!(d.vendor, codec::gpu::GpuVendor::Nvidia) {
                let u = util.read(d);
                let temp = u
                    .temperature_c.map_or_else(|| "null".into(), |t| t.to_string());
                format!(
                    ",\"load\":{{\"gpu_percent\":{},\"encoder_percent\":{},\"decoder_percent\":{},\"mem_used_mib\":{},\"mem_total_mib\":{},\"temperature_c\":{}}}",
                    u.util_percent, u.encoder_percent, u.decoder_percent, u.mem_used_mib, u.mem_total_mib, temp
                )
            } else {
                String::new()
            };
            let bar = codec::gpu::bar_report(d).map_or_else(|| "null".to_string(), |b| bar_json(&b));
            let quoted = |v: Option<String>| {
                v.map_or_else(|| "null".into(), |v| format!("\"{}\"", super::esc(&v)))
            };
            // Only a card without Resizable BAR has an answer.
            let opencl = codec::gpu::opencl_reach(d).map_or_else(|| "null".to_string(), |r| {
                format!(
                    "{{\"works\":{},\"runtime\":{},\"room_above_4g\":{}}}",
                    r.works().map_or_else(|| "null".into(), |w| w.to_string()),
                    quoted(r.runtime),
                    r.room.map_or_else(|| "null".into(), |w| w.to_string())
                )
            });
            let driver = quoted(codec::gpu::kernel_driver(d));
            let pcie = codec::gpu::pcie_report(d).map_or_else(|| "null".to_string(), |r| pcie_json(&r));
            format!(
                "{{\"index\":{},\"vendor\":\"{}\",\"name\":\"{}\",\"generation\":\"{}\",\"vram_mib\":{},\"pci\":\"{}\",\"av1_encode\":{},\
                 \"encode\":{{\"av1\":{},\"h264\":{},\"h265\":{}}},\"pci_bar\":{},\"kernel_driver\":{},\"opencl_small_bar\":{},\"pcie\":{}{}}}",
                d.index,
                codec::gpu::manufacturer_label(d.vendor),
                super::esc(&d.name),
                super::esc(&d.generation),
                d.vram_mib,
                super::esc(&d.host_pci_address),
                codec::encode::av1_encode_capable(d),
                codec::encode::encode_capable(d, VideoCodec::Av1),
                codec::encode::encode_capable(d, VideoCodec::H264),
                codec::encode::encode_capable(d, VideoCodec::H265),
                bar,
                driver,
                opencl,
                pcie,
                load
            )
        })
        .collect();
    format!(
        "{{\"gpus\":[{}],\"problems\":{}}}",
        items.join(","),
        problems_json(codec::setup::problems())
    )
}

/// `{"bar":2,"bytes":268435456,"vram_mib":6144,"full":false,"resizable":true,
/// "max_bytes":null,"virtualised":true}` — `full` is `null` when VRAM is unknown.
fn bar_json(b: &codec::gpu::BarReport) -> String {
    let full = match b.verdict() {
        codec::gpu::BarVerdict::Full => "true",
        codec::gpu::BarVerdict::Small => "false",
        codec::gpu::BarVerdict::Unknown => "null",
    };
    let opt = |v: Option<String>| v.unwrap_or_else(|| "null".into());
    format!(
        "{{\"bar\":{},\"bytes\":{},\"vram_mib\":{},\"full\":{},\"resizable\":{},\"max_bytes\":{},\"virtualised\":{}}}",
        b.index,
        b.bytes,
        b.vram_mib,
        full,
        opt(b.resizable.map(|r| r.to_string())),
        opt(b.max_bytes.map(|m| m.to_string())),
        b.virtualised
    )
}

/// `{"gts":8.0,"width":2,"gbytes_per_s":1.97,"chain":[{"pci":"0000:00:1c.0","gts":8.0,"width":2},...]}`
/// — the link that limits the card, and every link on its path to the CPU.
fn pcie_json(r: &codec::gpu::PcieReport) -> String {
    let chain: Vec<String> = r
        .chain
        .iter()
        .map(|(pci, l)| {
            format!(
                "{{\"pci\":\"{}\",\"gts\":{},\"width\":{}}}",
                super::esc(pci),
                l.gts,
                l.width
            )
        })
        .collect();
    format!(
        "{{\"gts\":{},\"width\":{},\"gbytes_per_s\":{:.2},\"chain\":[{}]}}",
        r.bottleneck.gts,
        r.bottleneck.width,
        r.bottleneck.gbytes_per_s(),
        chain.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_problem_is_shown_with_its_fix() {
        let one = codec::setup::SetupProblem {
            gpu: Some(0),
            card: "AMD Radeon RX 550".into(),
            problem: "AMF is \"old\"".into(),
            fix: "install a newer one".into(),
            warning: true,
        };
        let beside = codec::setup::SetupProblem {
            gpu: None,
            warning: false,
            ..one.clone()
        };
        let text = problems_text(&[one.clone(), beside.clone()]);
        assert!(
            text.contains("warning: [0] AMD Radeon RX 550: AMF is"),
            "{text}"
        );
        assert!(
            text.contains("note: AMD") && text.contains("fix: install"),
            "{text}"
        );
        assert_eq!(problems_text(&[]), "");
        let json: serde_json::Value = serde_json::from_str(&problems_json(&[one, beside])).unwrap();
        assert_eq!(json[0]["gpu"], 0);
        assert_eq!(json[0]["problem"], "AMF is \"old\"");
        assert!(json[1]["gpu"].is_null() && json[1]["warning"] == false);
    }
}
