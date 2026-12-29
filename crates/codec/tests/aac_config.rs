//! What the AAC encoder says about its stream, as the container reads it.

use codec::audio::AudioEncoder;
use codec::audio::encode::aac::{AacConfig, AacEncoder, Profile};

/// The container's reader (and the `codecs` string) sees explicit SBR without
/// PS in the configuration of mono HE-AAC.
#[test]
fn mono_he_aac_reads_as_sbr_without_ps() {
    let enc = AacEncoder::with_profile(
        AacConfig {
            sample_rate: 44_100,
            channels: 1,
            bitrate: 0,
        },
        Profile::HeAac,
    )
    .unwrap();
    let c = container::aac_asc::parse_aac_asc(&enc.extra_data()).unwrap();
    assert!(!c.ps_present && c.sbr_present, "{c:?}");
}
