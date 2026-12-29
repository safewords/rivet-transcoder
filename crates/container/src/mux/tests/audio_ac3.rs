// AC-3 and E-AC-3 mux box layout (ETSI TS 102 366 §F).

use crate::AudioInfo;
use crate::ac3_sync::{Ac3SyncInfo, Eac3SyncInfo};
use crate::mux::{Av1Mp4Muxer, dac3_body_from_sync, dec3_body_from_sync};

/// Canonical 5.1 384 kbps 48 kHz AC-3:
///   fscod=0, bsid=8, bsmod=0, acmod=7 (3/2), lfeon=1, `bit_rate_code=14`.
fn ac3_sync_5_1_384k_48k() -> Ac3SyncInfo {
    Ac3SyncInfo {
        fscod: 0,
        bit_rate_code: 14,
        bsid: 8,
        bsmod: 0,
        acmod: 7,
        lfeon: true,
    }
}

fn ac3_info_5_1_384k() -> AudioInfo {
    let body = dac3_body_from_sync(&ac3_sync_5_1_384k_48k());
    AudioInfo::ac3(48_000, 6, body.to_vec())
}

/// Vanilla 5.1 E-AC-3 single independent substream, 48 kHz, 384 kbps.
fn eac3_sync_5_1_48k() -> Eac3SyncInfo {
    Eac3SyncInfo {
        strmtyp: 0,
        substreamid: 0,
        // frmsiz arbitrary for box-layout tests; choose 191 → frame
        // size = 384 bytes which corresponds to 384 kbps @ 48 kHz / 1536
        // samples-per-frame.
        frmsiz: 191,
        fscod: 0,
        fscod2: 0,
        numblkscod: 3,
        acmod: 7,
        lfeon: true,
        bsid: 16,
        dialnorm: 0,
        bsmod: 0,
    }
}

fn eac3_info_5_1_384k() -> AudioInfo {
    // 384 kbps → data_rate field = 384 (kbps, ETSI TS 102 366 F.6.2.2).
    let body = dec3_body_from_sync(&eac3_sync_5_1_48k(), 384);
    AudioInfo::eac3(48_000, 6, body.to_vec())
}

/// `with_audio` must accept a 5.1 AC-3 info and reject obvious shape
/// errors (wrong dac3 body length, wrong sample rate).
#[test]
fn with_audio_accepts_ac3_5_1_and_rejects_bad_shape() {
    let mut muxer = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    muxer
        .with_audio(ac3_info_5_1_384k())
        .expect("5.1 AC-3 must be accepted");

    // Wrong body length
    let mut muxer2 = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    let mut bad = ac3_info_5_1_384k();
    bad.codec_private = vec![0u8; 2];
    let err = muxer2
        .with_audio(bad)
        .err()
        .expect("must reject 2-byte dac3");
    assert!(format!("{err:#}").contains("3 bytes"));

    // Wrong sample rate
    let mut muxer3 = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    let bad_sr = AudioInfo {
        sample_rate: 22_050,
        timescale: 22_050,
        ..ac3_info_5_1_384k()
    };
    let err = muxer3
        .with_audio(bad_sr)
        .err()
        .expect("must reject 22050 for AC-3");
    assert!(format!("{err:#}").contains("32000"));
}

/// `with_audio` must accept a single-substream E-AC-3 info and reject
/// an under-sized dec3 body.
#[test]
fn with_audio_accepts_eac3_5_1_and_rejects_short_dec3() {
    let mut muxer = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    muxer
        .with_audio(eac3_info_5_1_384k())
        .expect("5.1 E-AC-3 must be accepted");

    let mut muxer2 = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    let mut bad = eac3_info_5_1_384k();
    bad.codec_private = vec![0u8; 4];
    let err = muxer2
        .with_audio(bad)
        .err()
        .expect("must reject short dec3");
    assert!(format!("{err:#}").contains("≥5"));
}

/// AC-3 / E-AC-3 channel count gate: must reject >6.
#[test]
fn with_audio_rejects_ac3_more_than_6_channels() {
    let mut muxer = Av1Mp4Muxer::new(320, 240, 30.0).unwrap();
    let bad = AudioInfo {
        channels: 8,
        ..ac3_info_5_1_384k()
    };
    let err = muxer.with_audio(bad).err().expect("must reject 8 channels");
    assert!(format!("{err:#}").contains("1..=6"));
}
