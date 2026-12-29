//! MP3 in an MP4: the `mp4a` sample entry with an MPEG-audio `esds`.

use crate::AudioInfo;
use crate::mux::Av1Mp4Muxer;

#[test]
fn the_muxer_takes_mono_and_stereo_mp3_and_refuses_the_rest() {
    assert!(Av1Mp4Muxer::check_audio(&AudioInfo::mp3(48_000, 2)).is_ok());
    assert!(Av1Mp4Muxer::check_audio(&AudioInfo::mp3(32_000, 1)).is_ok());
    assert!(
        Av1Mp4Muxer::check_audio(&AudioInfo::mp3(48_000, 6)).is_err(),
        "surround"
    );
    assert!(
        Av1Mp4Muxer::check_audio(&AudioInfo::mp3(96_000, 2)).is_err(),
        "no MPEG audio rate"
    );
}
