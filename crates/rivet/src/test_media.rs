//! The clips of safewords/rivet-test-media, for this crate's unit tests
//! (`.github/ci/test-media.sh` fetches them).

use bytes::Bytes;

/// The clip `name` from the `RIVET_TEST_MEDIA` directory, else the
/// workspace's `test_media/`. The clips are fetched and never committed, so
/// one that is not there is `None`, a skip — except under
/// `RIVET_REQUIRE_TEST_MEDIA`, which CI sets.
pub(crate) fn read(name: &str) -> Option<Bytes> {
    let dir = std::env::var_os("RIVET_TEST_MEDIA").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_media"),
        std::path::PathBuf::from,
    );
    let clip = std::fs::read(dir.join(name)).ok().map(Bytes::from);
    assert!(
        clip.is_some() || std::env::var_os("RIVET_REQUIRE_TEST_MEDIA").is_none(),
        "RIVET_REQUIRE_TEST_MEDIA is set and {name} is not in {}",
        dir.display()
    );
    clip
}
