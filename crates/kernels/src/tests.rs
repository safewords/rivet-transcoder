use super::*;

/// Every kernel is PTX, with entry points of its own and nothing unresolved.
#[cfg(feature = "ptx")]
#[test]
fn the_ptx_is_whole() {
    for name in NAMES {
        let ptx = ptx(name).unwrap();
        assert!(ptx.contains(&format!(".entry {name}_")), "{name}");
        assert!(!ptx.contains(".extern"), "{name}: an unresolved symbol");
    }
}

/// Every kernel is there for every family of AMD's chips.
#[cfg(feature = "amd")]
#[test]
fn the_amd_objects_are_whole() {
    for name in NAMES {
        let raw = amd(name).unwrap();
        let word = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()) as usize;
        assert!(raw.starts_with(b"__CLANG_OFFLOAD_BUNDLE__"), "{name}");
        let (mut at, mut chips) = (32, Vec::new());
        for _ in 0..word(24) {
            let (offset, size, len) = (word(at), word(at + 8), word(at + 16));
            let target = std::str::from_utf8(&raw[at + 24..at + 24 + len]).unwrap();
            at += 24 + len;
            if let Some(chip) = target.strip_prefix("hipv4-amdgcn-amd-amdhsa--") {
                let object = &raw[offset..offset + size];
                assert!(object.starts_with(b"\x7fELF"), "{name} {chip}");
                // In the notes, which are MessagePack: true is 0xc3. Such a
                // kernel's stack is a guess of HIP's.
                let unbounded = b".uses_dynamic_stack\xc3";
                assert!(
                    !object.windows(unbounded.len()).any(|w| w == unbounded),
                    "{name} {chip}: a kernel makes a call"
                );
                chips.push(chip);
            }
        }
        assert_eq!(
            chips,
            [
                "gfx803",
                "gfx9-generic",
                "gfx90a",
                "gfx9-4-generic",
                "gfx10-1-generic",
                "gfx10-3-generic",
                "gfx11-generic",
                "gfx12-generic"
            ],
            "{name}"
        );
    }
}

/// Every kernel is SPIR-V 1.2.
#[cfg(feature = "spirv")]
#[test]
fn the_spirv_is_whole() {
    for name in NAMES {
        let raw = spirv(name).unwrap();
        let word = |i: usize| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!((word(0), word(1)), (0x0723_0203, 0x0001_0200), "{name}");
    }
}

#[test]
fn an_unknown_name_has_no_kernels() {
    #[cfg(feature = "ptx")]
    assert!(ptx("vp9").is_none());
    #[cfg(feature = "amd")]
    assert!(amd("vp9").is_err());
    #[cfg(feature = "spirv")]
    assert!(spirv("vp9").is_err());
}
