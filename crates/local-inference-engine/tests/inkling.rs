//! Inkling 2 is routed by its architecture, and refused by name here: this
//! crate has no Inkling session (plank runs it through its own engine).

#![cfg(any(feature = "gemma", feature = "flint"))]

use local_inference_engine::{Family, Model, Options};

/// A GGUF header carrying only `general.architecture`.
fn header_with_arch(arch: &str) -> Vec<u8> {
    let key = b"general.architecture";
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    out.extend((key.len() as u64).to_le_bytes());
    out.extend(key);
    out.extend(8u32.to_le_bytes());
    out.extend((arch.len() as u64).to_le_bytes());
    out.extend(arch.as_bytes());
    out
}

#[test]
fn an_inkling_file_is_refused_by_name_not_handed_to_the_c_engine() {
    for arch in ["inkling2_loop", "inkling2"] {
        let dir = std::env::temp_dir().join(format!("lie-inkling-{arch}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        std::fs::write(&path, header_with_arch(arch)).unwrap();
        assert_eq!(Family::of(&path), Family::Inkling, "{arch}");
        let Err(e) = Model::open(&Options::new(&path)) else {
            panic!("{arch}: an Inkling file must not open here");
        };
        assert!(e.to_string().contains("Inkling"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_nemochonk_file_is_refused_naming_the_file() {
    let dir = std::env::temp_dir().join(format!("lie-nemochonk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("nemo-tiny.gguf");
    std::fs::write(&path, header_with_arch("nemochonk")).unwrap();
    assert_eq!(Family::of(&path), Family::Other);
    let Err(e) = Model::open(&Options::new(&path)) else {
        panic!("a NemoChonk file must not open here");
    };
    let msg = e.to_string();
    assert!(msg.contains("nemo-tiny.gguf"), "{msg}");
    assert!(msg.contains("no Gemma or Flint model"), "{msg}");
    let _ = std::fs::remove_dir_all(&dir);
}
