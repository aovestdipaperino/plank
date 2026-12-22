//! The transcript family tag, verified in its own process.
//!
//! `session::set_family` writes a process-global, so the effect of *setting*
//! it cannot be observed from the unit tests: they all share one process, and
//! whichever test set the family first would decide the extension every later
//! test resolved. An integration test gets a process to itself.

use plank::gguf::ModelFamily;
use plank::session::{SessionStore, family, family_ext, set_family};

#[test]
fn setting_the_family_changes_the_transcript_extension() {
    // Unset defaults to Qwen.
    assert_eq!(family(), ModelFamily::Qwen);

    let dir = std::env::temp_dir().join(format!("plank-famext-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = SessionStore::open(&dir).expect("open");

    let qwen = store.path_for_id("cheeky-bell");
    assert!(qwen.to_string_lossy().ends_with(".qwn.kv"), "{qwen:?}");
    assert_eq!(family_ext(ModelFamily::Qwen), ".qwn.kv");

    set_family(ModelFamily::Gemma);
    assert_eq!(family(), ModelFamily::Gemma);
    let gemma = store.path_for_id("cheeky-bell");
    assert!(gemma.to_string_lossy().ends_with(".gemma.kv"), "{gemma:?}");
    assert_eq!(qwen.parent(), gemma.parent());
    assert_ne!(qwen, gemma);

    set_family(ModelFamily::Flint);
    assert_eq!(family(), ModelFamily::Flint);
    let flint = store.path_for_id("cheeky-bell");
    assert!(flint.to_string_lossy().ends_with(".flint.kv"), "{flint:?}");
    assert_eq!(family_ext(ModelFamily::Flint), ".flint.kv");

    set_family(ModelFamily::Inkling);
    assert_eq!(family(), ModelFamily::Inkling);
    let inkling = store.path_for_id("cheeky-bell");
    assert!(
        inkling.to_string_lossy().ends_with(".inkling.kv"),
        "{inkling:?}"
    );
    assert_eq!(family_ext(ModelFamily::Inkling), ".inkling.kv");

    set_family(ModelFamily::NemoChonk);
    assert_eq!(family(), ModelFamily::NemoChonk);
    let nemo = store.path_for_id("cheeky-bell");
    assert!(
        nemo.to_string_lossy().ends_with(".nemochonk.kv"),
        "{nemo:?}"
    );
    assert_eq!(family_ext(ModelFamily::NemoChonk), ".nemochonk.kv");

    for pair in [
        (&qwen, &gemma),
        (&qwen, &flint),
        (&qwen, &inkling),
        (&gemma, &flint),
        (&gemma, &inkling),
        (&flint, &inkling),
        (&qwen, &nemo),
        (&gemma, &nemo),
        (&flint, &nemo),
        (&inkling, &nemo),
    ] {
        assert_ne!(pair.0, pair.1);
    }

    set_family(ModelFamily::Qwen);
    assert_eq!(family(), ModelFamily::Qwen);

    let _ = std::fs::remove_dir_all(&dir);
}
