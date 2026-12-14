//! Checks on the compiled-in engines catalog (`engines.json`).

/// The compiled-in engine catalog must only name roles this build can
/// actually install.
///
/// `engines.json` is a data file, so nothing else compiles it: a role key
/// this build cannot resolve to an install path would otherwise only surface
/// as a failed install on a user's machine.
#[test]
fn the_engines_catalog_names_only_installable_roles() {
    use plank::engines::{COMPILED_IN, Catalog, Layer, ROLES};
    use plank::manifest::EngineId;

    let mut warnings = Vec::new();
    let catalog: Catalog = plank::engines::parse(COMPILED_IN, Layer::Published, &mut warnings)
        .expect("compiled-in engines catalog must parse");
    assert!(
        warnings.is_empty(),
        "compiled-in engines catalog produced warnings: {warnings:?}"
    );

    for (name, engine) in &catalog.engines {
        assert!(
            engine.files.contains_key("main"),
            "{name} has no main engine"
        );
        for role in engine.files.keys() {
            assert!(
                ROLES.contains(&role.as_str()),
                "{name}: {role} is not an installable role"
            );
            let id = EngineId::new(name).unwrap_or_else(|| panic!("{name} is not a valid id"));
            assert!(
                plank::manifest::local_path_for(id, role).is_some(),
                "{name}: {role} has nowhere to install"
            );
        }
    }
}
