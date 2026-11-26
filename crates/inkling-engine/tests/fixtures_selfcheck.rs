//! The committed llama.cpp fixtures read back with the shapes the oracle
//! tests expect. Needs no model and no candle.

use std::path::Path;

use inkling_engine::fixture::Fixtures;

#[test]
fn fixtures_are_self_consistent() {
    let fx = Fixtures::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .expect("fixtures");
    assert_eq!(fx.tokens.len(), 16);
    let q = fx.tensor("Qcur-0").unwrap();
    assert_eq!(q.dims, vec![128, 24, 16]);
    assert_eq!(fx.tensor("l_out-0").unwrap().dims, vec![2304, 16]);
    assert_eq!(fx.tensor("kq_b-0").unwrap().dims, vec![256, 16, 24]);
}

#[test]
fn spec_b_fixtures_are_present_and_shaped() {
    use inkling_engine::fixture::{Fixtures, Generated};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let fx = Fixtures::load(&dir).unwrap();
    for slot in 1..48 {
        assert_eq!(
            fx.tensor(&format!("l_out-{slot}.last")).unwrap().dims,
            vec![2304]
        );
    }
    assert_eq!(fx.tensor("Qcur-5.last").unwrap().dims, vec![128, 24]);
    assert_eq!(fx.tensor("Kcur-24.last").unwrap().dims, vec![128, 8]);
    let g = Generated::load(&dir.join("generate.json")).unwrap();
    assert_eq!(g.prompt_tokens, fx.tokens);
    assert_eq!(g.generated.len(), 64);
    assert_eq!(g.steps.len(), 64);
    // step 0 is the prompt's own next token: Spec A's result_output argmax
    assert_eq!(g.generated[0], 149_879);
    for (s, st) in g.steps.iter().enumerate() {
        assert_eq!(st.top.len(), 32);
        assert_eq!(i32::try_from(st.top[0].0).unwrap(), g.generated[s]);
        assert!(st.margin >= 0.0);
    }
    assert_eq!(g.llama_cpp_commit, fx.llama_cpp_commit);
}
