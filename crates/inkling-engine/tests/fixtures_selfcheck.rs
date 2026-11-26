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
