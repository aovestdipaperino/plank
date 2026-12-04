//! Checks that need `crate::ffi`, which the `engine-api` crate cannot see.

// The C's `DS4_THINK_LEVEL_BASE` is 1000, and the named modes keep the
// exact discriminants the FFI boundary has always carried.
#[test]
fn ffi_level_repr_matches_the_c_base() {
    assert_eq!(crate::ffi::Ds4ThinkMode::level(25).0, 1025);
    assert_eq!(crate::ffi::Ds4ThinkMode::level(0).0, 1000);
    assert_eq!(crate::ffi::Ds4ThinkMode::level(100).0, 1100);
    assert_eq!(crate::ffi::Ds4ThinkMode::NONE.0, 0);
    assert_eq!(crate::ffi::Ds4ThinkMode::HIGH.0, 1);
    assert_eq!(crate::ffi::Ds4ThinkMode::MAX.0, 2);
}
