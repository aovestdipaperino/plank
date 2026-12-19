//! Small shared types the agent core and the native engine crates agree on.

/// Inference backend selector, mirroring `ds4_backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Apple Metal GPU backend.
    Metal,
    /// NVIDIA CUDA backend.
    Cuda,
    /// CPU reference backend.
    Cpu,
}

/// Share of physical RAM a native-engine family's (Gemma, Flint) default
/// context may spend on its KV cache, as a divisor: a third
/// (`nativeengine::default_ctx`). Inkling sizes its window by its own
/// budget instead (`inklingbudget`).
pub const NATIVE_KV_RAM_DIVISOR: usize = 3;

/// The smallest context a native-engine family (Gemma, Flint) opens by
/// default, however little RAM there is: below this an agent session cannot
/// hold its own system prompt and a few tool results. Also what the fit rule
/// reserves KV for, since a machine that can hold the weights and this much
/// KV can run the engine. Inkling has its own, larger floor
/// (`inklingbudget::MIN_WINDOW`), which its budget, its open and the menu
/// share.
pub const NATIVE_MIN_CTX: usize = 8_192;

/// Opens the plank-internal fence around Flint's tool lines.
///
/// `FlintFamily` cuts the system text at this fence and its close, and hands
/// the lines between to the template's own tools turn; the model never sees
/// either marker.
pub const FLINT_TOOLS_OPEN: &str = "\n<!-- plank:flint-tools -->\n";

/// Closes the fence [`FLINT_TOOLS_OPEN`] opens.
pub const FLINT_TOOLS_CLOSE: &str = "\n<!-- /plank:flint-tools -->";

/// Opens the plank-internal fence around Inkling's tool lines, read by
/// `InklingFamily` the way `FlintFamily` reads [`FLINT_TOOLS_OPEN`].
pub const INKLING_TOOLS_OPEN: &str = "\n<!-- plank:inkling-tools -->\n";

/// Closes the fence [`INKLING_TOOLS_OPEN`] opens.
pub const INKLING_TOOLS_CLOSE: &str = "\n<!-- /plank:inkling-tools -->";

/// Opens the plank-internal fence around `NemoChonk`'s tool lines, read by the
/// `NemoChonk` family the way `FlintFamily` reads [`FLINT_TOOLS_OPEN`]: the
/// lines between become the template's `[AVAILABLE_TOOLS]` block.
pub const NEMOCHONK_TOOLS_OPEN: &str = "\n<!-- plank:nemochonk-tools -->\n";

/// Closes the fence [`NEMOCHONK_TOOLS_OPEN`] opens.
pub const NEMOCHONK_TOOLS_CLOSE: &str = "\n<!-- /plank:nemochonk-tools -->";

/// The flag Inkling has no kernels for (`--cuda`, `--cpu`), or `None` for
/// Metal or no flag: Inkling has Metal kernels only. The one rule both the
/// engine menu (which dims Inkling under it) and the open
/// (`inklingengine::backend_refusal`) read.
#[must_use]
pub fn inkling_backend_flag(backend: Option<Backend>) -> Option<&'static str> {
    match backend {
        Some(Backend::Cuda) => Some("--cuda"),
        Some(Backend::Cpu) => Some("--cpu"),
        _ => None,
    }
}

/// Share of physical RAM (percent) a model streamed from the SSD may keep
/// resident: Qwen4's open refusal and the download fit rule share it.
pub const SSD_STREAMING_RAM_PERCENT: u64 = 80;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_pinned() {
        assert_eq!(NATIVE_KV_RAM_DIVISOR, 3);
        assert_eq!(NATIVE_MIN_CTX, 8_192);
        assert_eq!(FLINT_TOOLS_OPEN, "\n<!-- plank:flint-tools -->\n");
        assert_eq!(FLINT_TOOLS_CLOSE, "\n<!-- /plank:flint-tools -->");
        assert_eq!(INKLING_TOOLS_OPEN, "\n<!-- plank:inkling-tools -->\n");
        assert_eq!(INKLING_TOOLS_CLOSE, "\n<!-- /plank:inkling-tools -->");
        assert_eq!(NEMOCHONK_TOOLS_OPEN, "\n<!-- plank:nemochonk-tools -->\n");
        assert_eq!(NEMOCHONK_TOOLS_CLOSE, "\n<!-- /plank:nemochonk-tools -->");
    }

    #[test]
    fn inkling_flag_names_the_unsupported_backends() {
        assert_eq!(inkling_backend_flag(Some(Backend::Cuda)), Some("--cuda"));
        assert_eq!(inkling_backend_flag(Some(Backend::Cpu)), Some("--cpu"));
        assert_eq!(inkling_backend_flag(Some(Backend::Metal)), None);
        assert_eq!(inkling_backend_flag(None), None);
    }

    #[test]
    fn backend_is_copy_eq_debug() {
        let a = Backend::Cpu;
        let b = a;
        assert_eq!(a, b);
        assert_ne!(Backend::Metal, Backend::Cuda);
        assert_eq!(format!("{:?}", Backend::Metal), "Metal");
    }
}
