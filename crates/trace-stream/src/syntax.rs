//! Which tool-call dialect a model speaks.

/// The tool-call dialect in force for a generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolSyntax {
    /// Qwen4's `<tool_call>` / `<function=…>` / `<parameter=…>`.
    #[default]
    Qwen,
    /// Gemma 4's `<|tool_call>call:NAME{…}<tool_call|>`.
    Gemma,
    /// Flint's `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`.
    Flint,
    /// Inkling 2's native tool message, which plank's Inkling engine streams as Flint's text stanza.
    Inkling,
    /// `NemoChonk`'s `[TOOL_CALLS]NAME[ARGS]{json}`.
    Mistral,
}

impl ToolSyntax {
    /// The dialect for a model, by the name the engine reports.
    ///
    /// Keyed on the model shape name rather than on the GGUF path, because
    /// that is what the engine actually detected from the file, so a renamed
    /// or relocated model still resolves correctly. Unrecognized names
    /// (including remote providers) default to [`Self::Qwen`].
    #[must_use]
    pub fn for_model_name(name: &str) -> Self {
        if name.starts_with("Inkling") {
            Self::Inkling
        } else if name.starts_with("NemoChonk") {
            Self::Mistral
        } else if name.starts_with("Flint") {
            Self::Flint
        } else if name.starts_with("Gemma 4") {
            Self::Gemma
        } else {
            Self::Qwen
        }
    }

    /// The stable wire id of this dialect, as the engine plugin handshake
    /// carries it. The inverse of [`Self::from_id`].
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Gemma => "gemma",
            Self::Flint => "flint",
            Self::Inkling => "inkling",
            Self::Mistral => "mistral",
        }
    }

    /// The dialect named by a wire id, or `None` for an unknown one
    /// (including the retired `dsml` and `dsml41`).
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Some(match id {
            "qwen" => Self::Qwen,
            "gemma" => Self::Gemma,
            "flint" => Self::Flint,
            "inkling" => Self::Inkling,
            "mistral" => Self::Mistral,
            _ => return None,
        })
    }

    /// Whether a stanza in this dialect is delimited by Qwen XML tool-call tags.
    #[must_use]
    pub fn is_xml_tool_call(self) -> bool {
        self == Self::Qwen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_is_named_by_its_prefix_in_both_spellings() {
        assert_eq!(
            ToolSyntax::for_model_name("Inkling-2-Mini"),
            ToolSyntax::Inkling
        );
        assert_eq!(
            ToolSyntax::for_model_name("Inkling 2 Mini"),
            ToolSyntax::Inkling
        );
        assert!(!ToolSyntax::Inkling.is_xml_tool_call());
        assert!(!ToolSyntax::Mistral.is_xml_tool_call());
    }

    #[test]
    fn model_names_map_to_their_dialect() {
        assert_eq!(
            ToolSyntax::for_model_name("Qwen4 35B A3B"),
            ToolSyntax::Qwen
        );
        assert_eq!(
            ToolSyntax::for_model_name("Flint NVFP4 Preview"),
            ToolSyntax::Flint
        );
        assert!(!ToolSyntax::Flint.is_xml_tool_call());
        for other in ["Claude", "GPT", ""] {
            assert_eq!(
                ToolSyntax::for_model_name(other),
                ToolSyntax::Qwen,
                "{other} defaults to Qwen"
            );
        }
    }

    #[test]
    fn gemma_shape_names_select_the_gemma_dialect() {
        for name in ["Gemma 4 E4B", "Gemma 4 12B", "Gemma 4"] {
            assert_eq!(
                ToolSyntax::for_model_name(name),
                ToolSyntax::Gemma,
                "{name}"
            );
        }
        assert_eq!(ToolSyntax::for_model_name("Gemma 3 4B"), ToolSyntax::Qwen);
    }

    #[test]
    fn only_qwen_is_an_xml_dialect_and_default() {
        assert!(ToolSyntax::Qwen.is_xml_tool_call());
        assert!(!ToolSyntax::Gemma.is_xml_tool_call());
        assert!(!ToolSyntax::Flint.is_xml_tool_call());
        assert!(!ToolSyntax::Inkling.is_xml_tool_call());
        assert_eq!(ToolSyntax::default(), ToolSyntax::Qwen);
    }

    #[test]
    fn ids_round_trip_for_every_variant() {
        for s in [
            ToolSyntax::Qwen,
            ToolSyntax::Gemma,
            ToolSyntax::Flint,
            ToolSyntax::Inkling,
            ToolSyntax::Mistral,
        ] {
            assert_eq!(ToolSyntax::from_id(s.id()), Some(s));
        }
        assert_eq!(ToolSyntax::from_id("dsml"), None);
        assert_eq!(ToolSyntax::from_id("dsml41"), None);
    }

    #[test]
    fn for_model_name_picks_mistral_for_nemochonk() {
        assert_eq!(
            ToolSyntax::for_model_name("NemoChonk Nano 95B A7B"),
            ToolSyntax::Mistral
        );
    }

    #[test]
    fn mistral_id_round_trips() {
        assert_eq!(ToolSyntax::Mistral.id(), "mistral");
        assert_eq!(ToolSyntax::from_id("mistral"), Some(ToolSyntax::Mistral));
    }
}
