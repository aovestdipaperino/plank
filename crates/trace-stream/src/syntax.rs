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
        } else if name.starts_with("Flint") {
            Self::Flint
        } else if name.starts_with("Gemma 4") {
            Self::Gemma
        } else {
            Self::Qwen
        }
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
}
