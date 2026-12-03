//! Which tool-call dialect a model speaks.
//!
//! The C picks this per engine in `agent_tool_syntax_for_engine`
//! (`refs/ds4/ds4_agent.c`) and then uses it to choose a tools prompt, a
//! parser, and a syntax reminder. plank carries the dialects it supports.

/// The tool-call dialect in force for a generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolSyntax {
    /// `DeepSeek` V4's DSML markers, the dialect plank was built around.
    #[default]
    Dsml,
    /// Qwen3.8-Flash-Next's `<tool_call>` / `<function=…>` / `<parameter=…>`.
    Qwen,
    /// `DeepSeek` V4.1's DSML markers: the same dialect with a leading space
    /// and a shorter outer tag name.
    Dsml41,
    /// Gemma 4's `<|tool_call>call:NAME{…}<tool_call|>`.
    Gemma,
    /// Flint's `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`.
    Flint,
    /// Inkling 2's native tool message, which plank's Inkling engine streams as Flint's text stanza.
    Inkling,
}

/// The tag spellings of one DSML dialect.
///
/// V4 and V4.1 differ only in these strings. Nothing outside this table may
/// name a tag, so adding a dialect cannot silently miss a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsmlTags {
    pub start: &'static str,
    pub start_bar: &'static str,
    pub invoke: &'static str,
    pub param_close: &'static str,
    pub calls_name: &'static str,
    pub invoke_name: &'static str,
    pub param_name: &'static str,
}

impl ToolSyntax {
    /// Every dialect, in the order a stanza opener is matched against them.
    ///
    /// The openers are distinct strings, so the order is not load-bearing for
    /// correctness; V4 leads because it is the default and the spelling the
    /// published tools prompt teaches. Anything that has to consider *all*
    /// dialects iterates this, so adding one cannot silently miss a site.
    pub const ALL: [Self; 2] = [Self::Dsml, Self::Dsml41];

    /// The dialect for a model, by the name the engine reports.
    ///
    /// Keyed on the C's shape name (`DS4_MODEL_SHAPE_NAME`) rather than on the
    /// GGUF path, because that is what the engine actually detected from the
    /// file — a renamed or relocated model still resolves correctly.
    #[must_use]
    pub fn for_model_name(name: &str) -> Self {
        if name.starts_with("Inkling") {
            Self::Inkling
        } else if name.starts_with("Flint") {
            Self::Flint
        } else if name.starts_with("Gemma 4") {
            Self::Gemma
        } else if name.starts_with("Qwen3.8") {
            Self::Qwen
        } else if name.starts_with("DeepSeek V4.1") {
            Self::Dsml41
        } else {
            Self::Dsml
        }
    }

    /// The stable wire id of this dialect, as the engine plugin handshake
    /// carries it. The inverse of [`Self::from_id`].
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Dsml => "dsml",
            Self::Qwen => "qwen",
            Self::Dsml41 => "dsml41",
            Self::Gemma => "gemma",
            Self::Flint => "flint",
            Self::Inkling => "inkling",
        }
    }

    /// The dialect named by a wire id, or `None` for an unknown one.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Some(match id {
            "dsml" => Self::Dsml,
            "qwen" => Self::Qwen,
            "dsml41" => Self::Dsml41,
            "gemma" => Self::Gemma,
            "flint" => Self::Flint,
            "inkling" => Self::Inkling,
            _ => return None,
        })
    }

    /// Whether a stanza in this dialect is delimited by plain XML-ish tags,
    /// which is also what decides how the C injects the tools prompt.
    #[must_use]
    pub fn is_xml_tool_call(self) -> bool {
        self == Self::Qwen
    }

    /// The DSML tag spellings for this dialect, or `None` for a dialect that
    /// is not DSML at all.
    #[must_use]
    pub fn dsml_tags(self) -> Option<DsmlTags> {
        match self {
            Self::Dsml => Some(DsmlTags {
                start: "<｜DSML｜tool_calls>",
                start_bar: "<｜DSML｜tool_calls｜",
                invoke: "<｜DSML｜invoke",
                param_close: "</｜DSML｜parameter>",
                calls_name: "tool_calls",
                invoke_name: "invoke",
                param_name: "parameter",
            }),
            Self::Dsml41 => Some(DsmlTags {
                start: "<｜DSML｜ calls>",
                start_bar: "<｜DSML｜ calls｜",
                invoke: "<｜DSML｜ invoke",
                param_close: "</｜DSML｜ parameter>",
                calls_name: " calls",
                invoke_name: " invoke",
                param_name: " parameter",
            }),
            Self::Qwen | Self::Gemma | Self::Flint | Self::Inkling => None,
        }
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
        assert!(ToolSyntax::Inkling.dsml_tags().is_none());
        assert!(!ToolSyntax::Inkling.is_xml_tool_call());
    }

    /// Both Qwen shapes the C declares — the full model and the `mini` — must
    /// land on the Qwen dialect, and nothing else may.
    #[test]
    fn model_names_map_to_their_dialect() {
        assert_eq!(
            ToolSyntax::for_model_name("Qwen3.8 Flash Next"),
            ToolSyntax::Qwen
        );
        assert_eq!(
            ToolSyntax::for_model_name("Qwen3.8 Flash Next mini"),
            ToolSyntax::Qwen
        );
        assert_eq!(
            ToolSyntax::for_model_name("Flint NVFP4 Preview"),
            ToolSyntax::Flint
        );
        assert!(ToolSyntax::Flint.dsml_tags().is_none());
        assert!(!ToolSyntax::Flint.is_xml_tool_call());
        for other in [
            "DeepSeek V4 Flash",
            "DeepSeek V4 Flash Vision Experimental",
            "DeepSeek V4 Pro",
            "GLM 5.2",
            "GLM 5.3 Flash",
            "",
        ] {
            assert_eq!(
                ToolSyntax::for_model_name(other),
                ToolSyntax::Dsml,
                "{other} is not Qwen"
            );
        }
    }

    #[test]
    fn v41_shape_name_selects_the_v41_dialect() {
        assert_eq!(
            ToolSyntax::for_model_name("DeepSeek V4.1 Flash"),
            ToolSyntax::Dsml41
        );
        assert_eq!(
            ToolSyntax::for_model_name("DeepSeek V4 Flash"),
            ToolSyntax::Dsml
        );
    }

    #[test]
    fn v41_tags_carry_the_leading_space() {
        let v4 = ToolSyntax::Dsml.dsml_tags().expect("dsml has tags");
        let v41 = ToolSyntax::Dsml41.dsml_tags().expect("dsml41 has tags");
        assert_eq!(v4.start, "<｜DSML｜tool_calls>");
        assert_eq!(v41.start, "<｜DSML｜ calls>");
        assert_eq!(v41.invoke, "<｜DSML｜ invoke");
        assert_eq!(v41.param_close, "</｜DSML｜ parameter>");
        assert_eq!(
            (v41.calls_name, v41.invoke_name, v41.param_name),
            (" calls", " invoke", " parameter")
        );
        assert!(ToolSyntax::Qwen.dsml_tags().is_none());
    }

    #[test]
    fn v41_is_not_an_xml_dialect() {
        assert!(!ToolSyntax::Dsml41.is_xml_tool_call());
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
        assert_eq!(ToolSyntax::for_model_name("Gemma 3 4B"), ToolSyntax::Dsml);
        assert!(ToolSyntax::Gemma.dsml_tags().is_none());
    }

    #[test]
    fn only_qwen_is_an_xml_dialect() {
        assert!(ToolSyntax::Qwen.is_xml_tool_call());
        assert!(!ToolSyntax::Dsml.is_xml_tool_call());
        assert_eq!(ToolSyntax::default(), ToolSyntax::Dsml);
    }

    /// Every variant, spelled out with no wildcard, so adding a dialect
    /// without an id (or without listing it here) fails to compile.
    fn every_variant() -> Vec<ToolSyntax> {
        let mut all = Vec::new();
        for s in [
            ToolSyntax::Dsml,
            ToolSyntax::Qwen,
            ToolSyntax::Dsml41,
            ToolSyntax::Gemma,
            ToolSyntax::Flint,
            ToolSyntax::Inkling,
        ] {
            match s {
                ToolSyntax::Dsml
                | ToolSyntax::Qwen
                | ToolSyntax::Dsml41
                | ToolSyntax::Gemma
                | ToolSyntax::Flint
                | ToolSyntax::Inkling => all.push(s),
            }
        }
        all
    }

    #[test]
    fn ids_round_trip_for_every_variant() {
        let all = every_variant();
        let mut seen = std::collections::HashSet::new();
        for s in &all {
            assert!(seen.insert(s.id()), "duplicate id {}", s.id());
            assert_eq!(ToolSyntax::from_id(s.id()), Some(*s));
        }
        assert_eq!(all.len(), 6);
    }

    #[test]
    fn ids_are_the_wire_spellings() {
        let ids: Vec<_> = every_variant().iter().map(|s| s.id()).collect();
        assert_eq!(ids, ["dsml", "qwen", "dsml41", "gemma", "flint", "inkling"]);
        assert_eq!(ToolSyntax::from_id("nope"), None);
        assert_eq!(ToolSyntax::from_id(""), None);
        assert_eq!(ToolSyntax::from_id("DSML"), None);
    }
}
