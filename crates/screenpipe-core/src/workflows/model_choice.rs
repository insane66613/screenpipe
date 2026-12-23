// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

//! One persisted choice for interactive and scheduled Workflows AI.
use crate::pipes::{resolve_preset_with_identity, ResolvedPreset};
use anyhow::{bail, Context, Result};
use std::path::Path;

// Retained for recognizing legacy saved selections, never offered for new runs.
pub const PRIVATE_MODEL: &str = "glm-5.3-flash-reap50-iq3m";

/// Breaker identity of the gateway auto-route (`intelligent` mode). This is
/// the screenpipe cloud gateway picking the model per request — it is NOT a
/// downstream model id, so it must never be confused with one.
pub const AUTO_ROUTE_IDENTITY: &str = "auto::screenpipe";

/// The persisted Workflows AI destination as (breaker identity, preset).
///
/// `intelligent` maps to the gateway auto-route identity
/// [`AUTO_ROUTE_IDENTITY`]; `preset:<id>` resolves to the concrete exact
/// identity of the saved preset. The identity is what the circuit breaker
/// admits and what dispatch must verify against, so the two cannot drift.
pub fn selected_destination() -> Result<(String, ResolvedPreset)> {
    read_destination(&crate::paths::default_screenpipe_data_dir())
}

/// [`selected_destination`] against an explicit data directory (the parent of
/// `pipes/`), so the pipes layer and tests resolve the same file the run will
/// dispatch on.
pub fn selected_destination_at(base: &Path) -> Result<(String, ResolvedPreset)> {
    read_destination(base)
}

/// The persisted Workflows AI preset alone. Delegates to
/// [`selected_destination`] so the preset and its breaker identity can never
/// drift apart.
pub fn selected_provider() -> Result<ResolvedPreset> {
    read_destination(&crate::paths::default_screenpipe_data_dir()).map(|(_, preset)| preset)
}

/// [`selected_provider`] against an explicit data directory.
pub fn selected_provider_at(base: &Path) -> Result<ResolvedPreset> {
    read_destination(base).map(|(_, preset)| preset)
}

fn read_destination(base: &Path) -> Result<(String, ResolvedPreset)> {
    let text = match std::fs::read_to_string(base.join("workflows-model.json")) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            "{\"mode\":\"intelligent\"}".into()
        }
        Err(error) => return Err(error.into()),
    };
    let value: serde_json::Value = serde_json::from_str(&text)?;
    match value["mode"].as_str() {
        Some("intelligent") => Ok((
            AUTO_ROUTE_IDENTITY.to_string(),
            ResolvedPreset {
                model: "auto".into(),
                provider: Some("screenpipe".into()),
                url: None,
                api_key: None,
                prompt: None,
                executor: None,
                executor_config: None,
            },
        )),
        Some("private") => bail!("model_retired: Private AI is no longer available. Choose another AI model. No request was sent to another provider."),
        Some(mode) if mode.starts_with("preset:") && !mode[7..].trim().is_empty() => {
            let (identity, preset) =
                resolve_preset_with_identity(&base.join("pipes"), mode[7..].trim(), true)
                    .context("Your Workflows AI preset is unavailable. Choose an AI preset again.")?;
            // "acp" resolves through resolve_preset_with_identity with executor
            // "acp" and executor_config = acpAgent, which the pipe scheduler and
            // Pi runtime already consume — the frontend offers ACP presets in
            // Workflows (lib/workflows/model-provider.ts), so the server-side
            // gate must match.
            if preset.model.trim().is_empty()
                || !matches!(
                    preset.provider.as_deref(),
                    Some(
                        "screenpipe"
                            | "openai"
                            | "openai-chatgpt"
                            | "anthropic"
                            | "mistral"
                            | "custom"
                            | "ollama"
                            | "acp"
                    )
                )
            {
                bail!("Your Workflows AI preset is unsupported. Choose an AI preset again.");
            }
            if preset.provider.as_deref() == Some("screenpipe")
                && matches!(preset.model.to_ascii_lowercase().as_str(), "glm-5.3-flash-reap50-iq3m" | "gemma4-e4b" | "gemma4-e2b")
            {
                bail!("model_retired: This confidential AI preset is retired. Choose another AI preset.");
            }
            Ok((identity, preset))
        }
        _ => bail!("The saved Workflows AI choice is invalid. Choose an AI preset again."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_private_selection_and_rejects_corrupt_preferences() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("workflows-model.json");
        assert_eq!(read_destination(dir.path()).unwrap().1.model, "auto");
        std::fs::write(&path, r#"{"mode":"private"}"#).unwrap();
        assert!(read_destination(dir.path())
            .err()
            .unwrap()
            .to_string()
            .contains("no longer available"));
        for invalid in ["{", r#"{"mode":"custom"}"#, r#"{"mode":"preset:"}"#, "null"] {
            std::fs::write(&path, invalid).unwrap();
            assert!(read_destination(dir.path()).is_err());
        }
    }

    #[test]
    fn intelligent_maps_to_gateway_auto_route_identity() {
        let dir = tempfile::tempdir().unwrap();
        // Missing file defaults to intelligent.
        let (identity, preset) = read_destination(dir.path()).unwrap();
        assert_eq!(identity, AUTO_ROUTE_IDENTITY);
        assert_eq!(identity, "auto::screenpipe");
        assert_eq!(preset.model, "auto");
        assert_eq!(preset.provider.as_deref(), Some("screenpipe"));
        // Explicit intelligent mode is the same route.
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"intelligent"}"#,
        )
        .unwrap();
        let (identity, _) = read_destination(dir.path()).unwrap();
        assert_eq!(identity, "auto::screenpipe");
    }

    #[test]
    fn resolves_exact_current_preset_and_never_falls_back_to_cloud() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"preset:default"}"#,
        )
        .unwrap();
        let store = dir.path().join("store.bin");
        std::fs::write(&store, r#"{"settings":{"aiPresets":[
            {"id":"chat","provider":"screenpipe-cloud","model":"auto","defaultPreset":true},
            {"id":"default","provider":"custom","model":"my-model","url":"http://localhost:1234/v1","apiKey":"fixture-key"}
        ]}}"#).unwrap();
        let (identity, preset) = read_destination(dir.path()).unwrap();
        assert_eq!(identity, "default", "exact preset keys its concrete id");
        assert_eq!(preset.model, "my-model");
        assert_eq!(preset.provider.as_deref(), Some("custom"));
        assert_eq!(preset.url.as_deref(), Some("http://localhost:1234/v1"));
        assert_eq!(preset.api_key.as_deref(), Some("fixture-key"));
        std::fs::write(&store, r#"{"settings":{"aiPresets":[]}}"#).unwrap();
        assert!(read_destination(dir.path()).is_err());
        std::fs::remove_file(&store).unwrap();
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"preset:chat"}"#,
        )
        .unwrap();
        assert!(read_destination(dir.path()).is_err());
        assert!(
            !store.exists(),
            "exact selection must not recreate cloud presets"
        );
    }

    #[test]
    fn selected_provider_delegates_to_the_same_destination() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"preset:default"}"#,
        )
        .unwrap();
        let store = dir.path().join("store.bin");
        std::fs::write(&store, r#"{"settings":{"aiPresets":[
            {"id":"default","provider":"custom","model":"my-model","url":"http://localhost:1234/v1"}
        ]}}"#).unwrap();
        let (identity, preset) = read_destination(dir.path()).unwrap();
        let delegated = selected_provider_at(dir.path()).unwrap();
        assert_eq!(identity, "default");
        assert_eq!(delegated.model, preset.model);
        assert_eq!(delegated.provider, preset.provider);
        assert_eq!(delegated.url, preset.url);
        // intelligent delegates too, keyed to the gateway auto-route.
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"intelligent"}"#,
        )
        .unwrap();
        let (identity, preset) = read_destination(dir.path()).unwrap();
        assert_eq!(identity, "auto::screenpipe");
        assert_eq!(selected_provider_at(dir.path()).unwrap().model, preset.model);
    }

    #[test]
    fn accepts_saved_acp_preset_and_still_rejects_unknown_provider() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("workflows-model.json"),
            r#"{"mode":"preset:vibe"}"#,
        )
        .unwrap();
        let store = dir.path().join("store.bin");
        // ACP preset: resolve_preset_with_identity maps provider "acp" to
        // executor "acp" with executor_config = acpAgent; the allowlist must
        // admit it.
        std::fs::write(&store, r#"{"settings":{"aiPresets":[
            {"id":"vibe","provider":"acp","model":"vibe-acp","acpAgent":{"id":"vibe-acp","config":{}}}
        ]}}"#).unwrap();
        let (identity, preset) = read_destination(dir.path()).unwrap();
        assert_eq!(identity, "vibe");
        assert_eq!(preset.provider.as_deref(), Some("acp"));
        assert_eq!(preset.executor.as_deref(), Some("acp"));
        assert_eq!(preset.model, "vibe-acp");
        assert_eq!(
            preset.executor_config.as_ref().and_then(|c| c.get("id")).and_then(|v| v.as_str()),
            Some("vibe-acp")
        );

        // Negative case that reaches the allowlist: a preset whose provider does
        // not map to a known pipe provider resolves with provider None (resolve
        // keeps the non-empty model), so the provider check — not the model
        // check — is what must reject it.
        std::fs::write(&store, r#"{"settings":{"aiPresets":[
            {"id":"vibe","provider":"bogus","model":"some-model"}
        ]}}"#).unwrap();
        let err = read_destination(dir.path()).err().unwrap();
        assert!(
            err.to_string().contains("unsupported"),
            "unknown provider must still bail as unsupported, got: {err:#}"
        );
    }
}
