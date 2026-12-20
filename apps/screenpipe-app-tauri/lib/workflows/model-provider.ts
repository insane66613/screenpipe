// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

import { isRetiredHostedPreset, RETIRED_ENCLAVE_MESSAGE } from "@/lib/retired-enclave-models";
import {
  WORKFLOW_MODELS,
  type WorkflowModelMode,
} from "@screenpipe/workflows-ui";
import { getStore } from "@/lib/hooks/use-settings";
import { applyResolvedModelLimits } from "@/lib/model-metadata";
import { ACP_ADAPTERS } from "@/lib/utils/preset-appearance";
import type { AIPreset, PiProviderConfig } from "@/lib/utils/tauri";

// Workflows runs on the Pi tool/event contract. ACP presets are model presets
// here too: they route through Pi's ACP backend (backend: "acp"), the same
// config shape chat and meeting summaries use.
export const supportsWorkflowPreset = (preset: AIPreset) =>
  [
    "screenpipe-cloud",
    "openai",
    "openai-chatgpt",
    "anthropic",
    "mistral",
    "custom",
    "native-ollama",
    "pi",
    "acp",
  ].includes(preset.provider) && !isRetiredHostedPreset(preset);

/** An ACP preset resolves only when its adapter is in the catalog
 *  (crates/screenpipe-core/assets/acp/agents.json plus the custom entry).
 *  Unknown ids fail closed here instead of reaching the Pi runtime. */
const isKnownAcpAdapter = (id: string | null | undefined) =>
  !!id && ACP_ADAPTERS.some((adapter) => adapter.id === id);

export async function resolveWorkflowProvider(
  mode: WorkflowModelMode,
  config: PiProviderConfig,
): Promise<PiProviderConfig> {
  if (mode === "private") throw new Error(RETIRED_ENCLAVE_MESSAGE);
  if (mode === "intelligent") {
    return {
      ...config,
      provider: "screenpipe-cloud",
      model: WORKFLOW_MODELS[mode].model,
      url: "",
      apiKey: null,
      acpAgent: null,
      backend: null,
      maxContextChars: null,
    };
  }
  const settings = await (
    await getStore()
  ).get<{ aiPresets?: AIPreset[] }>("settings");
  const selected = settings?.aiPresets?.find(
    (preset) => preset.id === mode.slice(7),
  );
  const isAcp = selected?.provider === "acp";
  if (
    !selected ||
    !supportsWorkflowPreset(selected) ||
    (isAcp
      ? !isKnownAcpAdapter(selected.acpAgent?.id)
      : !selected.model?.trim())
  ) {
    throw new Error(
      "Your Workflows AI preset is missing or unsupported. Choose an AI preset again.",
    );
  }
  const preset = applyResolvedModelLimits(selected);
  if (preset.provider === "acp") {
    // Route through Pi's ACP backend, mirroring chat's provider config shape
    // (lib/first-run/summarize-with-ai.ts). Rollout and per-agent flags gate
    // new choices in the picker; an existing saved preset keeps resolving.
    return {
      ...config,
      backend: "acp",
      acpAgent: preset.acpAgent ?? null,
      provider: "acp",
      model: preset.model || preset.acpAgent?.id || "",
      url: "",
      apiKey: null,
      maxContextChars: preset.maxContextChars,
      maxTokens: preset.maxTokens ?? config.maxTokens,
      systemPrompt: [config.systemPrompt, preset.prompt]
        .filter(Boolean)
        .join("\n\n"),
    };
  }
  return {
    ...config,
    provider: preset.provider === "pi" ? "screenpipe-cloud" : preset.provider,
    model: preset.model!,
    url: preset.url || "",
    apiKey: preset.apiKey || null,
    maxContextChars: preset.maxContextChars,
    maxTokens: preset.maxTokens ?? config.maxTokens,
    systemPrompt: [config.systemPrompt, preset.prompt]
      .filter(Boolean)
      .join("\n\n"),
    acpAgent: null,
    backend: null,
  };
}
