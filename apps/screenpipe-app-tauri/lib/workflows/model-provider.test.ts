// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com
import { beforeEach, expect, it, vi } from "vitest";
import type { AIPreset, PiProviderConfig } from "@/lib/utils/tauri";
const store = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock("@/lib/hooks/use-settings", () => ({ getStore: async () => store }));
import { resolveWorkflowProvider, supportsWorkflowPreset } from "./model-provider";
const base = {
  provider: "screenpipe-cloud",
  model: "auto",
  systemPrompt: "Workflow rules",
  allowedTools: ["read"],
  maxTokens: 1000,
} as PiProviderConfig;
const custom = {
  id: "Clinic model",
  provider: "custom",
  model: "my-model",
  url: "http://localhost:1234/v1",
  apiKey: "fixture-key",
  prompt: "Prefer concise answers",
  maxContextChars: 64000,
  maxTokens: 2000,
  defaultPreset: false,
} as AIPreset;
beforeEach(() => {
  store.get.mockResolvedValue({ aiPresets: [custom] });
});
it("uses the exact saved endpoint and credentials while retaining workflow permissions", async () => {
  expect(
    await resolveWorkflowProvider("preset:Clinic model", base),
  ).toMatchObject({
    provider: "custom",
    model: "my-model",
    url: custom.url,
    apiKey: "fixture-key",
    allowedTools: ["read"],
    maxContextChars: 64000,
    maxTokens: 2000,
    systemPrompt: "Workflow rules\n\nPrefer concise answers",
    backend: null,
  });
});
it("reads edited presets again for the next run", async () => {
  await resolveWorkflowProvider("preset:Clinic model", base);
  store.get.mockResolvedValue({
    aiPresets: [{ ...custom, model: "new-model", apiKey: "new-fixture-key" }],
  });
  expect(
    await resolveWorkflowProvider("preset:Clinic model", base),
  ).toMatchObject({ model: "new-model", apiKey: "new-fixture-key" });
});
it("does not use the chat default or cloud when the saved preset is deleted", async () => {
  store.get.mockResolvedValue({
    aiPresets: [{ ...custom, id: "Other", defaultPreset: true }],
  });
  await expect(
    resolveWorkflowProvider("preset:Clinic model", base),
  ).rejects.toThrow("missing or unsupported");
});
it("rejects an ACP preset with no agent config", async () => {
  store.get.mockResolvedValue({ aiPresets: [{ ...custom, provider: "acp" }] });
  await expect(
    resolveWorkflowProvider("preset:Clinic model", base),
  ).rejects.toThrow("missing or unsupported");
});
it("routes the saved mistral vibe ACP preset through Pi's ACP backend, with no rollout flag consulted", async () => {
  // The saved preset carries the catalog's auto-generated name ("mistral
  // vibe" for vibe-acp). resolveWorkflowProvider lives in a module that
  // imports no PostHog/rollout code, so this mapping holds with every flag
  // off — the flags gate only NEW picker choices (workflow-model-selector's
  // presetFilter), never resolution of an already-saved preset. This test
  // locks the mapping; it does not by itself prove flags are never consulted.
  const vibe = {
    ...custom,
    id: "mistral vibe",
    provider: "acp",
    model: "vibe-acp",
    acpAgent: { id: "vibe-acp" },
  } as AIPreset;
  store.get.mockResolvedValue({ aiPresets: [vibe] });
  expect(
    await resolveWorkflowProvider("preset:mistral vibe", base),
  ).toMatchObject({
    backend: "acp",
    acpAgent: { id: "vibe-acp" },
    provider: "acp",
    model: "vibe-acp",
    url: "",
    apiKey: null,
    allowedTools: ["read"],
    maxContextChars: 64000,
    maxTokens: 2000,
    systemPrompt: "Workflow rules\n\nPrefer concise answers",
  });
});
it("falls back to the adapter id when an ACP preset has no model", async () => {
  store.get.mockResolvedValue({
    aiPresets: [
      {
        ...custom,
        provider: "acp",
        model: "",
        acpAgent: { id: "vibe-acp" },
      } as AIPreset,
    ],
  });
  expect(
    await resolveWorkflowProvider("preset:Clinic model", base),
  ).toMatchObject({ backend: "acp", model: "vibe-acp" });
});
it("rejects an ACP preset whose adapter is not in the catalog", async () => {
  store.get.mockResolvedValue({
    aiPresets: [
      {
        ...custom,
        provider: "acp",
        model: "vibe-acp",
        acpAgent: { id: "not-a-real-agent" },
      } as AIPreset,
    ],
  });
  await expect(
    resolveWorkflowProvider("preset:Clinic model", base),
  ).rejects.toThrow("missing or unsupported");
});
it("accepts ACP presets in supportsWorkflowPreset and still excludes retired hosted presets", () => {
  expect(
    supportsWorkflowPreset({
      ...custom,
      provider: "acp",
      model: "vibe-acp",
      acpAgent: { id: "vibe-acp" },
    } as AIPreset),
  ).toBe(true);
  expect(supportsWorkflowPreset(custom)).toBe(true);
  expect(
    supportsWorkflowPreset({
      ...custom,
      provider: "screenpipe-cloud",
      model: "glm-5.3-flash-reap50-iq3m",
    }),
  ).toBe(false);
});
it("clears custom credentials when switching back to a built-in choice", async () => {
  expect(
    await resolveWorkflowProvider("intelligent", {
      ...base,
      apiKey: "old-fixture-key",
      url: custom.url,
    }),
  ).toMatchObject({ provider: "screenpipe-cloud", apiKey: null, url: "" });
});

it("rejects retired confidential choices while allowing the same model on a custom provider",async()=>{
 await expect(resolveWorkflowProvider("private",base)).rejects.toThrow("no longer available");
 store.get.mockResolvedValue({aiPresets:[{...custom,provider:"screenpipe-cloud",model:"glm-5.3-flash-reap50-iq3m"}]});
 await expect(resolveWorkflowProvider("preset:Clinic model",base)).rejects.toThrow("missing or unsupported");
 store.get.mockResolvedValue({aiPresets:[{...custom,model:"glm-5.3-flash-reap50-iq3m"}]});
 expect(await resolveWorkflowProvider("preset:Clinic model",base)).toMatchObject({provider:"custom",model:"glm-5.3-flash-reap50-iq3m"});
});
