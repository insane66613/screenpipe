// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

import { afterEach, describe, expect, it, vi } from "vitest";

import { isWorkflowsRolloutEnabled } from "./rollout";

describe("workflows rollout flag", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("requires the account flag in release builds", () => {
    // The dev billing bypass must be off for the release-path test —
    // .env.local can enable it in a dev checkout.
    vi.stubEnv("TAURI_ENV_DEBUG", "false");
    vi.stubEnv("NEXT_PUBLIC_SCREENPIPE_DEV_BILLING_BYPASS", "false");
    vi.stubEnv("NEXT_PUBLIC_SCREENPIPE_E2E", "false");

    expect(isWorkflowsRolloutEnabled(true)).toBe(true);
    expect(isWorkflowsRolloutEnabled(false)).toBe(false);
    expect(isWorkflowsRolloutEnabled(undefined)).toBe(false);
  });

  it("is always enabled in dev builds (billing bypass), matching the native dev bypass", () => {
    vi.stubEnv("TAURI_ENV_DEBUG", "true");

    expect(isWorkflowsRolloutEnabled(true)).toBe(true);
    expect(isWorkflowsRolloutEnabled(false)).toBe(true);
    expect(isWorkflowsRolloutEnabled(undefined)).toBe(true);
  });
});
