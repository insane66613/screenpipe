// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com
"use client";
import { useHealthCheck } from "@/lib/hooks/use-health-check";
import { useEffect } from "react";
import { useFeatureFlagEnabled } from "posthog-js/react";
import { isDevBillingBypassEnabled } from "@/lib/app-entitlement";
import { syncWorkflowsRollout, WORKFLOWS_FLAG } from "@/lib/workflows/rollout";

// Unresolved flags are not revocations. Any mounted window with a resolved
// flag can restore the engine grant after a restart, including when home is closed.
export function WorkflowsRolloutSync() {
  const { health, isServerDown } = useHealthCheck();
  const backendReady = !!health && !isServerDown;
  const flag = useFeatureFlagEnabled(WORKFLOWS_FLAG);
  // Dev builds sync the engine grant as enabled regardless of the account
  // flag. Otherwise keep `undefined` (unresolved) as-is — an unresolved flag is
  // not a revocation and must not be written to the engine.
  const enabled = isDevBillingBypassEnabled() ? true : flag;
  useEffect(() => {
    if (typeof enabled !== "boolean" || process.env.NEXT_PUBLIC_SCREENPIPE_WEB_DEV === "mock") return;
    const controller = new AbortController();
    const sync = () => void syncWorkflowsRollout(enabled, controller.signal).catch(() => {});
    sync();
    const retry = setInterval(sync, 30_000);
    return () => { clearInterval(retry); controller.abort(); };
  }, [enabled, backendReady]);
  return null;
}
