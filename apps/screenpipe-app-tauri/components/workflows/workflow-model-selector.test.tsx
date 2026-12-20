// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com
import {render,waitFor,screen,cleanup} from "@testing-library/react";
import {expect,it,vi,afterEach,beforeEach} from "vitest";
const captured=vi.hoisted(()=>({props:null as any}));
const pref=vi.hoisted(()=>({mode:"intelligent" as string,save:vi.fn()}));
const acp=vi.hoisted(()=>({enabled:false,adapters:[] as Array<{id:string}>}));
vi.mock("@/components/rewind/ai-presets-selector",()=>({AIPresetsSelector:(props:any)=>{captured.props=props;return <button>{props.selectionLabel}</button>}}));
vi.mock("@/lib/workflows/model-choice",()=>({workflowModelPreference:{load:async()=>pref.mode,save:pref.save}}));
vi.mock("@/lib/hooks/use-managed-policy",()=>({useManagedPolicy:()=>({isManagedDeployment:false,policy:{}})}));
vi.mock("@/lib/acp-rollout",()=>({
  useAcpRolloutEnabled:()=>acp.enabled,
  useSelectableAcpAdapters:()=>acp.adapters,
}));
import {WorkflowModelSelector} from "./workflow-model-selector";
afterEach(cleanup);
beforeEach(()=>{
  pref.mode="intelligent";
  pref.save.mockClear();
  acp.enabled=false;
  acp.adapters=[];
  captured.props=null;
});
const vibePreset=(id:string)=>({id,provider:"acp",model:"vibe-acp",acpAgent:{id:"vibe-acp"}});
it("offers Intelligent and custom presets without Private",async()=>{
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.builtinOptions.map((o:any)=>o.id)).toEqual(["workflow-intelligent"]));
 expect(captured.props.presetFilter({provider:"screenpipe-cloud",model:"glm-5.3-flash-reap50-iq3m"})).toBe(false);
 expect(captured.props.presetFilter({provider:"custom",model:"glm-5.3-flash-reap50-iq3m"})).toBe(true);
});
it("labels a legacy saved Private selection as retired without saving a replacement",async()=>{
 const save=vi.fn();render(<WorkflowModelSelector preference={{load:async()=>"private",save}}/>);
 await waitFor(()=>expect(screen.getByRole("button")).toHaveTextContent("Private (retired)"));
 expect(save).not.toHaveBeenCalled();
});
it("offers an ACP preset when the rollout is on and its adapter is selectable",async()=>{
 acp.enabled=true;
 acp.adapters=[{id:"vibe-acp"}];
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.presetFilter).toBeDefined());
 expect(captured.props.presetFilter(vibePreset("vibe"))).toBe(true);
});
it("hides ACP presets while the rollout gate is off",async()=>{
 acp.enabled=false;
 acp.adapters=[{id:"vibe-acp"}];
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.presetFilter).toBeDefined());
 expect(captured.props.presetFilter(vibePreset("vibe"))).toBe(false);
});
it("keeps only the exact saved ACP preset visible when its adapter flag is off",async()=>{
 acp.enabled=true;
 acp.adapters=[{id:"pi-acp"}]; // vibe-acp's per-agent flag is off
 pref.mode="preset:saved-vibe";
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.controlledPresetId).toBe("saved-vibe"));
 expect(captured.props.presetFilter(vibePreset("saved-vibe"))).toBe(true);
 expect(captured.props.presetFilter(vibePreset("other-vibe"))).toBe(false);
});
it("keeps a saved ACP preset visible and selected with every rollout flag off",async()=>{
 // Regression for the picker's presetFilter and controlled selection under
 // disabled rollout inputs (the rollout hooks are mocked in this file; this
 // is not a rendered-picker or PostHog integration test). It fails on the old
 // ordering, where the top-level gate ran before the saved-preset exception,
 // and locks the intent: flags gate NEW choices only, never a saved preset.
 acp.enabled=false;
 acp.adapters=[];
 pref.mode="preset:mistral vibe";
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.controlledPresetId).toBe("mistral vibe"));
 expect(captured.props.presetFilter(vibePreset("mistral vibe"))).toBe(true);
 expect(captured.props.presetFilter(vibePreset("other-vibe"))).toBe(false);
});
it("hides ACP preset row actions but keeps them for model presets",async()=>{
 render(<WorkflowModelSelector/>);
 await waitFor(()=>expect(captured.props.hidePresetActions).toBeDefined());
 expect(captured.props.hidePresetActions({id:"v",provider:"acp"})).toBe(true);
 expect(captured.props.hidePresetActions({id:"c",provider:"custom"})).toBe(false);
});
