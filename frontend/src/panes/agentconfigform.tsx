import { useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Cpu,
  Eye,
  EyeOff,
  Network,
  Plus,
  Sparkles,
  Wrench,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useApp } from "@/state/appcontext";
import type { AgentSpec } from "@/types";

// Tolerant of null/undefined inputs: a spec persisted before a list column existed comes back with
// that field as null (e.g. seeded agents with skills=null), and comparing it must not throw.
const sameSet = (a: string[] | null | undefined, b: string[] | null | undefined) => {
  const x = a ?? [];
  const y = b ?? [];
  return x.length === y.length && [...x].sort().join() === [...y].sort().join();
};

function toggle(list: string[], name: string): string[] {
  return list.includes(name) ? list.filter((n) => n !== name) : [...list, name];
}

/** A labelled group of checkboxes (tools / skills / recipients). */
function CheckGroup({
  icon: Icon,
  label,
  options,
  selected,
  onToggle,
  describe,
  empty,
}: {
  icon: typeof Wrench;
  label: string;
  options: string[];
  selected: string[];
  onToggle: (name: string) => void;
  describe?: (name: string) => string;
  empty?: string;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground">
        <Icon className="size-3 shrink-0" />
        {label}
      </div>
      {options.length === 0 ? (
        <p className="text-[10px] text-muted-foreground/70">{empty ?? "None available."}</p>
      ) : (
        <div className="flex flex-wrap gap-x-3 gap-y-1">
          {options.map((name) => (
            <label
              key={name}
              className="flex cursor-pointer items-center gap-1.5 text-[11px]"
              title={describe?.(name)}
            >
              <input
                type="checkbox"
                className="size-3 accent-primary"
                checked={selected.includes(name)}
                onChange={() => onToggle(name)}
              />
              {name}
            </label>
          ))}
        </div>
      )}
    </div>
  );
}

/** The stateful form body — role/tools/skills/recipients/instructions with dirty-tracked Save.
 *  Rendered by the keyed wrapper below, which remounts it whenever `agent` changes identity. */
function AgentConfigFormInner({
  agent,
  onError,
}: {
  agent: AgentSpec;
  onError?: (msg: string) => void;
}) {
  const { config, skills, agents, updateAgent } = useApp();
  const toolGroups = Object.keys(config?.tool_groups ?? {});
  const libraryNames = skills.map((s) => s.name);
  const otherAgents = agents.filter((a) => a.agent_id !== agent.agent_id).map((a) => a.name);

  // Frozen at mount — NOT the live `agent` prop. This component only remounts (via the wrapper's
  // `agent_id + updated_at` key) on a REAL server-side change; a same-identity prop update (e.g. the
  // org chart granting a chart edge on this agent via drag-connect, which patches `recipients`
  // in-place without bumping `updated_at`) must not move this baseline. If it did, both the dirty
  // check and Save's diff below would compare against post-drag data: dirty would misfire from an
  // edit the user never made, and Save would resend the sheet's now-stale `recipients`, silently
  // reverting the chart-granted edge.
  const original = useRef(agent);

  const [role, setRole] = useState(original.current.role);
  const [instructions, setInstructions] = useState(original.current.instructions);
  // Normalize on read: a null list field (legacy/seeded specs) would otherwise break the checkbox
  // groups' `.includes` and the dirty comparison below.
  const [tools, setTools] = useState<string[]>(original.current.tools ?? []);
  const [skl, setSkl] = useState<string[]>(original.current.skills ?? []);
  const [recipients, setRecipients] = useState<string[]>(original.current.recipients ?? []);
  // Same tolerance as the list fields above: a spec persisted before these columns existed comes
  // back with them undefined/null, so normalize to their defaults on read.
  const [examples, setExamples] = useState(original.current.examples ?? "");
  const [visibility, setVisibility] = useState<"user_facing" | "internal">(
    original.current.output_visibility ?? "user_facing"
  );
  const [model, setModel] = useState(original.current.model ?? "");
  const [examplesOpen, setExamplesOpen] = useState(!!(original.current.examples ?? "").trim());

  const dirty =
    role !== original.current.role ||
    instructions !== original.current.instructions ||
    !sameSet(tools, original.current.tools) ||
    !sameSet(skl, original.current.skills) ||
    !sameSet(recipients, original.current.recipients) ||
    examples !== (original.current.examples ?? "") ||
    visibility !== (original.current.output_visibility ?? "user_facing") ||
    model !== (original.current.model ?? "");

  const save = async () => {
    // Only the fields the user actually touched (diffed against the frozen mount snapshot, not the
    // live prop) — an untouched field is omitted entirely, so a role-only save can never carry a
    // stale `recipients` back over a concurrent chart edit (the backend PATCH is already partial,
    // api.py's model_fields_set — omission, not the old value, is what protects the other field).
    const patch: Partial<Omit<AgentSpec, "agent_id" | "name">> = {};
    if (role !== original.current.role) patch.role = role;
    if (instructions !== original.current.instructions) patch.instructions = instructions;
    if (!sameSet(tools, original.current.tools)) patch.tools = tools;
    if (!sameSet(skl, original.current.skills)) patch.skills = skl;
    if (!sameSet(recipients, original.current.recipients)) patch.recipients = recipients;
    if (examples !== (original.current.examples ?? "")) patch.examples = examples;
    if (visibility !== (original.current.output_visibility ?? "user_facing"))
      patch.output_visibility = visibility;
    if (model !== (original.current.model ?? "")) patch.model = model;
    if (Object.keys(patch).length === 0) return;

    const ok = await updateAgent(agent.agent_id, patch);
    if (ok) {
      // Re-baseline the fields we just saved so dirty/Save reflect the new committed values
      // immediately (this component won't remount for an optimistic client-side patch, since
      // updateAgent's optimistic apply doesn't bump `updated_at`).
      original.current = { ...original.current, ...patch };
    } else {
      onError?.(`Could not save ${agent.name}`);
    }
  };

  return (
    <div className="space-y-2">
      <input
        value={role}
        onChange={(e) => setRole(e.target.value)}
        placeholder="One-line role"
        className="h-7 w-full rounded-md border border-input bg-background px-2 text-xs outline-none focus-visible:ring-1 focus-visible:ring-ring"
      />
      <CheckGroup
        icon={Wrench}
        label="Tools"
        options={toolGroups}
        selected={tools}
        onToggle={(n) => setTools((t) => toggle(t, n))}
        describe={(n) => config?.tool_groups?.[n] ?? ""}
      />
      <CheckGroup
        icon={Sparkles}
        label="Skills"
        options={libraryNames}
        selected={skl}
        onToggle={(n) => setSkl((s) => toggle(s, n))}
        describe={(n) => skills.find((s) => s.name === n)?.description ?? ""}
        empty="No skills in your library — install some from the marketplace."
      />
      <CheckGroup
        icon={Network}
        label="Can message"
        options={otherAgents}
        selected={recipients}
        onToggle={(n) => setRecipients((r) => toggle(r, n))}
        empty="No other agents to message."
      />
      <div className="space-y-1">
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground">
          <Eye className="size-3 shrink-0" />
          Output visibility
        </div>
        <div className="flex items-center gap-1 rounded-lg border border-border bg-muted/30 p-0.5">
          <button
            type="button"
            onClick={() => setVisibility("user_facing")}
            title="Conversation-facing"
            aria-pressed={visibility === "user_facing"}
            className={cn(
              "flex flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-colors",
              visibility === "user_facing"
                ? "bg-background text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Eye className="size-3" />
            Conversation-facing
          </button>
          <button
            type="button"
            onClick={() => setVisibility("internal")}
            title="Internal"
            aria-pressed={visibility === "internal"}
            className={cn(
              "flex flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-colors",
              visibility === "internal"
                ? "bg-background text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <EyeOff className="size-3" />
            Internal
          </button>
        </div>
      </div>
      <div className="space-y-1">
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground">
          <Cpu className="size-3 shrink-0" />
          Model
        </div>
        <select
          value={model}
          onChange={(e) => setModel(e.target.value)}
          className="h-7 w-full rounded-md border border-input bg-background px-2 text-xs outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <option value="">Inherit conversation model</option>
          {(config?.models ?? []).map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
      </div>
      <div className="space-y-1">
        <button
          type="button"
          onClick={() => setExamplesOpen((o) => !o)}
          className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground hover:text-foreground"
        >
          {examplesOpen ? (
            <ChevronDown className="size-3.5 shrink-0" />
          ) : (
            <ChevronRight className="size-3.5 shrink-0" />
          )}
          Examples
        </button>
        {examplesOpen && (
          <Textarea
            value={examples}
            onChange={(e) => setExamples(e.target.value)}
            placeholder="Few-shot examples appended to this agent's prompt — show ideal exchanges"
            className="max-h-40 min-h-[64px] resize-y text-[11px]"
          />
        )}
      </div>
      <Textarea
        value={instructions}
        onChange={(e) => setInstructions(e.target.value)}
        placeholder="System prompt for this specialist…"
        className="max-h-40 min-h-[64px] resize-y text-[11px]"
      />
      <div className="flex justify-end">
        <Button size="sm" className="h-7 text-xs" disabled={!dirty} onClick={save}>
          Save
        </Button>
      </div>
    </div>
  );
}

/** The editable body of an agent's config: role, Tools/Skills/Can-message checkboxes, instructions,
 *  and a dirty-tracked Save. Used by the roster list (one instance per agent) and by the org-chart
 *  dialog's side sheet (one mounted instance reused across node clicks — hence the identity key).
 *  `onError`: optional failure callback (e.g. the org chart's inline error strip); the roster list
 *  passes nothing and keeps its old silent-log-only behaviour. */
export function AgentConfigForm({
  agent,
  onError,
}: {
  agent: AgentSpec;
  onError?: (msg: string) => void;
}) {
  return (
    <AgentConfigFormInner
      key={agent.agent_id + (agent.updated_at ?? "")}
      agent={agent}
      onError={onError}
    />
  );
}

export function NewAgentForm({
  onCreated,
  onError,
  defaultOpen,
}: {
  onCreated?: () => void;
  /** Optional failure callback for the create call; the roster list passes nothing (old UX: the
   *  error is just logged in AppContext, the form stays open). */
  onError?: (msg: string) => void;
  /** Start with the fields already expanded instead of the collapsed "+ New agent" button — for a
   *  caller (the org chart) whose OWN button already serves as the single click that opens this
   *  form, so a second click to open the fields would be a redundant/confusing double-click. */
  defaultOpen?: boolean;
}) {
  const { createAgent } = useApp();
  const [open, setOpen] = useState(defaultOpen ?? false);
  const [name, setName] = useState("");
  const [role, setRole] = useState("");
  const [instructions, setInstructions] = useState("");
  const [saving, setSaving] = useState(false);

  const nameValid = /^[a-z][a-z0-9-]{1,39}$/.test(name);
  const reset = () => {
    setName("");
    setRole("");
    setInstructions("");
    setOpen(false);
  };
  const create = async () => {
    if (!nameValid || !role.trim() || !instructions.trim()) return;
    setSaving(true);
    try {
      await createAgent({
        name,
        role,
        instructions,
        tools: ["web", "documents"],
        skills: [],
        recipients: [],
        examples: "",
        output_visibility: "user_facing",
        model: "",
      });
      reset();
      onCreated?.();
    } catch {
      // error already logged in AppContext (createAgent rethrows after logging); keep the form open
      onError?.(`Could not create agent "${name}"`);
    } finally {
      setSaving(false);
    }
  };

  if (!open) {
    return (
      <Button
        variant="outline"
        size="sm"
        className="w-full gap-1 text-xs"
        onClick={() => setOpen(true)}
      >
        <Plus className="size-3.5" />
        New agent
      </Button>
    );
  }
  return (
    <div className="space-y-2 rounded-lg border border-dashed border-border p-2">
      <input
        value={name}
        onChange={(e) => setName(e.target.value.toLowerCase())}
        placeholder="kebab-name (e.g. market-researcher)"
        className="h-7 w-full rounded-md border border-input bg-background px-2 text-xs outline-none focus-visible:ring-1 focus-visible:ring-ring"
      />
      <input
        value={role}
        onChange={(e) => setRole(e.target.value)}
        placeholder="One-line role"
        className="h-7 w-full rounded-md border border-input bg-background px-2 text-xs outline-none focus-visible:ring-1 focus-visible:ring-ring"
      />
      <Textarea
        value={instructions}
        onChange={(e) => setInstructions(e.target.value)}
        placeholder="System prompt…"
        className="max-h-40 min-h-[56px] resize-y text-[11px]"
      />
      <div className="flex justify-end gap-2">
        <Button variant="ghost" size="sm" className="h-7 text-xs" onClick={reset} disabled={saving}>
          Cancel
        </Button>
        <Button
          size="sm"
          className="h-7 text-xs"
          onClick={create}
          disabled={saving || !nameValid || !role.trim() || !instructions.trim()}
        >
          Create
        </Button>
      </div>
    </div>
  );
}
