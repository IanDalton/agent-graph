import { useMemo, useRef, useState } from "react";
import { Check, ChevronDown, ChevronUp, Loader2, Pencil, TriangleAlert, UserPlus, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useApp } from "@/state/appcontext";
import type { AgentSpec, Step } from "@/types";

type ToolStep = Extract<Step, { kind: "tool" }>;

const INSTRUCTIONS_PREVIEW_LEN = 240;

// --- Parsing --------------------------------------------------------------------------------
// Proposal payloads come from backend/skills/copilot_capability.py's validate_* return dicts
// (see step.tool.result once step.tool.done). While the tool call is still streaming, only
// step.tool.args is available — the raw call arguments, in whichever shape the model produced
// them (some models add an extra `{ args: {...} }` wrapping level, same as parseswarm.ts's
// unwrapArgs). Both shapes are normalized into the same Proposal union below so rendering never
// has to care which source it came from.

interface CreateProposal {
  kind: "create";
  name: string;
  role: string;
  instructions: string;
  tools: string[];
  skills: string[];
  recipients: string[];
  change_description: string;
  /** Few-shot examples appended to the new agent's prompt ("" when unset). */
  examples: string;
  /** "user_facing" (default) or "internal". */
  output_visibility: "user_facing" | "internal";
  /** Per-agent model override label, or "" to inherit the conversation model. */
  model: string;
}

interface UpdateProposal {
  kind: "update";
  /** "" while streaming (only resolved server-side once the tool call completes). */
  agent_id: string;
  name: string;
  changes: Partial<Omit<AgentSpec, "agent_id" | "name">>;
  change_description: string;
}

interface DeleteProposal {
  kind: "delete";
  /** "" while streaming (only resolved server-side once the tool call completes). */
  agent_id: string;
  name: string;
  referenced_by: string[];
  change_description: string;
}

type Proposal = CreateProposal | UpdateProposal | DeleteProposal;

function str(v: unknown): string {
  return typeof v === "string" ? v : "";
}

function strArr(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v != null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

/** Unwrap a tool call's argument/result dict, same defensive shape as parseswarm.ts's
 *  `unwrapArgs`: try the value as-is, then fall back to its nested `args` key. */
function unwrap(raw: unknown): Record<string, unknown> | null {
  const direct = asRecord(raw);
  if (!direct) return null;
  const nested = asRecord(direct.args);
  return nested ?? direct;
}

function kindFromToolName(toolName: string | null): Proposal["kind"] | null {
  if (toolName === "propose_create_agent") return "create";
  if (toolName === "propose_update_agent") return "update";
  if (toolName === "propose_delete_agent") return "delete";
  return null;
}

/** Parse the current step into a normalized Proposal, preferring the settled `result` (once the
 *  tool call is done) and falling back to the in-flight `args` while it's still streaming.
 *
 *  Once `step.tool.done`, `result` is EITHER the validated payload dict (its `kind` matches the
 *  tool that produced it) OR — when the call failed `ModelRetry` validation — a plain error
 *  string/list the model is being asked to correct, never a payload shape. Returning `null` for
 *  that case (rather than a Proposal with every field defaulted) is deliberate: it lets the card
 *  distinguish "nothing to show yet" from "don't render a blank card with Apply enabled". The
 *  in-flight `args` preview (pre-`done`) is unaffected — it has no `kind` field to check and is
 *  rendered best-effort even when mostly empty. */
export function parseProposal(step: ToolStep): Proposal | null {
  const kind = kindFromToolName(step.tool.toolName);
  if (!kind) return null;
  if (step.tool.done) {
    const o = unwrap(step.tool.result);
    if (!o || o.kind !== kind) return null; // ModelRetry failure or a malformed result
    return buildProposal(kind, o);
  }
  return buildProposal(kind, unwrap(step.tool.args) ?? {});
}

function buildProposal(kind: Proposal["kind"], o: Record<string, unknown>): Proposal {
  if (kind === "create") {
    return {
      kind,
      name: str(o.name),
      role: str(o.role),
      instructions: str(o.instructions),
      tools: strArr(o.tools),
      skills: strArr(o.skills),
      recipients: strArr(o.recipients),
      change_description: str(o.change_description),
      examples: str(o.examples),
      output_visibility: str(o.output_visibility) === "internal" ? "internal" : "user_facing",
      model: str(o.model),
    };
  }
  if (kind === "update") {
    const rawChanges = asRecord(o.changes) ?? {};
    const changes: Partial<Omit<AgentSpec, "agent_id" | "name">> = {};
    if ("role" in rawChanges) changes.role = str(rawChanges.role);
    if ("instructions" in rawChanges) changes.instructions = str(rawChanges.instructions);
    if ("tools" in rawChanges) changes.tools = strArr(rawChanges.tools);
    if ("skills" in rawChanges) changes.skills = strArr(rawChanges.skills);
    if ("recipients" in rawChanges) changes.recipients = strArr(rawChanges.recipients);
    if ("examples" in rawChanges) changes.examples = str(rawChanges.examples);
    if ("output_visibility" in rawChanges)
      changes.output_visibility =
        str(rawChanges.output_visibility) === "internal" ? "internal" : "user_facing";
    if ("model" in rawChanges) changes.model = str(rawChanges.model);
    return {
      kind,
      agent_id: str(o.agent_id),
      name: str(o.name),
      changes,
      change_description: str(o.change_description),
    };
  }
  return {
    kind,
    agent_id: str(o.agent_id),
    name: str(o.name),
    referenced_by: strArr(o.referenced_by),
    change_description: str(o.change_description),
  };
}

/** Find the proposal's live target agent in the current roster: by agent_id when known
 *  (post-completion), else by name (works while still streaming, or if the id changed). */
function resolveTarget(
  agents: AgentSpec[],
  agentId: string,
  name: string
): AgentSpec | null {
  if (agentId) {
    const byId = agents.find((a) => a.agent_id === agentId);
    if (byId) return byId;
  }
  return agents.find((a) => a.name === name) ?? null;
}

// --- Stale detection (update proposals) --------------------------------------------------------
// `AgentSpec.updated_at` is NOT a reliable staleness signal here: appcontext.tsx's `updateAgent`
// applies its patch to local state OPTIMISTICALLY and never stamps a fresh `updated_at` on it
// (deliberately — see agentconfigform.tsx's `original` ref comment, which depends on an
// in-place-recipients edit NOT bumping `updated_at` so its own dirty-tracking baseline doesn't
// move under it). So editing the same agent elsewhere (Config sheet, or a chart drag-connect)
// while a card is up would never flip `updated_at` and this card would miss it entirely. Instead,
// the baseline freezes the actual field VALUES this card's diff/Apply care about, and staleness is
// a structural comparison against the live agent on every render.

interface FieldSnapshot {
  role: string;
  instructions: string;
  tools: string[];
  skills: string[];
  recipients: string[];
  examples: string;
  outputVisibility: string;
  model: string;
}

function snapshotFields(agent: AgentSpec): FieldSnapshot {
  return {
    role: agent.role,
    instructions: agent.instructions,
    tools: [...(agent.tools ?? [])],
    skills: [...(agent.skills ?? [])],
    recipients: [...(agent.recipients ?? [])],
    examples: agent.examples ?? "",
    outputVisibility: agent.output_visibility ?? "user_facing",
    model: agent.model ?? "",
  };
}

// Order-independent (mirrors agentconfigform.tsx's `sameSet`) — a chart edge grant/revoke can
// reorder `recipients` without changing its membership, which shouldn't itself read as "changed".
function sameStringSet(a: string[], b: string[]): boolean {
  return a.length === b.length && [...a].sort().join(" ") === [...b].sort().join(" ");
}

function sameFields(a: FieldSnapshot | null, b: FieldSnapshot | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.role === b.role &&
    a.instructions === b.instructions &&
    sameStringSet(a.tools, b.tools) &&
    sameStringSet(a.skills, b.skills) &&
    sameStringSet(a.recipients, b.recipients) &&
    a.examples === b.examples &&
    a.outputVisibility === b.outputVisibility &&
    a.model === b.model
  );
}

// --- Presentational bits ----------------------------------------------------------------------

function Chip({ children }: { children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center rounded-full border border-white/10 bg-white/5 px-2 py-0.5 text-[10px]">
      {children}
    </span>
  );
}

function ChipRow({ label, items }: { label: string; items: string[] }) {
  return (
    <div className="space-y-0.5">
      <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
        {label}
      </div>
      {items.length === 0 ? (
        <p className="text-[10px] text-muted-foreground/70">None</p>
      ) : (
        <div className="flex flex-wrap gap-1">
          {items.map((item) => (
            <Chip key={item}>{item}</Chip>
          ))}
        </div>
      )}
    </div>
  );
}

function truncate(text: string, expanded: boolean): { shown: string; truncatable: boolean } {
  if (expanded || text.length <= INSTRUCTIONS_PREVIEW_LEN) {
    return { shown: text, truncatable: text.length > INSTRUCTIONS_PREVIEW_LEN };
  }
  return { shown: `${text.slice(0, INSTRUCTIONS_PREVIEW_LEN)}…`, truncatable: true };
}

/** Collapsible truncated text block (create card): instructions or few-shot examples — same
 *  truncate-with-expand treatment for both. */
function TruncatedTextBlock({ label, text }: { label: string; text: string }) {
  const [expanded, setExpanded] = useState(false);
  const { shown, truncatable } = truncate(text, expanded);
  return (
    <div className="space-y-0.5">
      <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
        {label}
      </div>
      <p className="whitespace-pre-wrap rounded-md bg-white/5 px-2 py-1 text-[11px] text-foreground">
        {shown || "(empty)"}
      </p>
      {truncatable && (
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="flex items-center gap-0.5 text-[10px] text-muted-foreground hover:text-foreground"
        >
          {expanded ? (
            <>
              <ChevronUp className="size-3" /> Show less
            </>
          ) : (
            <>
              <ChevronDown className="size-3" /> Show more
            </>
          )}
        </button>
      )}
    </div>
  );
}

/** One "- old / + new" diff row for an update proposal's changed field. Long text (instructions)
 *  truncates with its own expand toggle; other fields (arrays, short strings) render in full. */
function DiffRow({ label, oldValue, newValue }: { label: string; oldValue: string; newValue: string }) {
  const [expanded, setExpanded] = useState(false);
  const isLong = oldValue.length > INSTRUCTIONS_PREVIEW_LEN || newValue.length > INSTRUCTIONS_PREVIEW_LEN;
  const oldShown = isLong ? truncate(oldValue, expanded).shown : oldValue;
  const newShown = isLong ? truncate(newValue, expanded).shown : newValue;
  return (
    <div className="space-y-0.5">
      <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
        {label}
      </div>
      <p className="whitespace-pre-wrap rounded-md bg-destructive/10 px-2 py-1 text-[11px] text-muted-foreground line-through">
        {oldShown || "(empty)"}
      </p>
      <p className="whitespace-pre-wrap rounded-md bg-emerald-500/10 px-2 py-1 text-[11px] text-emerald-300">
        {newShown || "(empty)"}
      </p>
      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="flex items-center gap-0.5 text-[10px] text-muted-foreground hover:text-foreground"
        >
          {expanded ? (
            <>
              <ChevronUp className="size-3" /> Show less
            </>
          ) : (
            <>
              <ChevronDown className="size-3" /> Show more
            </>
          )}
        </button>
      )}
    </div>
  );
}

function formatValue(value: unknown): string {
  if (Array.isArray(value)) return value.length ? value.join(", ") : "(none)";
  if (typeof value === "string") return value;
  if (value == null) return "";
  return JSON.stringify(value);
}

const FIELD_LABEL: Record<string, string> = {
  role: "Role",
  instructions: "Instructions",
  tools: "Tools",
  skills: "Skills",
  recipients: "Can message",
  examples: "Examples",
  output_visibility: "Visibility",
  model: "Model",
};

// --- Accents ------------------------------------------------------------------------------

const ACCENT: Record<Proposal["kind"], { border: string; bg: string; icon: typeof UserPlus; verb: string }> = {
  create: { border: "border-l-blue-500", bg: "bg-blue-500/5", icon: UserPlus, verb: "Create agent" },
  update: { border: "border-l-amber-500", bg: "bg-amber-500/5", icon: Pencil, verb: "Edit agent" },
  delete: { border: "border-l-red-500", bg: "bg-red-500/5", icon: X, verb: "Delete agent" },
};

// --- The card -------------------------------------------------------------------------------

/** Renders a `propose_*` tool step as an actionable card: a diff/preview of the proposed change,
 *  a "roster changed since proposed" warning when the target has drifted, and an explicit Apply
 *  button that performs the real create/update/delete (Apply itself IS the confirmation — no
 *  window.confirm here, unlike rosterchart.tsx's delete button). */
export function CopilotActionCard({ step, onError }: { step: ToolStep; onError: (m: string) => void }) {
  const { agents, createAgent, updateAgent, deleteAgent } = useApp();
  const [applying, setApplying] = useState(false);
  const [applied, setApplied] = useState(false);

  const kind = kindFromToolName(step.tool.toolName);
  const proposal = parseProposal(step);

  const targetAgentId = proposal && proposal.kind !== "create" ? proposal.agent_id : "";
  const targetName = proposal?.name ?? "";
  const target = useMemo(
    () => (proposal && proposal.kind !== "create" ? resolveTarget(agents, targetAgentId, targetName) : null),
    [agents, proposal?.kind, targetAgentId, targetName]
  );

  // Stale detection: freeze the target's existence (+ field values for update, + create
  // name-collision) the first time the proposal is SETTLED (step.tool.done), then compare against
  // the live roster on every render. Gated on `done` for the same reason Apply is: pre-done,
  // `target` is resolved by name only (no agent_id yet) and the args preview can still be
  // incomplete, so capturing then could freeze a false baseline (e.g. a same-named-but-wrong
  // match) and misfire "stale" once the real, id-resolved target is known. A plain ref (not
  // useMemo) is used deliberately — this must write once and then stay frozen even as
  // `proposal`/`agents` keep changing identity every render.
  const capturedBaselineRef = useRef<
    | { kind: "create"; collided: boolean }
    | { kind: "update"; existed: boolean; fields: FieldSnapshot | null }
    | { kind: "delete"; existed: boolean }
    | null
  >(null);
  if (proposal && step.tool.done && capturedBaselineRef.current === null) {
    capturedBaselineRef.current =
      proposal.kind === "create"
        ? { kind: "create", collided: agents.some((a) => a.name === proposal.name) }
        : proposal.kind === "update"
          ? { kind: "update", existed: !!target, fields: target ? snapshotFields(target) : null }
          : { kind: "delete", existed: !!target };
  }
  const baseline = capturedBaselineRef.current;

  const stale = useMemo(() => {
    if (!proposal || !baseline) return false;
    if (proposal.kind === "create") {
      return baseline.kind === "create" && agents.some((a) => a.name === proposal.name) !== baseline.collided;
    }
    if (baseline.kind === "create") return false;
    const existsNow = !!target;
    if (existsNow !== baseline.existed) return true;
    if (proposal.kind === "update" && baseline.kind === "update") {
      const liveFields = existsNow && target ? snapshotFields(target) : null;
      if (!sameFields(liveFields, baseline.fields)) return true;
    }
    return false;
  }, [proposal, baseline, agents, target]);

  if (!proposal) {
    // step.tool.done but the result wasn't a valid payload dict — a ModelRetry validation
    // failure (a plain error string/list), which pydantic-ai feeds back to the model to correct
    // on a follow-up call. Render a small muted notice, not a blank card with defaults and Apply
    // enabled.
    if (kind && step.tool.done) {
      return (
        <p className="px-1 text-[11px] italic text-muted-foreground">
          Proposal failed validation — the copilot is correcting it.
        </p>
      );
    }
    return (
      <div className="rounded-xl border border-dashed border-primary/40 bg-primary/5 px-3 py-2 text-xs text-muted-foreground">
        Proposal: <span className="font-mono font-medium text-foreground">{step.tool.toolName}</span>
      </div>
    );
  }

  const accent = ACCENT[proposal.kind];
  const Icon = accent.icon;
  const title = `${accent.verb}: ${proposal.name || "…"}`;

  const apply = async () => {
    setApplying(true);
    try {
      if (proposal.kind === "create") {
        try {
          await createAgent({
            name: proposal.name,
            role: proposal.role,
            instructions: proposal.instructions,
            tools: proposal.tools,
            skills: proposal.skills,
            recipients: proposal.recipients,
            examples: proposal.examples,
            output_visibility: proposal.output_visibility,
            model: proposal.model,
          });
          setApplied(true);
        } catch {
          onError(`Could not create agent "${proposal.name}".`);
        }
        return;
      }
      const agentId = proposal.agent_id || target?.agent_id;
      if (!agentId) {
        onError(`Could not find agent "${proposal.name}" — it may already be gone.`);
        return;
      }
      if (proposal.kind === "update") {
        const ok = await updateAgent(agentId, proposal.changes);
        if (!ok) {
          onError(`Could not update agent "${proposal.name}".`);
          return;
        }
        setApplied(true);
        return;
      }
      // delete
      const ok = await deleteAgent(agentId);
      if (!ok) {
        onError(`Could not delete agent "${proposal.name}".`);
        return;
      }
      // Backend does not cascade recipients — clean dangling references client-side, same loop as
      // rosterchart.tsx's removeAgent (using the LIVE roster, not the possibly-stale
      // referenced_by list from when this was proposed).
      for (const other of agents) {
        if (other.agent_id !== agentId && (other.recipients ?? []).includes(proposal.name)) {
          const cleanOk = await updateAgent(other.agent_id, {
            recipients: (other.recipients ?? []).filter((n) => n !== proposal.name),
          });
          if (!cleanOk) onError(`Could not clean ${other.name}'s recipients.`);
        }
      }
      setApplied(true);
    } finally {
      setApplying(false);
    }
  };

  return (
    <div className={cn("space-y-2 rounded-xl border border-white/10 border-l-2 px-3 py-2", accent.border, accent.bg)}>
      <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
        <Icon className="size-3.5 shrink-0" />
        <span className="truncate">{title}</span>
      </div>
      {proposal.change_description && (
        <p className="text-[11px] text-muted-foreground">{proposal.change_description}</p>
      )}

      {proposal.kind === "create" && (
        <div className="space-y-1.5">
          <div className="space-y-0.5">
            <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
              Role
            </div>
            <p className="text-[11px] text-foreground">{proposal.role || "(empty)"}</p>
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
            <span>
              Visibility:{" "}
              <span className="text-foreground">
                {proposal.output_visibility === "internal" ? "Internal" : "User-facing"}
              </span>
            </span>
            <span>
              Model:{" "}
              <span className="font-mono text-foreground">
                {proposal.model || "(inherit conversation model)"}
              </span>
            </span>
          </div>
          <ChipRow label="Tools" items={proposal.tools} />
          <ChipRow label="Skills" items={proposal.skills} />
          <ChipRow label="Can message" items={proposal.recipients} />
          <TruncatedTextBlock label="Instructions" text={proposal.instructions} />
          <TruncatedTextBlock label="Examples" text={proposal.examples} />
        </div>
      )}

      {proposal.kind === "update" && (
        <div className="space-y-2">
          {Object.keys(proposal.changes).length === 0 ? (
            <p className="text-[11px] text-muted-foreground">No fields changed.</p>
          ) : (
            Object.entries(proposal.changes).map(([key, newValue]) => (
              <DiffRow
                key={key}
                label={FIELD_LABEL[key] ?? key}
                oldValue={formatValue(target?.[key as keyof AgentSpec])}
                newValue={formatValue(newValue)}
              />
            ))
          )}
        </div>
      )}

      {proposal.kind === "delete" && proposal.referenced_by.length > 0 && (
        <div className="space-y-1 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[11px] text-amber-300/90">
          <div className="flex items-center gap-1 font-medium">
            <TriangleAlert className="size-3 shrink-0" />
            Referenced by {proposal.referenced_by.length} agent(s)
          </div>
          <div>{proposal.referenced_by.join(", ")}</div>
          <p className="text-muted-foreground">Their recipients will be cleaned on apply.</p>
        </div>
      )}

      {stale && (
        <div className="flex items-center gap-1.5 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-300/90">
          <TriangleAlert className="size-3 shrink-0" />
          Roster changed since this was proposed — review before applying.
        </div>
      )}

      <div className="flex justify-end">
        <Button
          size="sm"
          variant={proposal.kind === "delete" ? "destructive" : "default"}
          className="h-7 gap-1 text-xs"
          disabled={applying || applied || !step.tool.done}
          onClick={() => void apply()}
        >
          {applied ? (
            <>
              <Check className="size-3.5" /> Applied
            </>
          ) : applying ? (
            <>
              <Loader2 className="size-3.5 animate-spin" /> Applying…
            </>
          ) : (
            "Apply"
          )}
        </Button>
      </div>
    </div>
  );
}
