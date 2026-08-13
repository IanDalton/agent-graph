# Roster Copilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A copilot chat inside the org-chart dialog that streams schema-validated create/edit/delete roster proposals as action cards with field-diffs, stale detection, and Apply wired to the existing CRUD.

**Architecture:** A dedicated Pydantic AI agent (built per request, no persistence) exposes three validate-only proposal tools; a stateless SSE endpoint streams its frames through the existing `map_stream_event`/`_sse` infra; the dialog's right panel toggles Config ⇄ Copilot; frames fold via the existing `foldevents.applyEvent`, and propose_* tool steps render as action cards. Spec: `docs/superpowers/specs/2026-08-12-roster-copilot-design.md`.

**Tech Stack:** Python / Pydantic AI / FastAPI SSE (backend); React 18 + TS + shadcn/Tailwind, reactflow dialog from Phase 2 (frontend).

## Global Constraints

- **Proposal tools NEVER mutate** — they validate and return normalized payloads; invalid input raises `pydantic_ai.ModelRetry` with a specific, correcting message (the idiom used throughout `backend/skills/swarm_capability.py`, e.g. lines 264-332).
- **`POST /api/copilot/stream` is stateless**: full chat history in the request, nothing persisted (no Conversation/Message/RunMessages rows), streams the standard frame vocabulary via `api._sse` — no new frame types.
- Copilot agent construction mirrors `run_subagent`'s style: fresh `Agent` per request, NO persistence hooks, NO memory capabilities.
- Name regex exactly `^[a-z][a-z0-9-]{1,39}$` (same as NewAgentForm / swarm create_agent).
- `UsageLimits(request_limit=...)` from env `COPILOT_REQUEST_LIMIT`, default 15.
- Frontend: lowercase filenames; no new dependencies; literal Tailwind classes; reuse `foldevents.applyEvent` for frame folding and the existing `readSseStream` idiom in `frontend/src/api/stream.ts`; chat state is ephemeral (resets on dialog close).
- Existing interfaces (do not change): `AgentSpec` (types.ts:67 — recipients hold agent NAMES); `useApp()` `createAgent(Omit<AgentSpec,"agent_id">): Promise<void>` (throws), `updateAgent(id, patch): Promise<boolean>`, `deleteAgent(id): Promise<boolean>`, `agents`, `skills`, `config` (has `tool_groups`); `RosterChart`'s `removeAgent` cleanup path and `setError` strip from Phase 2.
- Verification: `cd backend && ../.venv/bin/python -m pytest backend/tests/ -q` style (run from repo root: `.venv/bin/python -m pytest backend/tests/ -q`); frontend `cd frontend && npx tsc --noEmit && npm run build`.

---

### Task 1: Copilot capability — proposal tools + unit tests

**Files:**
- Create: `backend/skills/copilot_capability.py`
- Test: `backend/tests/test_copilot.py` (new)

**Interfaces:**
- Consumes: `Capability` registration idiom + `ModelRetry` usage — READ `backend/skills/swarm_capability.py` lines 1-120 and its `create_agent`/`update_agent` tools first and mirror their structure exactly (same Capability object pattern, same RunContext[GraphDependencies] signature, same docstring style). `TOOL_GROUPS` imports from `backend.schemas.swarm_schemas`.
- Produces (Task 2 relies on):
  - `NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,39}$")`
  - `build_copilot_agent(model, *, agents: list[dict], tool_groups: dict[str, str], skills: list[dict], effort: str | None = None) -> Agent` — `agents` rows shaped like `list_agent_specs` output (agent_id/name/role/instructions/tools/skills/recipients); `skills` rows have name/description.
  - `COPILOT_SYSTEM_PROMPT` sections: role ("you design the user's agent roster; you PROPOSE changes via the propose_* tools and never apply them; end with a short summary of what you proposed"), roster JSON, TOOL_GROUPS catalog, skill list, design guidance (single-purpose agents, minimal grants, self-contained instructions).
  - Tools registered on the agent (proposal payload = the dict the tool RETURNS; it is surfaced to the UI via the `tool_result` frame):
    - `propose_create_agent(ctx, name, role, instructions, tools, skills, recipients, change_description) -> dict`
    - `propose_update_agent(ctx, name, changes: AgentChanges, change_description) -> dict` (AgentChanges = a pydantic model with all-optional role/instructions/tools/skills/recipients)
    - `propose_delete_agent(ctx, name, change_description) -> dict`
- Validation rules (each violation → `ModelRetry` naming the offending value and the valid options):
  - create: name matches NAME_RE; name not in roster and not already proposed this run; every entry of `tools` in tool_groups; every skill in the library; every recipient an existing agent name OR a name proposed earlier this run.
  - update: target name (or agent_id) exists in roster; at least one field set in changes; list fields validated as in create (recipients may also reference this-run proposals).
  - delete: target exists; payload includes `referenced_by`: names of agents whose recipients contain the target.
  - Run-scoped proposal tracking: a module-level is WRONG (concurrent requests) — carry a `proposed_names: set[str]` on the agent's deps object. Define a tiny `@dataclass CopilotDeps: agents: list[dict]; tool_groups: dict; skills: list[dict]; proposed_names: set[str]` in this module and build the Agent with `deps_type=CopilotDeps` (the copilot does NOT use GraphDependencies — it needs no DB).
  - Return shapes (verbatim keys — the frontend card reads these from the tool_result frame):
    - create → `{"kind": "create", "name", "role", "instructions", "tools", "skills", "recipients", "change_description"}`
    - update → `{"kind": "update", "agent_id", "name", "changes": {only-set-fields}, "change_description"}`
    - delete → `{"kind": "delete", "agent_id", "name", "referenced_by": [...], "change_description"}`

- [ ] **Step 1: Write failing tests** in `backend/tests/test_copilot.py` — direct tool invocation against a stub roster (follow how existing tests call capability tools directly, e.g. backend/tests style with `RunContext`-free helpers if the module exposes plain functions; simplest: export the underlying validation functions `validate_create(deps, ...)-> dict` etc. and have the thin tool wrappers call them — test the validators directly, no model needed):

```python
import pytest
from backend.skills import copilot_capability as cc

ROSTER = [
    {"agent_id": "a1", "name": "web-researcher", "role": "r", "instructions": "i",
     "tools": ["web"], "skills": [], "recipients": []},
    {"agent_id": "a2", "name": "team-lead", "role": "r", "instructions": "i",
     "tools": [], "skills": [], "recipients": ["web-researcher"]},
]
TOOL_GROUPS = {"web": "d", "documents": "d", "sandbox": "d", "memory": "d"}
SKILLS = [{"name": "pdf-skill", "description": "d"}]

def deps():
    return cc.CopilotDeps(agents=ROSTER, tool_groups=TOOL_GROUPS, skills=SKILLS, proposed_names=set())

def test_create_valid():
    p = cc.validate_create(deps(), name="data-analyst", role="analyze", instructions="...",
                           tools=["web"], skills=["pdf-skill"], recipients=["web-researcher"],
                           change_description="add analyst")
    assert p["kind"] == "create" and p["name"] == "data-analyst"

def test_create_bad_name():
    with pytest.raises(Exception, match="kebab"):
        cc.validate_create(deps(), name="Data Analyst", role="r", instructions="i",
                           tools=[], skills=[], recipients=[], change_description="d")

def test_create_name_taken():
    with pytest.raises(Exception, match="already"):
        cc.validate_create(deps(), name="team-lead", role="r", instructions="i",
                           tools=[], skills=[], recipients=[], change_description="d")

def test_create_unknown_tool_skill_recipient():
    for kw in ({"tools": ["nope"]}, {"skills": ["nope"]}, {"recipients": ["nope"]}):
        base = dict(name="x-agent", role="r", instructions="i", tools=[], skills=[],
                    recipients=[], change_description="d")
        base.update(kw)
        with pytest.raises(Exception):
            cc.validate_create(deps(), **base)

def test_create_recipient_from_this_run():
    d = deps(); d.proposed_names.add("data-analyst")
    p = cc.validate_create(d, name="coordinator", role="r", instructions="i", tools=[],
                           skills=[], recipients=["data-analyst"], change_description="d")
    assert p["recipients"] == ["data-analyst"]

def test_update_missing_target_and_empty_changes():
    with pytest.raises(Exception, match="[Nn]o agent"):
        cc.validate_update(deps(), name="ghost", changes={"role": "r"}, change_description="d")
    with pytest.raises(Exception, match="[Nn]o changes|at least one"):
        cc.validate_update(deps(), name="team-lead", changes={}, change_description="d")

def test_update_valid_partial():
    p = cc.validate_update(deps(), name="team-lead", changes={"role": "lead better"},
                           change_description="d")
    assert p["kind"] == "update" and p["agent_id"] == "a2" and p["changes"] == {"role": "lead better"}

def test_delete_reports_referenced_by():
    p = cc.validate_delete(deps(), name="web-researcher", change_description="d")
    assert p["kind"] == "delete" and p["referenced_by"] == ["team-lead"]
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/python -m pytest backend/tests/test_copilot.py -q` → import error / AttributeError.

- [ ] **Step 3: Implement** `copilot_capability.py`: `CopilotDeps` dataclass; pure `validate_create/validate_update/validate_delete(deps, ...)` raising `ModelRetry` (create also does `deps.proposed_names.add(name)` on success); `COPILOT_SYSTEM_PROMPT` builder `_system_prompt(agents, tool_groups, skills) -> str`; `build_copilot_agent(...)` constructing `Agent(model, instructions=..., deps_type=CopilotDeps, ...)` with the three thin tool wrappers registered per the swarm_capability idiom; module `__all__`.

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest backend/tests/test_copilot.py -q` → all pass; then full suite `.venv/bin/python -m pytest backend/tests/ -q` (no regressions).

- [ ] **Step 5: Commit** — `git add backend/skills/copilot_capability.py backend/tests/test_copilot.py && git commit -m "feat: copilot proposal capability with validate-only roster tools"`

---

### Task 2: Stateless SSE endpoint `POST /api/copilot/stream`

**Files:**
- Modify: `backend/api.py` (near `chat_stream`, ~line 1052)
- Test: extend `backend/tests/test_copilot.py`

**Interfaces:**
- Consumes: Task 1's `build_copilot_agent`; the `_sse` helper (api.py:1046); `map_stream_event`/`flush_splitter`/`ReasoningSplitter` from `backend.streaming` (see how `main.stream_run._emit_parent` wires them — mirror that, but locally in the handler since there's no sink/subagents here); `repo.list_agent_specs`, `repo.list_skills`, `TOOL_GROUPS`, `_client_for(user_id)` (api.py's pooled-client helper used by get_messages).
- Produces: request model `CopilotChatRequest { user_id: str = "default", messages: list[CopilotMessage], model: str | None, effort: str | None }` with `CopilotMessage { role: Literal["user","assistant"], content: str }`; response = SSE frames (thinking/text/tool_call/tool_result/final/error), terminated by `final`.

- [ ] **Step 1: Write the failing endpoint test** (style: existing FunctionModel/TestModel endpoint tests in backend/tests — find one that instantiates the FastAPI TestClient with monkeypatched repo and copy its harness):

```python
def test_copilot_stream_emits_proposal_frames(monkeypatch, client_factory_or_equivalent):
    # monkeypatch repo.list_agent_specs -> ROSTER, repo.list_skills -> SKILLS
    # monkeypatch backend.api.resolve_model (or the module's model resolution) to a
    # pydantic_ai TestModel scripted to call propose_create_agent then answer text.
    # POST /api/copilot/stream {user_id, messages:[{role:"user",content:"add a data analyst"}]}
    # Collect data: frames; assert one tool_call frame with tool_name "propose_create_agent",
    # a matching tool_result whose content has kind "create", a final frame,
    # and that no Message/RunMessages persistence functions were called (monkeypatch them to fail loudly).
```

(Write it concretely against the harness found in the existing tests — the assertions above are the required substance.)

- [ ] **Step 2: Run to verify failure** — 404 (endpoint absent).

- [ ] **Step 3: Implement the handler**: parse request → tolerant context loads (`try/except → []` for roster and skills, same pattern as `get_messages`) → `build_copilot_agent(resolved_model, agents=..., tool_groups=TOOL_GROUPS, skills=..., effort=...)` → convert `messages` to `message_history` (`ModelRequest`/`ModelResponse` with plain text parts — see `main._to_message_history` neighborhood for the types; the LAST user message is the prompt, prior ones are history) → async generator: `async with agent.run_stream_events(prompt, deps=CopilotDeps(...), message_history=history) as stream:` mapping each event with `map_stream_event(event, splitter=..., emit=..., route=...)` exactly as `_emit_parent` does (no document frames, no skill frames: pass `skill_frame=None`), then `flush_splitter`, then a `{"type":"final","text": collected_text}` frame; wrap everything so any exception yields `{"type":"error","message":...}`. `StreamingResponse(..., media_type="text/event-stream")`.

- [ ] **Step 4: Run tests** — endpoint test passes; full backend suite green.

- [ ] **Step 5: Commit** — `git add backend/api.py backend/tests/test_copilot.py && git commit -m "feat: stateless copilot SSE endpoint"`

---

### Task 3: Copilot panel in the dialog (streaming chat, no cards yet)

**Files:**
- Create: `frontend/src/swarm/copilotpanel.tsx`
- Modify: `frontend/src/swarm/rosterchart.tsx` (right-panel toggle), `frontend/src/api/stream.ts` (add `streamCopilot`)

**Interfaces:**
- Consumes: `readSseStream` (stream.ts:11 — private; export it or add `streamCopilot` beside `streamChat` reusing it); `foldevents.applyEvent` + `ChatMessage`/`Step` types; `ThinkingBlock` + the markdown renderer from `chatbubble.tsx` (import what's exported; the markdown component is whatever `chatbubble.tsx` uses for text steps — reuse the same import).
- Produces (Task 4 relies on): `CopilotPanel({ onError }: { onError: (msg: string) => void })` rendering a `messages: ChatMessage[]` local state; proposal tool steps (tool.toolName starts with `propose_`) are rendered through a `renderProposal(step)` seam — in THIS task a simple bordered placeholder chip showing the tool name; Task 4 swaps it for the real card. Export nothing else.
- `streamCopilot(req: { user_id: string; messages: {role: string; content: string}[]; model?: string; effort?: string }, onEvent, signal)` — POST `/api/copilot/stream`, same shape as `streamChat`.

- [ ] **Step 1: Add `streamCopilot`** to stream.ts (copy streamChat's body, change the path and request type).
- [ ] **Step 2: Build `CopilotPanel`**: local `messages` state (ChatMessage[]); send handler appends the user message + a streaming assistant placeholder, then `streamCopilot` with the full history (role/content pairs; assistant content from `m.content`), folding each event via `applyEvent` into the trailing assistant message (`patchLast`-equivalent local helper); Stop via AbortController; error frames and thrown fetch errors → `onError` + inline notice. Composer: shadcn Textarea + send Button, Enter-to-send (shift+enter newline), `onKeyDown` stopPropagation so Escape doesn't close the dialog while focused. Render steps: thinking → `ThinkingBlock`, text → markdown, tool steps with `toolName.startsWith("propose_")` → `renderProposal(step)` placeholder, other tool steps → nothing.
- [ ] **Step 3: Wire the toggle in `rosterchart.tsx`**: header segmented control (lucide `Settings2` Config / `Bot` Copilot) switching the right panel between the existing sheet content and `<CopilotPanel onError={setError} />`. Copilot chat state must survive toggling — lift the `messages` state (or keep CopilotPanel mounted with `hidden` class when in Config view; choose the simpler that preserves state) but reset when the dialog closes (`open` false unmounts everything already — verify). Node-click switches to Config view (set the toggle state in `onNodeClick`).
- [ ] **Step 4: Verify** — `cd frontend && npx tsc --noEmit && npm run build` clean.
- [ ] **Step 5: Commit** — `git add frontend/src/swarm/copilotpanel.tsx frontend/src/swarm/rosterchart.tsx frontend/src/api/stream.ts && git commit -m "feat: copilot chat panel in the roster dialog"`

---

### Task 4: Action cards — diff, stale detection, Apply

**Files:**
- Create: `frontend/src/swarm/copilotactioncard.tsx`
- Modify: `frontend/src/swarm/copilotpanel.tsx` (replace the placeholder seam)

**Interfaces:**
- Consumes: proposal payloads from Task 1's return shapes — read them from `step.tool.result` when `step.tool.done` (the normalized payload), falling back to `step.tool.args` while streaming (raw args; NOTE `tool_call_payload` nesting: unwrap `args.args` if present, same as `parseswarm.ts` helpers — reuse them); `useApp()` `agents`/`createAgent`/`updateAgent`/`deleteAgent`; Phase 2's card Tailwind vocabulary (RosterChip/DispatchPill).
- Produces: `CopilotActionCard({ step, onError }: { step: Extract<Step, {kind:"tool"}>; onError: (m: string) => void })`.

- [ ] **Step 1: Build the card**:
  - Accent + title by `kind`: create = blue border-l, `Create agent: {name}`; update = amber, `Edit agent: {name}`; delete = red, `Delete agent: {name}`. Body: `change_description`.
  - **Update diff**: for each key in `changes`, current value from `useApp().agents` (match by agent_id, fallback name) vs proposed — two stacked rows (`- old` muted/line-through, `+ new`), instructions truncated to ~240 chars with an expand toggle. **Create**: show role + tools/skills/recipients chips + collapsible instructions. **Delete**: `referenced_by` list with a warning line ("their recipients will be cleaned on apply").
  - **Stale detection**: `useMemo` capture of the target agent's `updated_at` (and existence / name-collision for creates) at first render; compare against live on each render → amber note "Roster changed since this was proposed — review before applying". Apply stays enabled.
  - **Apply** (local `applied`/`applying` state): create → `try { await createAgent({name, role, instructions, tools, skills, recipients}) } catch { onError(...) }`; update → `const ok = await updateAgent(agent_id, changes); if (!ok) onError(...)`; delete → `const ok = await deleteAgent(agent_id); if (!ok) { onError(...); return; }` then clean recipients of `referenced_by` agents via `updateAgent` (same loop as rosterchart's `removeAgent` — read it and reuse the helper if exported, else replicate the 6 lines; no window.confirm here, the card's explicit Apply IS the confirmation). Success → `applied: true`, button becomes "Applied ✓" disabled.
- [ ] **Step 2: Swap the seam** in copilotpanel.tsx: `renderProposal(step)` → `<CopilotActionCard step={step} onError={onError} />`.
- [ ] **Step 3: Verify** — `npx tsc --noEmit && npm run build` clean.
- [ ] **Step 4: Commit** — `git add frontend/src/swarm/copilotactioncard.tsx frontend/src/swarm/copilotpanel.tsx && git commit -m "feat: copilot proposal action cards with diff, stale check, apply"`

---

### Task 5: Live E2E (controller-run)

- [ ] Sync to the local running stack (rsync per memory note) and against `http://localhost:8080`: open the chart dialog → Copilot → "create a data-analyst agent that team-lead can message" → watch thinking/text stream + a create card and an update card (team-lead recipients) appear → Apply both → nodes/edge appear in the chart → edit the same agent in Config view, ask the copilot for another edit → the new card shows the stale warning → delete flow cleans recipients. Backend suite + frontend build re-run at HEAD.
