# Orchestration Enrichment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `AgentSpec` gains `examples` (few-shot prompt section), `output_visibility` (internal agents collapse in reading mode), and `model` (per-agent override with graceful fallback) — wired end-to-end through storage, swarm tools, copilot proposals, runtime, and UI.

**Architecture:** Additive optional columns with tolerant defaults; runtime changes confined to `run_subagent` (prompt assembly, model resolution, `agent_start` stamp); UI reads visibility off the frame (persisted traces carry it for free), never the roster. Spec: `docs/superpowers/specs/2026-08-12-orchestration-enrichment-design.md`.

**Tech Stack:** Python/Pydantic AI/ArcadeDB; React 18 + TS + shadcn.

## Global Constraints

- All schema/API changes ADDITIVE with tolerant defaults: missing → `examples=""`, `output_visibility="user_facing"`, `model=""` (normalize in `_normalize_agent_spec`, the existing legacy-row pattern in repository.py).
- `output_visibility` validation: exactly `{"user_facing", "internal"}` — `ModelRetry` (tools) / 422 (API) with correcting message on anything else. `examples`/`model` are free strings at save time; model availability is dispatch-time only.
- Dispatch NEVER fails on an unresolvable model label — fallback to the conversation model + a note in the report (tolerance contract).
- `agent_start` frame gains `"visibility"` key; NO other frame vocabulary changes; legacy traces without it render as today (default user_facing).
- Debug-ON rendering unchanged everywhere; reading-mode (debug-off) changes only what the spec says: internal agents' final `agent_text` no longer force-visible in collapsed lane strips; their document/skill cards STAY visible.
- Frontend: lowercase filenames, no new deps, literal Tailwind classes.
- Verification: `.venv/bin/python -m pytest backend/tests/ -q` (from repo root); `cd frontend && npx tsc --noEmit && npm run build`.

---

### Task 1: Schema, CRUD, swarm tools, copilot tools (backend storage + validation)

**Files:**
- Modify: `backend/db/arcade_db.py` (`ensure_schema`: three `CREATE PROPERTY AgentSpec.<field> IF NOT EXISTS STRING`)
- Modify: `backend/db/repository.py` (`create_agent_spec`/`update_agent_spec` accept the fields; `_normalize_agent_spec` defaults them; `list_agent_specs`/`get_agent_spec` return them)
- Modify: `backend/schemas/swarm_schemas.py` (`CreateAgentArgs` line 75 + `UpdateAgentArgs` line 141 gain optional fields with validators)
- Modify: `backend/api.py` (`NewAgent` line 914 inherits; `EditAgent` line 920 gains optional fields; PATCH passes them through)
- Modify: `backend/skills/swarm_capability.py` (create_agent/update_agent tools pass through; visibility violations → ModelRetry)
- Modify: `backend/skills/copilot_capability.py` (`validate_create` params + `AgentChanges` + `validate_update` accept/validate the fields; payload dicts include them)
- Test: extend `backend/tests/test_swarm.py`-adjacent coverage in a new `backend/tests/test_enrichment.py`

**Interfaces:**
- Produces (later tasks rely on): spec rows always carry `examples: str`, `output_visibility: "user_facing"|"internal"`, `model: str` after normalization. `VISIBILITIES = frozenset({"user_facing", "internal"})` exported from `backend/schemas/swarm_schemas.py`. Copilot create payload gains the three keys; update payload's `changes` may include them.

- [ ] **Step 1: Failing tests** in `backend/tests/test_enrichment.py`: normalization defaults for a legacy row dict; CreateAgentArgs/UpdateAgentArgs accept the fields and reject `output_visibility="hidden"` (pydantic validation error); copilot `validate_create` passes them through to the payload and `ModelRetry`s on bad visibility; `validate_update` accepts `changes={"output_visibility": "internal"}` and rejects unknown values; EditAgent round-trip (construct with model="x").
- [ ] **Step 2: Run** — failures on missing fields/validators.
- [ ] **Step 3: Implement** across the listed files (follow each file's existing optional-field pattern; validator: pydantic `field_validator` on the schemas, explicit check + ModelRetry in copilot validate_*).
- [ ] **Step 4: Full suite green** (`.venv/bin/python -m pytest backend/tests/ -q`).
- [ ] **Step 5: Commit** — `git add -A backend && git commit -m "feat: AgentSpec examples/output_visibility/model fields through storage, tools, copilot"`

---

### Task 2: Runtime — prompt assembly, model fallback, visibility stamp

**Files:**
- Modify: `backend/skills/subagent.py` (`_subagent_system_prompt` ~line 128; `run_subagent` ~line 348; the `emit({"type": "agent_start"})` at line 460 and its parallel in `dispatch_message`'s non-streaming path if one exists — check)
- Test: extend `backend/tests/test_enrichment.py`

**Interfaces:**
- Consumes: normalized spec rows from Task 1; `resolve_model` (find how `main.stream_run`/`build_agent` resolves `deps.model` — same helper).
- Produces: `agent_start` frames carry `"visibility"`; `AgentRunReport` output prefixed with a model-fallback note line when applicable.

- [ ] **Step 1: Failing tests**: `_subagent_system_prompt(row_with_examples, ...)` output contains `\n\n# Examples\n` iff examples non-empty; run_subagent with spec `model` set to an unresolvable label completes on the conversation model and the report output contains a note (FunctionModel harness per test_swarm.py's existing run_subagent tests); agent_start frame from a dispatched run carries `visibility: "internal"` when the spec says so (streaming harness, assert on collected sink frames).
- [ ] **Step 2: Run** — failures.
- [ ] **Step 3: Implement**: examples section appended after instructions; model resolution `try: resolved = resolve_model(spec_model) except/None → fallback + note`; `emit({"type": "agent_start", "visibility": row.get("output_visibility") or "user_facing"})` (and agent_end untouched).
- [ ] **Step 4: Full suite green.**
- [ ] **Step 5: Commit** — `"feat: per-agent examples, model fallback, and visibility stamping in dispatches"`

---

### Task 3: Config form + types (frontend editing)

**Files:**
- Modify: `frontend/src/types.ts` (`AgentSpec` gains `examples?: string; output_visibility?: "user_facing"|"internal"; model?: string;`; `StreamEvent`'s agent_start variant gains `visibility?: string`)
- Modify: `frontend/src/panes/agentconfigform.tsx` (three new controls; dirty tracking + minimal-patch save extended; NewAgentForm sends defaults)

**Interfaces:**
- Consumes: `config.models` from `useApp()` (the labels list); existing minimal-patch save (diff vs mount snapshot — extend the snapshot/diff to the new fields).
- Produces: form edits persist via existing PATCH; Task 4 reads `output_visibility` from specs for chart badges.

- [ ] **Step 1: Implement**: collapsible "Examples" Textarea (placeholder: "Few-shot examples appended to this agent's prompt — show ideal exchanges"); segmented control "Conversation-facing"/"Internal" (styled like the dialog's Config/Copilot toggle); model `<select>` with `""` → "Inherit conversation model" + one option per `config.models` entry. All three enter the dirty/minimal-patch logic.
- [ ] **Step 2: Verify** — `npx tsc --noEmit && npm run build` clean.
- [ ] **Step 3: Commit** — `"feat: examples/visibility/model controls in the agent config form"`

---

### Task 4: Reading-mode collapse, chart badges, copilot card diffs (frontend display)

**Files:**
- Modify: `frontend/src/hooks/foldevents.ts` (agent_start case: store visibility in `m.agents[instance_id]`), `frontend/src/types.ts` if the agents-map value type needs the field
- Modify: `frontend/src/swarm/parallelagents.tsx` (LaneSummaryRow: when the lane's agent is internal AND debug-off, omit the final `agent_text` report — keep strip, docs, skills)
- Modify: `frontend/src/swarm/rosterchart.tsx` + `frontend/src/swarm/rosterchartcard.tsx` (internal agents: dashed border + `EyeOff` glyph by the name)
- Modify: `frontend/src/swarm/copilotactioncard.tsx` (diff/render the three new fields; examples truncated like instructions; snapshotFields/sameFields extended so stale detection covers them)

**Interfaces:**
- Consumes: Task 2's stamped frames (live + replayed traces); Task 3's spec fields; `showDebug` from useApp; the `forceVisible` override from Phase 2 (expanded lanes show everything regardless).
- Produces: nothing downstream.

- [ ] **Step 1: Implement** the four surfaces. Visibility for lanes comes from the message's `agents[instanceId]` (frame-stamped), falling back to a roster lookup by agentId for legacy traces missing the stamp — then default user_facing. Debug-ON paths byte-identical (all changes behind `!showDebug` or pure additions like chart badges, which appear in both modes — badges are structure info, allowed in both; keep them subtle).
- [ ] **Step 2: Verify** — `npx tsc --noEmit && npm run build` clean; self-review both toggle states.
- [ ] **Step 3: Commit** — `"feat: internal-agent reading-mode collapse, chart badges, copilot diffs for new fields"`

---

### Task 5: Live E2E (controller-run)

- [ ] rsync to the local stack; via UI/API: set an agent `internal` + examples via the form (or API PATCH); run a swarm turn; verify reading-mode hides the internal agent's report (docs still visible), debug-on unchanged; reload — replayed trace behaves identically; copilot proposes a visibility change and the card diffs it; backend suite + frontend build at HEAD.
