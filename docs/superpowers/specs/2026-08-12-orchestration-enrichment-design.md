# Orchestration Enrichment — Phase 4 (final) of the rowboat adaptation

Date: 2026-08-12. Branch: `feature/orchestration-enrichment` (stacked on `feature/roster-copilot`).

## Purpose

Bring the last three rowboat agent-config concepts into `AgentSpec`: few-shot **examples**, an
**output visibility** flag that plugs into Phase 1's reading mode, and a **per-agent model** override
riding the existing model plumbing. Completes the four-phase roadmap.

## Decisions (user-fixed)

All three enrichments included (per-agent model accepted with the noted caveat that it is a no-op
until multiple models/providers are configured). Sensible-default semantics approved:
- `examples`: free-text markdown (rowboat's shape), appended as an `# Examples` prompt section.
- `output_visibility`: `"user_facing"` (default) | `"internal"`; UI-only semantics.
- `model`: label from `/api/config` models; empty = inherit; unavailable at dispatch = graceful
  fallback to the conversation model + a note in the report (never a failed dispatch).

## Schema & CRUD (backend)

- `AgentSpec` columns (additive, optional): `examples` STRING default `""`;
  `output_visibility` STRING default `"user_facing"`; `model` STRING default `""`.
  `ensure_schema` adds properties idempotently; `_normalize_agent_spec` fills defaults for legacy
  rows (existing pattern for null list columns).
- `create_agent_spec`/`update_agent_spec` accept the new fields. Validation at the API/tool layer:
  `output_visibility` ∈ {user_facing, internal}; `examples`/`model` free strings (model availability
  is a dispatch-time concern, not a save-time one).
- Swarm tools (`create_agent`/`update_agent` in swarm_capability) + `/api/agents` POST/PATCH models
  + copilot proposal tools (`validate_create`/`validate_update` + AgentChanges) all gain the fields
  with the same validation (`ModelRetry`/422 on bad visibility).

## Runtime (backend/skills/subagent.py)

- `_subagent_system_prompt`: when `examples` non-empty, append `\n\n# Examples\n{examples}` after
  the instructions section (rowboat's assembly order).
- `run_subagent`: when the spec's `model` is set, resolve it against the configured model labels
  (same resolution `stream_run` uses via `deps.model` / `resolve_model`); resolvable → the dispatch's
  Agent is built on it; not resolvable → conversation model + `note` field appended to the
  AgentRunReport output (existing tolerant-report pattern; exact carrier: prefix line in `output` or
  a dedicated report field — implementer follows AgentRunReport's existing shape).
- `agent_start` frame gains `"visibility": "user_facing"|"internal"` (from the spec, default
  user_facing). Persisted traces carry it automatically (Phase 1 stores frames verbatim). No other
  frame changes.

## Frontend

- **Config form** (`agentconfigform.tsx`): Examples textarea (collapsible, placeholder explaining
  few-shot use); visibility segmented control ("Conversation-facing" / "Internal" — rowboat's
  naming); model select from `config.models` with an "Inherit conversation model" empty option.
  Dirty tracking/save extends the existing minimal-patch logic.
- **Reading mode** (Phase 1 wiring): `AgentRef`/lane data flows the frame's `visibility`. Debug-off:
  an internal agent's lane summary strip no longer force-shows its final `agent_text` report (the
  strip itself remains, with name/status); its document/skill cards STAY visible (artifacts are
  user-meaningful regardless). Debug-on: unchanged (everything visible). Legacy traces without the
  stamp render as today (default user_facing).
- **Chart** (`rosterchart.tsx`/`rosterchartcard.tsx`): internal agents render with a dashed border
  + small `EyeOff` glyph next to the name.
- **Copilot cards** (`copilotactioncard.tsx`): diff/render the three new fields like the existing
  ones (examples truncated like instructions).

## Error handling

- All new fields tolerant on read (missing → defaults); dispatch never fails on a bad model label;
  visibility validation rejects unknown values at write time with correcting messages.

## Testing

- Backend: schema/normalization round-trip; prompt assembly includes `# Examples` iff non-empty;
  model resolution fallback (set+resolvable, set+unresolvable→note, unset); agent_start frame
  stamping; CRUD/tool validation of visibility.
- Frontend: `tsc --noEmit` + `npm run build`; live E2E: set an agent internal + add examples via the
  form, run a swarm turn, verify reading-mode collapse and debug-on unchanged; copilot proposes a
  visibility change and the card diffs it.
