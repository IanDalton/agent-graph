import type {
  ActiveDownload,
  AgentSpec,
  AppConfig,
  CatalogSkill,
  ContextUsage,
  Conversation,
  DocumentFull,
  DocumentMeta,
  Fact,
  HardwareProfile,
  HfFile,
  HfModel,
  LlamacppStatus,
  LoadModelResult,
  LocalModel,
  MemoryGraph,
  Mode,
  Project,
  ProjectKb,
  RecommendResult,
  SkillContent,
  SkillInfo,
  SkillSyncResult,
  StoredMessage,
} from "@/types";

const json = async <T>(res: Response): Promise<T> => {
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
};

/** One JSON request: body (when given) is stringified with the JSON content type. */
const send = <T>(method: string, path: string, body?: unknown): Promise<T> =>
  fetch(
    path,
    body === undefined
      ? { method }
      : {
          method,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
  ).then(json<T>);

/** Append the `user_id` query param (plus any extra pre-encoded params) to a path. */
const withUser = (path: string, userId: string, extra = ""): string =>
  `${path}?user_id=${encodeURIComponent(userId)}${extra}`;

export const api = {
  getConfig: () => send<AppConfig>("GET", "/api/config"),

  listConversations: (userId: string, includeArchived = false) =>
    send<Conversation[]>(
      "GET",
      withUser("/api/conversations", userId, `&include_archived=${includeArchived}`)
    ),

  createConversation: (
    userId: string,
    title?: string,
    mode: Mode = "regular",
    projectId?: string | null
  ) =>
    send<Conversation>("POST", "/api/conversations", {
      user_id: userId,
      title,
      mode,
      project_id: projectId ?? null,
    }),

  // Partial update: only the keys present in `patch` are applied server-side (mode, the custom
  // system prompt, swarm bounds, project membership, pin/archive flags).
  // system_prompt: "" clears the prompt; project_id: null moves the chat to Ungrouped.
  updateConversation: (
    conversationId: string,
    userId: string,
    patch: {
      mode?: Mode;
      system_prompt?: string;
      swarm_max_parallel?: number;
      swarm_max_depth?: number;
      project_id?: string | null;
      pinned?: boolean;
      archived?: boolean;
    }
  ) =>
    send<{ conversation_id: string; mode?: Mode; system_prompt?: string }>(
      "PATCH",
      `/api/conversations/${conversationId}`,
      { user_id: userId, ...patch }
    ),

  deleteConversation: (conversationId: string, userId: string) =>
    send<{ deleted: string }>(
      "DELETE",
      withUser(`/api/conversations/${conversationId}`, userId)
    ),

  // --- Projects ---------------------------------------------------------------------------
  listProjects: (userId: string) =>
    send<Project[]>("GET", withUser("/api/projects", userId)),

  createProject: (userId: string, title?: string, systemPrompt = "") =>
    send<Project>("POST", "/api/projects", {
      user_id: userId,
      title,
      system_prompt: systemPrompt,
    }),

  updateProject: (
    projectId: string,
    userId: string,
    patch: { title?: string; system_prompt?: string }
  ) =>
    send<Project>("PATCH", `/api/projects/${projectId}`, { user_id: userId, ...patch }),

  // Cascade-delete: removes the project, its conversations, and its non-global documents.
  deleteProject: (projectId: string, userId: string) =>
    send<{ deleted: string; conversations: number; documents: number }>(
      "DELETE",
      withUser(`/api/projects/${projectId}`, userId)
    ),

  // A project's reference documents (plus the user's global ones), metadata only.
  listProjectDocuments: (projectId: string, userId: string) =>
    send<DocumentMeta[]>("GET", withUser(`/api/projects/${projectId}/documents`, userId)),

  // Upload one reference file (base64 bytes) into a project's document set.
  uploadProjectDocument: (
    projectId: string,
    userId: string,
    file: { filename: string; mime_type: string; data: string }
  ) =>
    send<DocumentMeta>("POST", `/api/projects/${projectId}/documents`, {
      user_id: userId,
      ...file,
    }),

  // A project's compiled knowledge base (status + the generated wiki pages).
  getProjectKb: (projectId: string, userId: string) =>
    send<ProjectKb>("GET", withUser(`/api/projects/${projectId}/kb`, userId)),

  // Kick a full knowledge-base rebuild for a project (runs in the background).
  rebuildProjectKb: (projectId: string, userId: string) =>
    send<{ status: string }>(
      "POST",
      withUser(`/api/projects/${projectId}/kb/rebuild`, userId)
    ),

  // Mark a document global (survives project cascade-delete, queryable everywhere) or not.
  setDocumentGlobal: (documentId: string, userId: string, isGlobal: boolean) =>
    send<{ document_id: string; is_global: boolean }>(
      "POST",
      `/api/documents/${documentId}/global`,
      { user_id: userId, is_global: isGlobal }
    ),

  // The marketplace skills this user has synced (metadata only — backs the skill picker).
  listSkills: (userId: string) =>
    send<SkillInfo[]>("GET", withUser("/api/skills", userId)),

  // The live Anthropic marketplace catalog (name + description + installed flag) for the dialog.
  getSkillCatalog: (userId: string) =>
    send<CatalogSkill[]>("GET", withUser("/api/skills/catalog", userId)),

  // Sync skills from the Anthropic marketplace into the user's database. Omit `names` to sync all.
  syncSkills: (userId: string, names?: string[]) =>
    send<SkillSyncResult>("POST", "/api/skills/sync", { user_id: userId, names }),

  // Remove a skill from the user's library (synced uninstall or authored delete).
  deleteSkill: (userId: string, name: string) =>
    send<{ deleted: string }>(
      "DELETE",
      withUser(`/api/skills/${encodeURIComponent(name)}`, userId)
    ),

  // Create or edit (by name) a user-authored skill. source = "user".
  createSkill: (
    userId: string,
    draft: { name: string; description: string; body: string }
  ) =>
    send<{ name: string; description: string; source: string }>("POST", "/api/skills", {
      user_id: userId,
      ...draft,
    }),

  // A skill's full content (body + files) for the editor.
  getSkillContent: (userId: string, name: string) =>
    send<SkillContent>(
      "GET",
      withUser(`/api/skills/${encodeURIComponent(name)}/content`, userId)
    ),

  // --- Swarm roster (AgentSpecs) ----------------------------------------------------------
  listAgents: (userId: string) =>
    send<AgentSpec[]>("GET", withUser("/api/agents", userId)),

  createAgent: (userId: string, agent: Omit<AgentSpec, "agent_id">) =>
    send<AgentSpec>("POST", "/api/agents", { user_id: userId, ...agent }),

  updateAgent: (
    agentId: string,
    userId: string,
    patch: Partial<Omit<AgentSpec, "agent_id" | "name">>
  ) =>
    send<AgentSpec>("PATCH", `/api/agents/${agentId}`, { user_id: userId, ...patch }),

  deleteAgent: (agentId: string, userId: string) =>
    send<{ deleted: string }>("DELETE", withUser(`/api/agents/${agentId}`, userId)),

  getMessages: (conversationId: string, userId: string) =>
    send<StoredMessage[]>(
      "GET",
      withUser(`/api/conversations/${conversationId}/messages`, userId)
    ),

  getSummary: (conversationId: string, userId: string) =>
    send<{ summary: string }>(
      "GET",
      withUser(`/api/conversations/${conversationId}/summary`, userId)
    ),

  refreshSummary: (conversationId: string, userId: string) =>
    send<{ summary: string }>(
      "POST",
      withUser(`/api/conversations/${conversationId}/summary`, userId)
    ),

  // Estimated context-window usage for a conversation, broken into system/tools/messages. `model`
  // and `mode` size the window and tool set for the currently-selected profile.
  getContextUsage: (
    conversationId: string,
    userId: string,
    model: string,
    mode: string
  ) =>
    send<ContextUsage>(
      "GET",
      withUser(
        `/api/conversations/${conversationId}/context`,
        userId,
        `&model=${encodeURIComponent(model)}&mode=${encodeURIComponent(mode)}`
      )
    ),

  getGraph: (userId: string, limit = 100) =>
    send<MemoryGraph>("GET", withUser("/api/graph", userId, `&limit=${limit}`)),

  // The durable, curator-maintained user profile (cross-conversation context). A fast DB read —
  // rewritten at write time by the background memory curator, so no LLM runs here.
  getUserProfile: (userId: string) =>
    send<{ profile: string; profile_updated_at: string | null }>(
      "GET",
      withUser("/api/user/profile", userId)
    ),

  listFacts: (userId: string, limit = 200) =>
    send<Fact[]>("GET", withUser("/api/facts", userId, `&limit=${limit}`)),

  // Toggle whether a fact is included in the agent's context. All facts default to important.
  setFactImportance: (factId: string, userId: string, important: boolean) =>
    send<{ fact_id: string; important: boolean }>("PATCH", `/api/facts/${factId}`, {
      user_id: userId,
      important,
    }),

  listDocuments: (conversationId: string, userId: string) =>
    send<DocumentMeta[]>(
      "GET",
      withUser(`/api/conversations/${conversationId}/documents`, userId)
    ),

  getDocument: (documentId: string, userId: string) =>
    send<DocumentFull>("GET", withUser(`/api/documents/${documentId}`, userId)),

  updateDocument: (
    documentId: string,
    userId: string,
    patch: { title?: string; content?: string }
  ) =>
    send<DocumentFull>("PUT", `/api/documents/${documentId}`, {
      user_id: userId,
      ...patch,
    }),

  deleteDocument: (documentId: string, userId: string) =>
    send<{ deleted: string }>("DELETE", withUser(`/api/documents/${documentId}`, userId)),

  // --- Local model manager (llama.cpp + HuggingFace) ----------------------------------------
  // System-level (machine-wide), so these carry no user_id.

  // The downloaded GGUF models (the local library).
  getModels: () => send<LocalModel[]>("GET", "/api/models"),

  // In-progress (and just-finished) downloads — to repopulate progress bars after a refresh.
  activeDownloads: () => send<ActiveDownload[]>("GET", "/api/models/downloads"),

  // Search HuggingFace for GGUF models.
  searchModels: (query: string, sort = "downloads", limit = 30) =>
    send<HfModel[]>(
      "GET",
      `/api/models/search?query=${encodeURIComponent(query)}&sort=${encodeURIComponent(
        sort
      )}&limit=${limit}`
    ),

  // A repo's GGUF files with per-quant fit badges + recommendations. `repoId` contains a slash and
  // the backend route is `{repo_id:path}`, so it's interpolated raw (its chars are URL-safe).
  listRepoFiles: (repoId: string, revision = "main") =>
    send<HfFile[]>(
      "GET",
      `/api/models/repo/${repoId}/files?revision=${encodeURIComponent(revision)}`
    ),

  // Recompute a recommendation + the copyable llama-server command for given overrides.
  recommendModel: (body: {
    size_bytes: number;
    quant?: string;
    repo_id?: string;
    filename?: string;
    requested_context?: number;
    kv_cache_type?: string;
  }) => send<RecommendResult>("POST", "/api/models/recommend", body),

  // Delete a downloaded GGUF (+ its manifest entry).
  deleteModel: (filename: string) =>
    send<{ deleted: string }>("DELETE", `/api/models/${encodeURIComponent(filename)}`),

  // The editable hardware profile (the recommendation source of truth).
  getHardware: () => send<HardwareProfile>("GET", "/api/hardware"),

  updateHardware: (profile: {
    gpus: { name: string; vram_mb: number }[];
    system_ram_mb: number;
    cpu_threads: number;
  }) => send<HardwareProfile>("PUT", "/api/hardware", profile),

  // Best-effort NVIDIA/system auto-detect (a suggestion the UI can then save).
  detectHardware: () => send<HardwareProfile>("POST", "/api/hardware/detect"),

  // Ping the configured llama-server: reachable? what model is it serving?
  llamacppStatus: () => send<LlamacppStatus>("GET", "/api/llamacpp/status"),

  // Recreate the local llama-server container to serve a downloaded GGUF (click-to-load). Tolerant
  // failures come back as `{ok:false, …}` at HTTP 200; only a guard/missing-file raises.
  loadModel: (body: { filename: string; requested_context?: number; kv_cache_type?: string }) =>
    send<LoadModelResult>("POST", "/api/llamacpp/load", body),
};
