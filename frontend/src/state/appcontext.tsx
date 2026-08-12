import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { api } from "@/api/client";
import { streamDownload } from "@/api/stream";
import { usePersistedState } from "@/hooks/usepersistedstate";
import { conversationLabel } from "@/panes/sidebar";
import type {
  ActiveDownload,
  AgentSpec,
  AppConfig,
  CatalogSkill,
  Conversation,
  DownloadEvent,
  DownloadProgress,
  HardwareProfile,
  HfFile,
  LlamacppStatus,
  LoadModelResult,
  LocalModel,
  Mode,
  Project,
  SettingsTab,
  SkillContent,
  SkillInfo,
  SwarmFlowState,
} from "@/types";

// Single source of the current user. Hardcoded for now; swapping in real auth later
// is a one-line change here, and every call already threads the id through.
const USER_ID = "default";

// Where the chosen model / thinking effort are persisted. Both selections live in the browser and
// are sent per-request (see useChat); the server keeps no such state. Empty string means "use the
// server default".
const MODEL_KEY = "agent-graph:model";
const EFFORT_KEY = "agent-graph:effort";
// The reading-mode toggle ("show internal steps"): default ON (today's full trace UI).
const SHOW_DEBUG_KEY = "agentgraph.showDebug";

// The URL reflects the open chat (`/c/<conversation_id>`) so a link reopens that exact chat.
// We drive it with the History API — no router dependency, since "the open chat" is a single
// piece of state. nginx prod (try_files -> index.html) and Vite dev both serve index.html for
// these paths.
const CHAT_PATH = /^\/c\/([^/?#]+)/;

function chatIdFromUrl(): string | null {
  const m = window.location.pathname.match(CHAT_PATH);
  return m ? decodeURIComponent(m[1]) : null;
}

function chatPath(id: string): string {
  return `/c/${encodeURIComponent(id)}`;
}

/** A document the UI should bring into focus (side panel → Documents tab → open it).
 *  `ts` makes re-featuring the same document retrigger the effect. */
export interface FeaturedDoc {
  id: string;
  ts: number;
}

interface AppState {
  userId: string;
  conversations: Conversation[];
  activeId: string | null;
  /** The active conversation's row, or null when none is selected/loaded. */
  activeConversation: Conversation | null;
  /** The project a new chat will be created into (set by selecting a project or a chat in one).
   *  null ⇒ new chats are ungrouped. */
  activeProjectId: string | null;
  /** Select a project (so "New Chat" lands in it); pass null to clear the selection. */
  selectProject: (id: string | null) => void;
  loading: boolean;
  /** True when the "new chat" mode picker should be shown in the canvas. */
  pendingNewChat: boolean;
  /** Runtime config (model/effort options, URLs). Fetched once; null until loaded. */
  config: AppConfig | null;
  /** The document to spotlight in the side panel (set when the agent creates one, or when the
   *  user clicks a document card in the chat). */
  featuredDoc: FeaturedDoc | null;
  featureDocument: (id: string) => void;
  /** Live orchestrator→agents activity for the swarm flow diagram (ContextPane). Updated by
   *  useChat as frames stream; null when no swarm turn is in flight. */
  swarmFlow: SwarmFlowState | null;
  setSwarmFlow: (flow: SwarmFlowState | null) => void;
  /** Selected model label, or "" to use the backend default. Sent per chat request. */
  model: string;
  setModel: (model: string) => void;
  /** Selected thinking-effort level, or "" to use the backend default. Sent per chat request. */
  effort: string;
  setEffort: (effort: string) => void;
  /** The reading-mode toggle: true (default) shows every internal step (today's full trace UI);
   *  false hides thinking/generic tool chips, collapses swarm lanes to summaries, and renders
   *  dispatch tools as compact pills. Persisted to localStorage. */
  showDebug: boolean;
  setShowDebug: (v: boolean) => void;
  selectConversation: (id: string) => void;
  /** Show the mode picker in the canvas (clears active conversation). */
  openNewChatPicker: () => void;
  /** Create and select a conversation; `mode` picks its agent profile. `projectId` its project —
   *  omit it to use the currently-selected project (`activeProjectId`). */
  newConversation: (mode?: Mode, projectId?: string | null) => Promise<void>;
  /** Switch a conversation's agent mode mid-thread; persists and takes effect next turn. */
  setConversationMode: (id: string, mode: Mode) => Promise<void>;
  /** Set a conversation's custom system prompt; persists and takes effect next turn. */
  setConversationSystemPrompt: (id: string, prompt: string) => Promise<void>;
  setConversationSwarmSettings: (
    id: string,
    patch: { swarm_max_parallel?: number; swarm_max_depth?: number }
  ) => Promise<void>;
  /** Move a conversation into a project (id) or out of one (null = ungrouped). */
  setConversationProject: (id: string, projectId: string | null) => Promise<void>;
  /** Pin/unpin a conversation (pinned float to the top of their group). */
  setConversationPinned: (id: string, pinned: boolean) => Promise<void>;
  /** Archive/unarchive a conversation (archived are hidden unless "Show archived" is on). */
  setConversationArchived: (id: string, archived: boolean) => Promise<void>;
  /** Permanently delete a conversation (and its messages/documents). */
  deleteConversation: (id: string) => Promise<void>;
  refreshConversations: () => Promise<Conversation[]>;
  /** Whether archived conversations are shown in the sidebar. */
  showArchived: boolean;
  setShowArchived: (show: boolean) => void;
  // --- Projects --------------------------------------------------------------------------
  projects: Project[];
  refreshProjects: () => Promise<Project[]>;
  /** Create a project and return it (does not select anything). */
  newProject: (title?: string) => Promise<Project | null>;
  /** Set a project's system prompt; persists and takes effect next turn. */
  setProjectSystemPrompt: (id: string, prompt: string) => Promise<void>;
  /** Rename a project. */
  setProjectTitle: (id: string, title: string) => Promise<void>;
  /** Cascade-delete a project (its conversations + non-global documents). */
  deleteProject: (id: string) => Promise<void>;
  /** The user's account-wide skill library (synced + authored). Active in every regular/research chat. */
  skills: SkillInfo[];
  /** The live marketplace catalog (name + description + installed) shown in the dialog. */
  catalog: CatalogSkill[];
  /** True while the catalog is being fetched from GitHub. */
  catalogLoading: boolean;
  /** Re-fetch the live marketplace catalog. */
  refreshCatalog: () => Promise<void>;
  /** Install a marketplace skill into the library (active everywhere). */
  installSkill: (name: string) => Promise<void>;
  /** Remove a skill from the library (uninstall / delete authored). */
  removeSkill: (name: string) => Promise<void>;
  /** Create or edit (by name) a user-authored skill, then refresh. */
  saveSkill: (draft: { name: string; description: string; body: string }) => Promise<void>;
  /** Fetch a skill's full content (body + files) for the editor. */
  getSkillContent: (name: string) => Promise<SkillContent>;
  /** The user's swarm roster (AgentSpecs). Loaded for swarm conversations. */
  agents: AgentSpec[];
  refreshAgents: () => Promise<void>;
  createAgent: (agent: Omit<AgentSpec, "agent_id">) => Promise<void>;
  /** Resolves `true` on success, `false` on a caught failure (never rejects) — the optimistic
   *  local patch already applied either way; callers that need to surface the failure (e.g. the
   *  roster org-chart's inline error strip) check the boolean. */
  updateAgent: (
    agentId: string,
    patch: Partial<Omit<AgentSpec, "agent_id" | "name">>
  ) => Promise<boolean>;
  /** Resolves `true` on success, `false` on a caught failure (never rejects); see `updateAgent`. */
  deleteAgent: (agentId: string) => Promise<boolean>;
  // --- Settings page (gear in the sidebar header) ----------------------------------------
  /** Whether the unified Settings page (Models / Skills / Config) is open. */
  settingsOpen: boolean;
  /** Which Settings section to show when it opens (the gear / a deep-link sets this). */
  settingsInitialTab: SettingsTab;
  openSettings: (tab?: SettingsTab) => void;
  closeSettings: () => void;
  // --- Local model manager (llama.cpp) ---------------------------------------------------
  /** The downloaded local GGUF models (Library tab + composer picker). */
  localModels: LocalModel[];
  /** The editable hardware profile (the recommendation source of truth); null until loaded. */
  hardware: HardwareProfile | null;
  /** Persist the user-entered hardware profile (source = "manual"). */
  saveHardware: (profile: {
    gpus: { name: string; vram_mb: number }[];
    system_ram_mb: number;
    cpu_threads: number;
  }) => Promise<void>;
  /** Best-effort NVIDIA/system auto-detect (a suggestion; not saved until saveHardware). */
  detectHardware: () => Promise<HardwareProfile | null>;
  /** llama-server connectivity + served model; null until first checked. */
  llamacppStatus: LlamacppStatus | null;
  refreshLlamacppStatus: () => Promise<void>;
  /** Live download progress keyed by `${repo_id}/${file_path}`; lives here (not in the tab) so it
   *  survives tab switches, closing the Settings dialog, and a page refresh (via refreshDownloads). */
  downloads: Record<string, DownloadProgress>;
  /** Start (or re-surface) a GGUF download; progress flows into `downloads` + refreshes the library. */
  startDownload: (repoId: string, file: HfFile) => void;
  /** Delete a downloaded GGUF, then refresh the library. */
  deleteModel: (filename: string) => Promise<void>;
  /** The filename currently being loaded onto the llama-server (drives the per-card spinner), or null. */
  loadingModel: string | null;
  /** Recreate the local llama-server to serve a downloaded GGUF; refreshes status on success. */
  loadModel: (
    filename: string,
    opts?: { requested_context?: number; kv_cache_type?: string }
  ) => Promise<LoadModelResult>;
}

const AppContext = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [pendingNewChat, setPendingNewChat] = useState(false);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [featuredDoc, setFeaturedDoc] = useState<FeaturedDoc | null>(null);
  const [swarmFlow, setSwarmFlow] = useState<SwarmFlowState | null>(null);
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [catalog, setCatalog] = useState<CatalogSkill[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [agents, setAgents] = useState<AgentSpec[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [showArchived, setShowArchived] = useState(false);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsInitialTab, setSettingsInitialTab] = useState<SettingsTab>("models");
  const [localModels, setLocalModels] = useState<LocalModel[]>([]);
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [llamacppStatus, setLlamacppStatus] = useState<LlamacppStatus | null>(null);
  const [loadingModel, setLoadingModel] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<Record<string, DownloadProgress>>({});
  // Keys with a live SSE attached, so re-attach (start + refresh) never opens two streams for one file.
  const attachedDownloads = useRef<Set<string>>(new Set());

  const featureDocument = useCallback((id: string) => {
    setFeaturedDoc({ id, ts: Date.now() });
  }, []);

  const readStored = (key: string) => {
    try {
      return localStorage.getItem(key) ?? "";
    } catch {
      return "";
    }
  };
  const writeStored = (key: string, value: string) => {
    try {
      if (value) localStorage.setItem(key, value);
      else localStorage.removeItem(key);
    } catch {
      // Private-mode / disabled storage: keep the in-memory selection, just don't persist.
    }
  };

  const [model, setModelState] = useState<string>(() => readStored(MODEL_KEY));
  const setModel = useCallback((next: string) => {
    setModelState(next);
    writeStored(MODEL_KEY, next);
  }, []);

  const [effort, setEffortState] = useState<string>(() => readStored(EFFORT_KEY));
  const setEffort = useCallback((next: string) => {
    setEffortState(next);
    writeStored(EFFORT_KEY, next);
  }, []);

  const [showDebug, setShowDebug] = usePersistedState(SHOW_DEBUG_KEY, () => {
    try {
      const raw = localStorage.getItem(SHOW_DEBUG_KEY);
      return raw === null ? true : raw === "true";
    } catch {
      return true;
    }
  });

  // Fetch runtime config once so the composer and the config card share one source (and one
  // network call). Best-effort: a failure just leaves config null and the selectors fall back.
  useEffect(() => {
    api.getConfig().then(setConfig).catch((e) => console.error("config", e));
  }, []);

  const refreshConversations = useCallback(async () => {
    const rows = await api.listConversations(USER_ID, showArchived);
    setConversations(rows);
    return rows;
  }, [showArchived]);

  const refreshProjects = useCallback(async () => {
    const rows = await api.listProjects(USER_ID);
    setProjects(rows);
    return rows;
  }, []);

  const openNewChatPicker = useCallback(() => {
    setActiveId(null);
    setFeaturedDoc(null);
    setSwarmFlow(null);
    setPendingNewChat(true);
  }, []);

  const newConversation = useCallback(
    async (mode: Mode = "regular", projectId?: string | null) => {
      // Default a new chat into the currently-selected project (so picking a project then
      // "New Chat" lands there); an explicit argument (incl. null for ungrouped) wins.
      const target = projectId === undefined ? activeProjectId : projectId;
      const convo = await api.createConversation(USER_ID, undefined, mode, target);
      // The server stamps project_id but may echo it back null in the create response shape;
      // ensure the local row carries it so the sidebar groups the new chat correctly.
      setConversations((prev) => [{ ...convo, project_id: target }, ...prev]);
      setActiveId(convo.conversation_id);
      setActiveProjectId(target);
      setFeaturedDoc(null);
      setSwarmFlow(null);
      setPendingNewChat(false);
    },
    [activeProjectId]
  );

  const selectConversation = useCallback(
    (id: string) => {
      setActiveId(id);
      // Follow the conversation's project so a subsequent "New Chat" continues in the same place.
      const conv = conversations.find((c) => c.conversation_id === id);
      setActiveProjectId(conv?.project_id ?? null);
      setFeaturedDoc(null);
      setSwarmFlow(null);
      setPendingNewChat(false);
    },
    [conversations]
  );

  const selectProject = useCallback((id: string | null) => {
    setActiveProjectId(id);
  }, []);

  /** Shared optimistic-update shape: apply the local patch immediately, run the api call, and on
   *  failure log it and re-sync from the server (so a failed write never leaves stale local state).
   *  Resolves `true` on success, `false` on a caught failure — callers that need to surface the
   *  error (e.g. rosterchart.tsx's inline error strip) check the boolean; callers that don't care
   *  (most of the ones below) simply ignore it. Never rejects. */
  const optimistic = useCallback(
    async (
      apply: () => void,
      call: () => Promise<unknown>,
      label: string,
      refresh: () => Promise<unknown>
    ): Promise<boolean> => {
      apply();
      try {
        await call();
        return true;
      } catch (err) {
        console.error(label, err);
        refresh().catch(() => {});
        return false;
      }
    },
    []
  );

  /** Optimistically merge a patch onto one local conversation row. */
  const patchConversationRow = useCallback((id: string, patch: Partial<Conversation>) => {
    setConversations((prev) =>
      prev.map((c) => (c.conversation_id === id ? { ...c, ...patch } : c))
    );
  }, []);

  // Optimistically flip the local row so the sidebar icon and the Canvas renderer switch
  // immediately; the next turn re-reads the persisted mode from the server.
  const setConversationMode = useCallback(
    async (id: string, mode: Mode) => {
      await optimistic(
        () => patchConversationRow(id, { mode }),
        () => api.updateConversation(id, USER_ID, { mode }),
        "failed to update conversation mode",
        refreshConversations
      );
    },
    [optimistic, patchConversationRow, refreshConversations]
  );

  // Optimistically store the prompt on the local row; it takes effect on the next turn.
  const setConversationSystemPrompt = useCallback(
    async (id: string, prompt: string) => {
      await optimistic(
        () => patchConversationRow(id, { system_prompt: prompt }),
        () => api.updateConversation(id, USER_ID, { system_prompt: prompt }),
        "failed to update conversation system prompt",
        refreshConversations
      );
    },
    [optimistic, patchConversationRow, refreshConversations]
  );

  // Optimistically merge the bounds onto the local row; they take effect on the next turn.
  const setConversationSwarmSettings = useCallback(
    async (id: string, patch: { swarm_max_parallel?: number; swarm_max_depth?: number }) => {
      await optimistic(
        () => patchConversationRow(id, patch),
        () => api.updateConversation(id, USER_ID, patch),
        "failed to update conversation swarm settings",
        refreshConversations
      );
    },
    [optimistic, patchConversationRow, refreshConversations]
  );

  const setConversationProject = useCallback(
    async (id: string, projectId: string | null) => {
      await optimistic(
        () => {
          patchConversationRow(id, { project_id: projectId });
          // If the moved chat is the active one, follow it so "New Chat" lands in its new project.
          setActiveProjectId((prev) => (id === activeId ? projectId : prev));
        },
        () => api.updateConversation(id, USER_ID, { project_id: projectId }),
        "failed to move conversation",
        refreshConversations
      );
    },
    [activeId, optimistic, patchConversationRow, refreshConversations]
  );

  const setConversationPinned = useCallback(
    async (id: string, pinned: boolean) => {
      await optimistic(
        () =>
          setConversations((prev) => {
            const next = prev.map((c) =>
              c.conversation_id === id ? { ...c, pinned } : c
            );
            // Keep pinned-first ordering locally so the row jumps to the top immediately.
            return [...next].sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned));
          }),
        () => api.updateConversation(id, USER_ID, { pinned }),
        "failed to pin conversation",
        refreshConversations
      );
    },
    [optimistic, refreshConversations]
  );

  const setConversationArchived = useCallback(
    async (id: string, archived: boolean) => {
      await optimistic(
        () => {
          // Drop it from the list immediately when archiving (unless archived are shown).
          setConversations((prev) =>
            archived && !showArchived
              ? prev.filter((c) => c.conversation_id !== id)
              : prev.map((c) => (c.conversation_id === id ? { ...c, archived } : c))
          );
          if (archived && activeId === id) setActiveId(null);
        },
        () => api.updateConversation(id, USER_ID, { archived }),
        "failed to archive conversation",
        refreshConversations
      );
    },
    [activeId, showArchived, optimistic, refreshConversations]
  );

  const deleteConversation = useCallback(
    async (id: string) => {
      await optimistic(
        () => {
          setConversations((prev) => prev.filter((c) => c.conversation_id !== id));
          if (activeId === id) setActiveId(null);
        },
        () => api.deleteConversation(id, USER_ID),
        "failed to delete conversation",
        refreshConversations
      );
    },
    [activeId, optimistic, refreshConversations]
  );

  const newProject = useCallback(async (title?: string) => {
    try {
      const project = await api.createProject(USER_ID, title);
      setProjects((prev) => [project, ...prev]);
      return project;
    } catch (err) {
      console.error("failed to create project", err);
      return null;
    }
  }, []);

  /** Optimistically merge a patch onto one local project row. */
  const patchProjectRow = useCallback((id: string, patch: Partial<Project>) => {
    setProjects((prev) =>
      prev.map((p) => (p.project_id === id ? { ...p, ...patch } : p))
    );
  }, []);

  const setProjectSystemPrompt = useCallback(
    async (id: string, prompt: string) => {
      await optimistic(
        () => patchProjectRow(id, { system_prompt: prompt }),
        () => api.updateProject(id, USER_ID, { system_prompt: prompt }),
        "failed to update project prompt",
        refreshProjects
      );
    },
    [optimistic, patchProjectRow, refreshProjects]
  );

  const setProjectTitle = useCallback(
    async (id: string, title: string) => {
      await optimistic(
        () => patchProjectRow(id, { title }),
        () => api.updateProject(id, USER_ID, { title }),
        "failed to rename project",
        refreshProjects
      );
    },
    [optimistic, patchProjectRow, refreshProjects]
  );

  const deleteProject = useCallback(
    async (id: string) => {
      if (!id) return;
      // Optimistically drop the project and ONLY its member conversations. Normalize project_id to
      // null so an ungrouped chat (project_id null/undefined) is never matched and removed.
      setActiveProjectId((prev) => (prev === id ? null : prev));
      setProjects((prev) => prev.filter((p) => p.project_id !== id));
      setConversations((prev) => {
        const removed = prev
          .filter((c) => (c.project_id ?? null) === id)
          .map((c) => c.conversation_id);
        if (activeId && removed.includes(activeId)) setActiveId(null);
        return prev.filter((c) => (c.project_id ?? null) !== id);
      });
      try {
        await api.deleteProject(id, USER_ID);
      } catch (err) {
        console.error("failed to delete project", err);
      } finally {
        // Reconcile with the server's actual cascade result (source of truth) so the local
        // optimistic guess can never strand or drop the wrong conversations.
        refreshProjects().catch(() => {});
        refreshConversations().catch(() => {});
      }
    },
    [activeId, refreshProjects, refreshConversations]
  );

  const refreshSkills = useCallback(async () => {
    try {
      setSkills(await api.listSkills(USER_ID));
    } catch (err) {
      console.error("failed to load skills", err);
    }
  }, []);

  const refreshCatalog = useCallback(async () => {
    setCatalogLoading(true);
    try {
      setCatalog(await api.getSkillCatalog(USER_ID));
    } catch (err) {
      console.error("failed to load skill catalog", err);
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  // Install a marketplace skill into the account library (active in every regular/research chat).
  const installSkill = useCallback(
    async (name: string) => {
      try {
        await api.syncSkills(USER_ID, [name]);
      } catch (err) {
        console.error("failed to install skill", err);
      }
      refreshSkills().catch(() => {});
      refreshCatalog().catch(() => {});
    },
    [refreshSkills, refreshCatalog]
  );

  // Remove a skill from the library (uninstall a synced one or delete an authored one).
  const removeSkill = useCallback(
    async (name: string) => {
      try {
        await api.deleteSkill(USER_ID, name);
      } catch (err) {
        console.error("failed to remove skill", err);
      }
      refreshSkills().catch(() => {});
      refreshCatalog().catch(() => {});
    },
    [refreshSkills, refreshCatalog]
  );

  const saveSkill = useCallback(
    async (draft: { name: string; description: string; body: string }) => {
      await api.createSkill(USER_ID, draft);
      refreshSkills().catch(() => {});
      refreshCatalog().catch(() => {});
    },
    [refreshSkills, refreshCatalog]
  );

  const getSkillContent = useCallback((name: string) => api.getSkillContent(USER_ID, name), []);

  const refreshAgents = useCallback(async () => {
    try {
      setAgents(await api.listAgents(USER_ID));
    } catch (err) {
      console.error("failed to load agents", err);
    }
  }, []);

  const createAgent = useCallback(
    async (agent: Omit<AgentSpec, "agent_id">) => {
      try {
        await api.createAgent(USER_ID, agent);
        await refreshAgents();
      } catch (err) {
        console.error("failed to create agent", err);
        throw err;
      }
    },
    [refreshAgents]
  );

  const updateAgent = useCallback(
    (agentId: string, patch: Partial<Omit<AgentSpec, "agent_id" | "name">>) =>
      optimistic(
        () =>
          setAgents((prev) =>
            prev.map((a) => (a.agent_id === agentId ? { ...a, ...patch } : a))
          ),
        () => api.updateAgent(agentId, USER_ID, patch),
        "failed to update agent",
        refreshAgents
      ),
    [optimistic, refreshAgents]
  );

  const deleteAgent = useCallback(
    (agentId: string) =>
      optimistic(
        () => setAgents((prev) => prev.filter((a) => a.agent_id !== agentId)),
        () => api.deleteAgent(agentId, USER_ID),
        "failed to delete agent",
        refreshAgents
      ),
    [optimistic, refreshAgents]
  );

  // --- Local model manager ----------------------------------------------------------------
  const refreshModels = useCallback(async () => {
    try {
      setLocalModels(await api.getModels());
    } catch (err) {
      console.error("failed to load local models", err);
    }
  }, []);

  const refreshHardware = useCallback(async () => {
    try {
      setHardware(await api.getHardware());
    } catch (err) {
      console.error("failed to load hardware profile", err);
    }
  }, []);

  const refreshLlamacppStatus = useCallback(async () => {
    try {
      setLlamacppStatus(await api.llamacppStatus());
    } catch (err) {
      console.error("failed to check llama-server status", err);
    }
  }, []);

  // Open (or re-open, after a refresh) the SSE for one download and pipe its frames into `downloads`.
  // Guarded by `attachedDownloads` so startDownload + refreshDownloads can't double-attach one file.
  const attachDownload = useCallback(
    (body: { repo_id: string; file_path: string; revision?: string; quant?: string }, key: string) => {
      if (attachedDownloads.current.has(key)) return;
      attachedDownloads.current.add(key);
      streamDownload(body, (event: DownloadEvent) => {
        setDownloads((prev) => {
          if (event.type === "progress") {
            return {
              ...prev,
              [key]: {
                downloaded: event.downloaded,
                total: event.total,
                status: "downloading",
                speed_bps: event.speed_bps,
                eta_seconds: event.eta_seconds,
              },
            };
          }
          if (event.type === "done") {
            return { ...prev, [key]: { downloaded: event.size_bytes, total: event.size_bytes, status: "done" } };
          }
          return { ...prev, [key]: { downloaded: 0, total: 0, status: "error", message: event.message } };
        });
        if (event.type === "done") refreshModels().catch(() => {});
      })
        .catch((err) => {
          setDownloads((prev) => ({
            ...prev,
            [key]: { downloaded: prev[key]?.downloaded ?? 0, total: prev[key]?.total ?? 0, status: "error", message: String(err) },
          }));
        })
        .finally(() => {
          attachedDownloads.current.delete(key);
        });
    },
    [refreshModels]
  );

  const startDownload = useCallback(
    (repoId: string, file: HfFile) => {
      const key = `${repoId}/${file.path}`;
      setDownloads((prev) => ({ ...prev, [key]: { downloaded: 0, total: file.size_bytes, status: "downloading" } }));
      attachDownload({ repo_id: repoId, file_path: file.path, quant: file.quant }, key);
    },
    [attachDownload]
  );

  const refreshDownloads = useCallback(async () => {
    let active: ActiveDownload[];
    try {
      active = await api.activeDownloads();
    } catch {
      return;
    }
    if (active.length === 0) return;
    setDownloads((prev) => {
      const next = { ...prev };
      for (const d of active) {
        next[`${d.repo_id}/${d.file_path}`] = {
          downloaded: d.downloaded,
          total: d.total,
          status: d.status,
          message: d.message || undefined,
          speed_bps: d.speed_bps,
          eta_seconds: d.eta_seconds,
        };
      }
      return next;
    });
    // Re-attach the live stream for anything still running (no-op if already attached).
    for (const d of active) {
      if (d.status === "downloading") {
        attachDownload({ repo_id: d.repo_id, file_path: d.file_path, quant: d.quant }, `${d.repo_id}/${d.file_path}`);
      }
    }
  }, [attachDownload]);

  const openSettings = useCallback(
    (tab: SettingsTab = "models") => {
      setSettingsInitialTab(tab);
      setSettingsOpen(true);
      // Eagerly load everything the page shows (merges what the old Models/Skills dialogs did).
      refreshModels().catch(() => {});
      refreshHardware().catch(() => {});
      refreshLlamacppStatus().catch(() => {});
      refreshCatalog().catch(() => {});
      refreshDownloads().catch(() => {});
    },
    [refreshModels, refreshHardware, refreshLlamacppStatus, refreshCatalog, refreshDownloads]
  );

  const closeSettings = useCallback(() => setSettingsOpen(false), []);

  const saveHardware = useCallback(
    async (profile: {
      gpus: { name: string; vram_mb: number }[];
      system_ram_mb: number;
      cpu_threads: number;
    }) => {
      try {
        setHardware(await api.updateHardware(profile));
      } catch (err) {
        console.error("failed to save hardware profile", err);
        refreshHardware().catch(() => {});
        throw err; // let the Hardware tab show a save error instead of silently failing
      }
    },
    [refreshHardware]
  );

  const detectHardware = useCallback(async () => {
    try {
      return await api.detectHardware();
    } catch (err) {
      console.error("failed to auto-detect hardware", err);
      return null;
    }
  }, []);

  const deleteModel = useCallback(
    async (filename: string) => {
      setLocalModels((prev) => prev.filter((m) => m.filename !== filename));
      try {
        await api.deleteModel(filename);
      } catch (err) {
        console.error("failed to delete model", err);
      }
      refreshModels().catch(() => {});
    },
    [refreshModels]
  );

  const loadModel = useCallback(
    async (
      filename: string,
      opts?: { requested_context?: number; kv_cache_type?: string }
    ): Promise<LoadModelResult> => {
      setLoadingModel(filename);
      try {
        const res = await api.loadModel({ filename, ...opts });
        if (res.ok) await refreshLlamacppStatus().catch(() => {});
        return res;
      } catch (err) {
        console.error("failed to load model", err);
        return { ok: false, error: String(err) };
      } finally {
        setLoadingModel(null);
      }
    },
    [refreshLlamacppStatus]
  );

  // Load the skill library once so the Configuration card has it.
  useEffect(() => {
    refreshSkills();
  }, [refreshSkills]);

  // Repopulate + re-attach any in-progress downloads on first mount, so a page refresh mid-download
  // shows its progress again (the backend keeps the download running across the dropped connection).
  useEffect(() => {
    refreshDownloads().catch(() => {});
  }, [refreshDownloads]);

  // Load the projects list once for the sidebar groups (best-effort).
  useEffect(() => {
    refreshProjects().catch(() => {});
  }, [refreshProjects]);

  // Initial load: fetch conversations and select the most recent (or create one).
  useEffect(() => {
    (async () => {
      try {
        const rows = await refreshConversations();
        // Deep-link: prefer the chat named in the URL when it's one of ours; otherwise fall back
        // to the most recent (an unknown/foreign/archived id degrades gracefully, no 404).
        const urlId = chatIdFromUrl();
        const target =
          urlId && rows.some((r) => r.conversation_id === urlId)
            ? urlId
            : rows.length > 0
              ? rows[0].conversation_id
              : null;
        if (target) {
          setActiveId(target);
          // Follow the loaded conversation's project so its group is expanded and a New Chat
          // continues in the same place.
          setActiveProjectId(
            rows.find((r) => r.conversation_id === target)?.project_id ?? null
          );
        } else {
          setPendingNewChat(true);
        }
      } catch (err) {
        console.error("failed to load conversations", err);
      } finally {
        setLoading(false);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Mirror the active chat into the URL so it's shareable. First write replaces (no bogus history
  // entry on load); later writes push so Back/Forward walk chat history. The already-matches guard
  // makes this a no-op when the URL is already correct — including right after a popstate-driven
  // select, so navigating Back doesn't re-push.
  const didInitUrl = useRef(false);
  useEffect(() => {
    // Don't touch the URL until the initial load has resolved — otherwise this fires on mount
    // while activeId is still null and would replace the deep-link (/c/<id>) with "/" before the
    // async load gets to read it.
    if (loading) return;
    const want = activeId ? chatPath(activeId) : "/";
    if (window.location.pathname === want) {
      didInitUrl.current = true;
      return;
    }
    if (!didInitUrl.current) {
      window.history.replaceState({}, "", want);
      didInitUrl.current = true;
    } else {
      window.history.pushState({}, "", want);
    }
  }, [activeId, loading]);

  // Browser Back/Forward: follow the URL to the chat it names (when it's one we have loaded).
  useEffect(() => {
    const onPop = () => {
      const id = chatIdFromUrl();
      if (id && conversations.some((c) => c.conversation_id === id)) {
        selectConversation(id);
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [conversations, selectConversation]);

  // Tab title follows the open chat (and updates when its title later fills in after a turn).
  useEffect(() => {
    const conv = conversations.find((c) => c.conversation_id === activeId);
    document.title = conv ? `${conversationLabel(conv)} · agent-graph` : "agent-graph";
  }, [activeId, conversations]);

  // One-time cleanup: prune leftover **empty, untitled** projects (junk from before projects
  // required a name). Safe — they hold no conversations, so nothing is lost — and it runs once,
  // only after conversations have loaded (so "empty" is accurate). New untitled projects can no
  // longer be created, so this never fights the user.
  const prunedRef = useRef(false);
  useEffect(() => {
    if (loading || prunedRef.current || projects.length === 0) return;
    prunedRef.current = true;
    const usedProjectIds = new Set(
      conversations.map((c) => c.project_id ?? null).filter(Boolean)
    );
    const junk = projects.filter(
      (p) => !(p.title && p.title.trim()) && !usedProjectIds.has(p.project_id)
    );
    junk.forEach((p) => void deleteProject(p.project_id));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading, projects]);

  // Re-fetch when the "Show archived" toggle flips so archived rows appear/disappear.
  useEffect(() => {
    if (!loading) refreshConversations().catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showArchived]);

  const activeConversation =
    conversations.find((c) => c.conversation_id === activeId) ?? null;

  return (
    <AppContext.Provider
      value={{
        userId: USER_ID,
        conversations,
        activeId,
        activeConversation,
        activeProjectId,
        selectProject,
        loading,
        pendingNewChat,
        config,
        featuredDoc,
        featureDocument,
        swarmFlow,
        setSwarmFlow,
        model,
        setModel,
        effort,
        setEffort,
        showDebug,
        setShowDebug,
        selectConversation,
        openNewChatPicker,
        newConversation,
        setConversationMode,
        setConversationSystemPrompt,
        setConversationSwarmSettings,
        setConversationProject,
        setConversationPinned,
        setConversationArchived,
        deleteConversation,
        refreshConversations,
        showArchived,
        setShowArchived,
        projects,
        refreshProjects,
        newProject,
        setProjectSystemPrompt,
        setProjectTitle,
        deleteProject,
        skills,
        catalog,
        catalogLoading,
        refreshCatalog,
        installSkill,
        removeSkill,
        saveSkill,
        getSkillContent,
        agents,
        refreshAgents,
        createAgent,
        updateAgent,
        deleteAgent,
        settingsOpen,
        settingsInitialTab,
        openSettings,
        closeSettings,
        localModels,
        hardware,
        saveHardware,
        detectHardware,
        llamacppStatus,
        refreshLlamacppStatus,
        downloads,
        startDownload,
        deleteModel,
        loadingModel,
        loadModel,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp(): AppState {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used within AppProvider");
  return ctx;
}
