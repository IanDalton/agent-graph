import { MessageCircle, Microscope, Network, Scale } from "lucide-react";

import type { Mode } from "@/types";

/** Maps a conversation mode to its sidebar icon. Only "regular" is reachable today;
 *  the rest are wired so future modes need no sidebar change. */
const ICONS: Record<Mode, typeof MessageCircle> = {
  regular: MessageCircle,
  research: Microscope,
  swarm: Network,
  council: Scale,
};

export function ModeIcon({ mode, className }: { mode: Mode; className?: string }) {
  const Icon = ICONS[mode] ?? MessageCircle;
  return <Icon className={className} />;
}

/** The selectable agent modes, shared by the new-chat picker (Canvas) and the composer's
 *  mode-switch chip (which only uses `mode`/`label`). */
export const MODE_OPTIONS: { mode: Mode; label: string; desc: string }[] = [
  { mode: "regular", label: "Regular chat", desc: "Memory-backed assistant" },
  { mode: "research", label: "Deep research", desc: "Multi-source, cited reports" },
  { mode: "swarm", label: "Agent swarm", desc: "Orchestrates parallel sub-agents" },
];
