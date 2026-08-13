import { AudioLines, Brain, Eye, Wrench } from "lucide-react";

import type { ModelCapabilities } from "@/types";
import { cn } from "@/lib/utils";

/** LM-Studio-style capability icons: each flag maps to a small lucide glyph, color + hover title. */
const META: { key: keyof ModelCapabilities; Icon: typeof Eye; title: string; cls: string }[] = [
  { key: "vision", Icon: Eye, title: "Vision — accepts image input", cls: "text-sky-400" },
  { key: "reasoning", Icon: Brain, title: "Reasoning — thinks before answering", cls: "text-cyan-400" },
  { key: "audio", Icon: AudioLines, title: "Audio — accepts audio input", cls: "text-violet-400" },
  { key: "tools", Icon: Wrench, title: "Tools — supports function calling", cls: "text-amber-400" },
];

/** A compact row of capability icons. Renders nothing when no capabilities are set. */
export function CapabilityIcons({
  caps,
  className,
}: {
  caps?: ModelCapabilities;
  className?: string;
}) {
  if (!caps) return null;
  const active = META.filter((m) => caps[m.key]);
  if (active.length === 0) return null;
  return (
    <div className={cn("flex shrink-0 items-center gap-1", className)}>
      {active.map(({ key, Icon, title, cls }) => (
        <span key={key} title={title} className="inline-flex">
          <Icon className={cn("size-3.5", cls)} aria-label={title} />
        </span>
      ))}
    </div>
  );
}
