import { useEffect, useState } from "react";
import { Bot, ChevronDown, ChevronRight, Sparkles, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useApp } from "@/state/appcontext";
import type { AgentSpec } from "@/types";
import { AgentConfigForm, NewAgentForm } from "@/panes/agentconfigform";

function AgentCard({ agent }: { agent: AgentSpec }) {
  const { deleteAgent } = useApp();
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-lg border border-border bg-background/40 p-2">
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="text-muted-foreground hover:text-foreground"
        >
          {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
        </button>
        <Bot className="size-3.5 shrink-0 text-muted-foreground" />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-xs font-medium">{agent.name}</span>
          {!open && agent.role && (
            <span className="block truncate text-[10px] text-muted-foreground">{agent.role}</span>
          )}
        </span>
        {(agent.skills?.length ?? 0) > 0 && (
          <span className="inline-flex items-center gap-0.5 text-[10px] text-primary">
            <Sparkles className="size-3" />
            {agent.skills.length}
          </span>
        )}
        <Button
          variant="ghost"
          size="icon"
          className="size-6 text-muted-foreground"
          onClick={() => deleteAgent(agent.agent_id)}
          title="Delete agent"
        >
          <Trash2 className="size-3.5" />
        </Button>
      </div>

      {open && (
        <div className="mt-2 pl-5">
          <AgentConfigForm agent={agent} />
        </div>
      )}
    </div>
  );
}

/** The swarm roster editor: view and edit each specialist's tools, skills and chart edges.
 *  Tools/skills set here are what the orchestrator dispatches the agent with. */
export function AgentRoster() {
  const { agents, refreshAgents } = useApp();
  useEffect(() => {
    refreshAgents();
  }, [refreshAgents]);

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm">
          <Bot className="size-3.5 text-muted-foreground" />
          Agent roster
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-2">
        <p className="text-[10px] text-muted-foreground">
          The specialists the orchestrator dispatches. Grant each the tools and skills its job needs
          (a skill that ships scripts also needs the sandbox tool).
        </p>
        {agents.map((a) => (
          <AgentCard key={a.agent_id} agent={a} />
        ))}
        {agents.length === 0 && (
          <p className="text-[11px] text-muted-foreground">
            No agents yet — they're seeded on your first swarm turn, or add one below.
          </p>
        )}
        <NewAgentForm />
      </CardContent>
    </Card>
  );
}
