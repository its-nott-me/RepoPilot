"""
Interactive Rich-powered Terminal Chat REPL for RepoPilot.
Multi-turn conversational interface with command shortcuts for
evidence inspection, hypothesis review, and state management.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from rich.prompt import Prompt

from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.llm_client import BaseLLMClient, get_llm_client
from repopilot.cli.formatters import print_banner, render_step_card, render_evidence_table, render_final_response


console = Console()

HELP_TEXT = """
[bold cyan]RepoPilot Chat Commands:[/]
  [bold green]/help[/]       — Show this help message
  [bold green]/evidence[/]   — Display the evidence ledger
  [bold green]/hypo[/]       — Display current hypotheses
  [bold green]/state[/]      — Show full investigation state summary
  [bold green]/export [file][/] — Export investigation report to Markdown
  [bold green]/clear[/]      — Start a new investigation session
  [bold green]/exit[/]       — Exit the chat session
  [bold green]/quit[/]       — Exit the chat session

[dim]Type any question to begin an investigation. Multi-turn follow-ups are supported.[/]
"""


class TerminalChat:
    """Rich-powered multi-turn terminal chat for RepoPilot investigations."""

    def __init__(self, repo_path: str, llm_client: Optional[BaseLLMClient] = None):
        self.repo_path = Path(repo_path).resolve()
        self.llm = llm_client or get_llm_client()
        self.history: list[dict] = []
        self._last_result: Optional[dict] = None

    def _create_orchestrator(self) -> InvestigationOrchestrator:
        return InvestigationOrchestrator(
            repo_path=str(self.repo_path),
            llm_client=self.llm,
            on_step_callback=self._on_step,
        )

    def _on_step(self, step_info: dict):
        """Render each agent iteration as a collapsible step card."""
        render_step_card(step_info)

    def _show_evidence(self):
        if not self._last_result:
            console.print("[yellow]No investigation has been run yet. Ask a question first.[/]")
            return
        evidence = self._last_result.get("state", {}).get("evidence", [])
        if evidence:
            render_evidence_table(evidence)
        else:
            console.print("[dim]No evidence collected yet.[/]")

    def _show_hypotheses(self):
        if not self._last_result:
            console.print("[yellow]No investigation has been run yet. Ask a question first.[/]")
            return
        hypotheses = self._last_result.get("state", {}).get("hypotheses", [])
        if not hypotheses:
            console.print("[dim]No hypotheses formulated yet.[/]")
            return
        table = Table(title="Hypotheses", border_style="cyan")
        table.add_column("ID", style="bold cyan", width=6)
        table.add_column("Description", style="white")
        table.add_column("Status", style="yellow", width=12)
        table.add_column("Supporting", style="green", width=14)
        table.add_column("Contradicting", style="red", width=14)
        for h in hypotheses:
            status_style = {"open": "yellow", "supported": "bold green", "rejected": "bold red"}.get(h.get("status", "open"), "white")
            table.add_row(
                h.get("id", ""),
                h.get("description", ""),
                f"[{status_style}]{h.get('status', 'open').upper()}[/{status_style}]",
                ", ".join(h.get("supporting_evidence", [])),
                ", ".join(h.get("contradicting_evidence", [])),
            )
        console.print(table)

    def _show_state(self):
        if not self._last_result:
            console.print("[yellow]No investigation has been run yet. Ask a question first.[/]")
            return
        state = self._last_result.get("state", {})
        content = (
            f"[bold cyan]Goal:[/] {state.get('goal', 'N/A')}\n"
            f"[bold cyan]Status:[/] {state.get('status', 'N/A')}\n"
            f"[bold cyan]Iterations:[/] {state.get('iteration_count', 0)}\n"
            f"[bold cyan]Files Examined:[/] {', '.join(state.get('files_examined', [])) or 'None'}\n"
            f"[bold cyan]Tests Run:[/] {', '.join(state.get('tests_run', [])) or 'None'}\n"
            f"[bold cyan]Evidence Count:[/] {len(state.get('evidence', []))}\n"
            f"[bold cyan]Findings Count:[/] {len(state.get('findings', []))}\n"
            f"[bold cyan]Hypotheses Count:[/] {len(state.get('hypotheses', []))}\n"
            f"[bold cyan]Exec Time:[/] {state.get('total_execution_time_sec', 0):.2f}s"
        )
        console.print(Panel(content, title="Investigation State", border_style="cyan"))

    def _export_report(self, filename: Optional[str] = None):
        if not self.history:
            console.print("[yellow]No investigation turns to export yet.[/]")
            return
        out_path = Path(filename.strip()) if filename and filename.strip() else Path(f"repopilot_report_{self.repo_path.name}.md")
        lines = [
            "# RepoPilot Investigation Report",
            f"- **Repository**: `{self.repo_path.name}` (`{self.repo_path}`)",
            f"- **LLM Provider**: `{type(self.llm).__name__}`",
            "",
            "## Investigation Dialog",
            "",
        ]
        for idx, turn in enumerate(self.history, 1):
            q = turn.get("question", "")
            res = turn.get("result", {})
            ans = res.get("final_answer", {})
            lines.append(f"### Turn {idx}: {q}\n")
            lines.append(f"**Conclusion**:\n{ans.get('conclusion', 'N/A')}\n")
            if ans.get("investigation"):
                lines.append(f"**Investigation Details**:\n{ans.get('investigation')}\n")
            if ans.get("evidence"):
                lines.append(f"**Evidence Citations**:\n{ans.get('evidence')}\n")
            if ans.get("uncertainty"):
                lines.append(f"**Uncertainty & Gaps**:\n{ans.get('uncertainty')}\n")
            lines.append("---")

        if self._last_result:
            state = self._last_result.get("state", {})
            evidence = state.get("evidence", [])
            if evidence:
                lines.append("\n## Evidence Ledger")
                lines.append("| ID | Type | Location / Target | Verified |")
                lines.append("|---|---|---|---|")
                for ev in evidence:
                    loc = ev.get("path") or ev.get("commit") or ev.get("test_identifier") or "-"
                    if ev.get("start_line"):
                        loc = f"{loc}:{ev.get('start_line')}-{ev.get('end_line') or ''}"
                    ver = "Yes" if ev.get("verified") else "Candidate"
                    lines.append(f"| {ev.get('id', '')} | {ev.get('type', '')} | `{loc}` | {ver} |")

            hypotheses = state.get("hypotheses", [])
            if hypotheses:
                lines.append("\n## Hypotheses")
                for h in hypotheses:
                    lines.append(f"- **[{h.get('status', 'open').upper()}] {h.get('id', '')}**: {h.get('description', '')}")
                    if h.get("supporting_evidence"):
                        lines.append(f"  - Supporting: {', '.join(h['supporting_evidence'])}")
                    if h.get("contradicting_evidence"):
                        lines.append(f"  - Contradicting: {', '.join(h['contradicting_evidence'])}")

        out_path.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"[bold green]Report successfully exported to:[/] [cyan]{out_path.resolve()}[/]")

    def run(self):
        """Start the interactive REPL chat session."""
        print_banner()
        console.print(f"\n[cyan]Repository:[/] [bold]{self.repo_path}[/]")
        console.print(f"[cyan]LLM Provider:[/] [bold]{type(self.llm).__name__}[/]\n")
        console.print(HELP_TEXT)

        while True:
            try:
                user_input = Prompt.ask("[bold cyan]🔍 You[/]")
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Goodbye![/]")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle commands
            cmd = user_input.lower()
            if cmd in ("/exit", "/quit"):
                console.print("[dim]Goodbye![/]")
                break
            elif cmd == "/help":
                console.print(HELP_TEXT)
                continue
            elif cmd == "/evidence":
                self._show_evidence()
                continue
            elif cmd in ("/hypo", "/hypotheses"):
                self._show_hypotheses()
                continue
            elif cmd == "/state":
                self._show_state()
                continue
            elif cmd.startswith("/export"):
                parts = user_input.split(maxsplit=1)
                fname = parts[1] if len(parts) > 1 else None
                self._export_report(fname)
                continue
            elif cmd == "/clear":
                self._last_result = None
                self.history.clear()
                console.print("[green]Session cleared. Ask a new question to start a fresh investigation.[/]")
                continue

            # Run investigation with multi-turn context
            console.print(f"\n[bold yellow]🤖 RepoPilot[/] [dim]investigating...[/]\n")
            orchestrator = self._create_orchestrator()

            try:
                prev_state = self._last_result.get("state") if self._last_result else None
                result = orchestrator.investigate(
                    user_input,
                    conversation_history=self.history,
                    session_state=prev_state,
                )
                self._last_result = result
                self.history.append({"question": user_input, "result": result})

                # Render final response
                render_final_response(result)
                console.print("[dim]Use /evidence, /hypo, /state, /export to inspect details. Type follow-up question to continue.[/]\n")
            except Exception as e:
                console.print(f"[bold red]Error during investigation:[/] {e}\n")


def start_chat(repo_path: str, model: Optional[str] = None):
    """Entry point for starting a terminal chat session."""
    llm = get_llm_client(model)
    chat = TerminalChat(repo_path=repo_path, llm_client=llm)
    chat.run()
