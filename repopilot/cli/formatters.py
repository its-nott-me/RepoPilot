"""
Rich terminal UI formatters for RepoPilot CLI.
"""
from __future__ import annotations

from typing import Dict, Any, List
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown

console = Console()


def print_banner():
    banner = Text("RepoPilot", style="bold cyan")
    sub = Text(" — Agentic Codebase Investigation Platform (Code-Aware RAG + MCP)", style="dim white")
    console.print(Panel(banner + sub, border_style="cyan", padding=(0, 1)))


def render_step_card(step_info: Dict[str, Any]):
    iteration = step_info.get("iteration", 0)
    action = step_info.get("action", "")
    tool = step_info.get("tool") or "Internal Reasoning"
    thought = step_info.get("thought", "")

    content = f"[bold green]Action:[/] {action} | [bold yellow]Tool:[/] {tool}\n[dim]{thought}[/]"
    console.print(Panel(content, title=f"Iteration {iteration}", border_style="blue"))


def render_evidence_table(evidence_list: List[Dict[str, Any]]):
    table = Table(title="RepoPilot Evidence Ledger", border_style="magenta")
    table.add_column("ID", style="bold cyan", width=6)
    table.add_column("Type", style="yellow", width=10)
    table.add_column("Location / Identifier", style="white")
    table.add_column("Verified", style="bold green", width=10)

    for ev in evidence_list:
        loc = ev.get("path") or ev.get("commit") or ev.get("test_identifier") or "-"
        if ev.get("start_line"):
            loc = f"{loc}:{ev.get('start_line')}-{ev.get('end_line') or ''}"
        ver = "[green]YES[/]" if ev.get("verified") else "[dim]CANDIDATE[/]"
        table.add_row(ev.get("id", ""), ev.get("type", ""), str(loc), ver)

    console.print(table)


def render_final_response(result: Dict[str, Any]):
    ans = result.get("final_answer", {})
    conclusion = ans.get("conclusion", "No conclusion provided.")
    investigation = ans.get("investigation", "")
    evidence = ans.get("evidence", "")
    uncertainty = ans.get("uncertainty", "None.")

    console.print("\n" + "=" * 80, style="cyan")
    console.print(Panel(f"[bold white]{conclusion}[/]", title="Final Conclusion", border_style="green", padding=(1, 2)))
    
    if investigation:
        console.print(Panel(investigation, title="Investigation Summary", border_style="blue"))

    if evidence:
        console.print(Panel(Markdown(evidence), title="Verified Evidence Citations", border_style="magenta"))

    if uncertainty:
        console.print(Panel(f"[dim]{uncertainty}[/]", title="Uncertainty and Limitations", border_style="yellow"))
    console.print("=" * 80 + "\n", style="cyan")
