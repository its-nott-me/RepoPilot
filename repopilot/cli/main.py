"""
RepoPilot Command Line Interface.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console

from repopilot.config import config
from repopilot.indexer.index_manager import IndexManager
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.llm_client import get_llm_client
from repopilot.mcp_server.server import create_mcp_server
from repopilot.cli.formatters import print_banner, render_step_card, render_evidence_table, render_final_response

app = typer.Typer(help="RepoPilot — Agentic Codebase Investigation Platform", pretty_exceptions_enable=False)
demo_app = typer.Typer(help="Benchmark demonstration commands", pretty_exceptions_enable=False)
app.add_typer(demo_app, name="demo")
console = Console()


def _try_import_demo():
    """Import demo setup, handling missing fixture gracefully."""
    try:
        from demo_repo.setup_demo_repo import create_demo_repository
        return create_demo_repository
    except ImportError:
        return None


@app.command("index")
def index_cmd(
    repo_path: str = typer.Argument(..., help="Path to local Git repository to index"),
    force: bool = typer.Option(False, "--force", "-f", help="Reindex all files from scratch"),
):
    """Index a Git repository into the code-aware hybrid RAG store."""
    print_banner()
    repo_p = Path(repo_path).resolve()
    if not repo_p.exists():
        console.print(f"[bold red]Error:[/] Repository path '{repo_path}' does not exist.")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Indexing repository:[/] [bold]{repo_p}[/]")
    manager = IndexManager(str(repo_p))
    stats = manager.index_repository(force=force)

    console.print("[bold green]Indexing completed successfully![/]")
    console.print(f"Files scanned: {stats['files_scanned']}")
    console.print(f"Files indexed: {stats['files_indexed']}")
    console.print(f"Symbols extracted: {stats['symbols_indexed']}")
    console.print(f"Semantic chunks indexed: {stats['chunks_indexed']}")


@app.command("investigate")
def investigate_cmd(
    repo_path: str = typer.Argument(..., help="Path to local Git repository"),
    question: str = typer.Argument(..., help="Engineering question to investigate"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model (e.g. groq:openai/gpt-oss-120b, gemini:gemini-3.1-flash-lite, mock)"),
):
    """Investigate a question about a Git repository using code-aware RAG and MCP tools."""
    print_banner()
    repo_p = Path(repo_path).resolve()
    if not repo_p.exists():
        console.print(f"[bold red]Error:[/] Repository path '{repo_path}' does not exist.")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Repository:[/] [bold]{repo_p}[/]")
    console.print(f"[cyan]Question:[/] [bold yellow]{question}[/]\n")

    # Refresh changed files before retrieval. This also migrates old indexes by
    # replacing obsolete chunks whose IDs moved after a source edit.
    IndexManager(str(repo_p)).index_repository()

    llm = get_llm_client(model)
    console.print(f"[dim]Using LLM provider: {type(llm).__name__}[/]\n")

    orchestrator = InvestigationOrchestrator(
        repo_path=str(repo_p),
        llm_client=llm,
        on_step_callback=render_step_card,
    )

    console.print("[bold green]RepoPilot agent investigating...[/] (step cards will stream below)\n")
    result = orchestrator.investigate(question)

    render_final_response(result)
    render_evidence_table(result["state"]["evidence"])



@app.command("chat")
def chat_cmd(
    repo_path: str = typer.Argument(..., help="Path to local Git repository"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model (e.g. groq:openai/gpt-oss-120b, gemini:gemini-3.1-flash-lite, mock)"),
):
    """Start an interactive terminal chat session for multi-turn codebase investigation."""
    from repopilot.cli.chat import start_chat
    repo_p = Path(repo_path).resolve()
    if not repo_p.exists():
        console.print(f"[bold red]Error:[/] Repository path '{repo_path}' does not exist.")
        raise typer.Exit(code=1)
    start_chat(str(repo_p), model=model)


@app.command("web")
def web_cmd(
    repo_path: str = typer.Argument(..., help="Path to local Git repository"),
    port: int = typer.Option(8000, "--port", "-p", help="Port for the web dashboard"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model"),
):
    """Launch the RepoPilot web investigation dashboard in your browser."""
    from repopilot.web.app import launch_web
    repo_p = Path(repo_path).resolve()
    if not repo_p.exists():
        console.print(f"[bold red]Error:[/] Repository path '{repo_path}' does not exist.")
        raise typer.Exit(code=1)
    print_banner()
    launch_web(str(repo_p), port=port, model=model)


@app.command("mcp-serve")
def mcp_serve_cmd(
    repo_path: str = typer.Argument(".", help="Path to repository to serve MCP tools for"),
):
    """Launch official RepoPilot Model Context Protocol (MCP) server over stdio."""
    repo_p = Path(repo_path).resolve()
    server = create_mcp_server(str(repo_p))
    console.print(f"[cyan]Starting RepoPilot MCP Server for {repo_p}...[/]")
    server.run(transport="stdio")


@demo_app.command("setup")
def demo_setup_cmd(
    target_dir: str = typer.Option("fixtures/demo_repo", "--dir", "-d", help="Target demo repository path"),
):
    """Initialize benchmark demo repository with commits, tags, and realistic code."""
    print_banner()
    create_demo_repository = _try_import_demo()
    if not create_demo_repository:
        console.print("[bold red]Error:[/] Demo repository setup module not found.")
        raise typer.Exit(code=1)
    p = create_demo_repository(target_dir)
    console.print(f"[bold green]Demo repository successfully initialized at:[/] {p}")
    # Also index it
    manager = IndexManager(str(p))
    manager.index_repository(force=True)
    console.print("[bold green]Demo repository indexed and ready for investigation![/]")


@demo_app.command("run")
def demo_run_cmd(
    scenario: int = typer.Argument(1, help="Scenario number to run (1: Code Tracing, 2: Debugging Test, 3: Change Analysis)"),
    model: str = typer.Option("mock", "--model", "-m", help="LLM model (defaults to deterministic 'mock')"),
):
    """Run one of the 3 PRD demonstration scenarios."""
    print_banner()
    create_demo_repository = _try_import_demo()
    demo_dir = Path("fixtures/demo_repo").resolve()
    if not demo_dir.exists():
        if not create_demo_repository:
            console.print("[bold red]Error:[/] Demo repository not found and setup module unavailable.")
            raise typer.Exit(code=1)
        console.print("[yellow]Demo repository not found. Initializing...[/]")
        create_demo_repository(str(demo_dir))

    # A generated repository can outlive its local SQLite index.
    IndexManager(str(demo_dir)).index_repository()

    scenarios = {
        1: "Trace a request from /login to JWT generation.",
        2: "Why is testLoginWithExpiredToken failing?",
        3: "What changed in authentication between v1.0.0 and v1.1.0?",
    }

    if scenario not in scenarios:
        console.print(f"[bold red]Invalid scenario {scenario}. Must be 1, 2, or 3.[/]")
        raise typer.Exit(code=1)

    question = scenarios[scenario]
    console.print(f"[bold cyan]Running PRD Demonstration Scenario {scenario}:[/] [bold yellow]{question}[/]\n")

    llm = get_llm_client(model)
    orchestrator = InvestigationOrchestrator(
        repo_path=str(demo_dir),
        llm_client=llm,
        on_step_callback=render_step_card,
    )

    result = orchestrator.investigate(question)
    render_final_response(result)
    render_evidence_table(result["state"]["evidence"])


if __name__ == "__main__":
    app()
