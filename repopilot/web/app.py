"""
FastAPI Web Dashboard for RepoPilot.
Serves the premium 3-pane developer dashboard and provides
SSE streaming endpoints for real-time agent investigation steps.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import webbrowser
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

import uuid
from repopilot.config import config
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.llm_client import get_llm_client
from repopilot.mcp_server.tools.code_tools import read_file, list_files
from repopilot.mcp_server.tools.git_tools import git_log, git_diff
from repopilot.mcp_server.tools.execution_tools import run_test


def create_app(repo_path: str, model: Optional[str] = None) -> FastAPI:
    """Create and configure the FastAPI application for a given repository."""
    repo_root = Path(repo_path).resolve()
    llm = get_llm_client(model)

    # In-memory session store: session_id -> {turns: list, last_state: dict, stop_flag: bool}
    sessions: dict[str, dict] = {}

    app = FastAPI(
        title="RepoPilot Dashboard",
        description="Agentic Codebase Investigation Platform",
        version="0.1.0",
    )

    # CORS for local dev
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Serve static files (index.html, style.css, app.js)
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # ─────────────────────────── Root ────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def root():
        index_path = static_dir / "index.html"
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    # ─────────────────────── API: Repo Info ──────────────────────
    @app.get("/api/info")
    async def api_info():
        return {
            "repo_path": str(repo_root),
            "repo_name": repo_root.name,
            "llm_provider": type(llm).__name__,
        }

    # ─────────────────────── API: File Tree ─────────────────────
    @app.get("/api/tree")
    async def api_tree(path: Optional[str] = None, depth: int = 4):
        result = list_files(repo_root, path=path, depth=depth)
        files = result.get("files", [])
        entries = []
        dir_map = {}
        for f in sorted(files):
            parts = f.replace("\\", "/").split("/")
            curr_entries = entries
            curr_path = ""
            for i, part in enumerate(parts):
                curr_path = f"{curr_path}/{part}" if curr_path else part
                is_dir = (i < len(parts) - 1)
                if is_dir:
                    if curr_path not in dir_map:
                        node = {"name": part, "path": curr_path, "is_dir": True, "children": []}
                        curr_entries.append(node)
                        dir_map[curr_path] = node["children"]
                    curr_entries = dir_map[curr_path]
                else:
                    curr_entries.append({"name": part, "path": curr_path, "is_dir": False})
        result["entries"] = entries
        return JSONResponse(content=result)

    # ─────────────────────── API: Read File ─────────────────────
    @app.get("/api/file")
    async def api_file(
        path: str = Query(..., description="Relative file path"),
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ):
        result = read_file(repo_root, path=path, start_line=start_line, end_line=end_line)
        return JSONResponse(content=result)

    # ─────────────────────── API: Git Log ───────────────────────
    @app.get("/api/git/log")
    async def api_git_log(
        path: Optional[str] = None,
        limit: int = 10,
    ):
        result = git_log(repo_root, path=path, limit=limit)
        return JSONResponse(content=result)

    # ─────────────────────── API: Git Diff ──────────────────────
    @app.get("/api/git/diff")
    async def api_git_diff(
        commit: Optional[str] = None,
        base: Optional[str] = None,
        target: Optional[str] = None,
        path: Optional[str] = None,
    ):
        result = git_diff(repo_root, commit=commit, base=base, target=target, path=path)
        return JSONResponse(content=result)

    # ─────────────────────── API: Run Test ──────────────────────
    @app.post("/api/test/run")
    async def api_test_run(request: Request):
        body = await request.json()
        test_identifier = body.get("test_identifier", "")
        if not test_identifier:
            return JSONResponse(content={"error": "test_identifier is required"}, status_code=400)
        result = run_test(repo_root, test_identifier=test_identifier)
        return JSONResponse(content=result)

    # ──────────────── API: Chat (SSE Streaming) ─────────────────
    @app.post("/api/chat")
    async def api_chat(request: Request):
        """
        Accepts a JSON body with { "question": "...", "session_id": "..." }.
        Returns Server-Sent Events (SSE) streaming agent iterations in real-time.
        Supports multi-turn investigation history.
        """
        body = await request.json()
        question = body.get("question", "").strip()
        session_id = body.get("session_id") or str(uuid.uuid4())[:8]
        if not question:
            return JSONResponse(content={"error": "Question is required"}, status_code=400)

        if session_id not in sessions:
            sessions[session_id] = {
                "turns": [],
                "last_state": None,
                "stop_flag": False,
            }

        session_data = sessions[session_id]
        session_data["stop_flag"] = False

        async def event_stream():
            steps = []

            def on_step(step_info):
                steps.append(step_info)

            loop = asyncio.get_event_loop()

            def run_worker():
                orch = InvestigationOrchestrator(
                    repo_path=str(repo_root),
                    llm_client=llm,
                    on_step_callback=on_step,
                )
                return orch.investigate(
                    question,
                    session_data["turns"],
                    session_data.get("last_state"),
                )

            future = loop.run_in_executor(None, run_worker)

            # Stream steps as they arrive
            sent_count = 0
            while not future.done():
                if session_data.get("stop_flag"):
                    yield f"event: stopped\ndata: {json.dumps({'message': 'Investigation stopped by user', 'session_id': session_id})}\n\n"
                    break
                await asyncio.sleep(0.25)
                while sent_count < len(steps):
                    step = steps[sent_count]
                    yield f"event: step\ndata: {json.dumps(step)}\n\n"
                    sent_count += 1

            # Get final result if not stopped
            if not session_data.get("stop_flag"):
                try:
                    result = future.result()
                    # Send any remaining steps
                    while sent_count < len(steps):
                        step = steps[sent_count]
                        yield f"event: step\ndata: {json.dumps(step)}\n\n"
                        sent_count += 1
                    result["session_id"] = session_id
                    session_data["turns"].append({
                        "question": question,
                        "result": result,
                        "timestamp": time.time(),
                    })
                    session_data["last_state"] = result.get("state")
                    yield f"event: result\ndata: {json.dumps(result)}\n\n"
                except Exception as e:
                    yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

            yield f"event: done\ndata: {json.dumps({'session_id': session_id})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ──────────────── API: Stop Investigation ────────────────────
    @app.post("/api/chat/stop")
    async def api_chat_stop(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        session_id = body.get("session_id")
        if session_id and session_id in sessions:
            sessions[session_id]["stop_flag"] = True
            return JSONResponse(content={"status": "stopped", "session_id": session_id})
        return JSONResponse(content={"status": "ignored", "session_id": session_id})

    # ──────────────── API: Clear Session ─────────────────────────
    @app.post("/api/session/clear")
    async def api_session_clear(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        session_id = body.get("session_id")
        if session_id and session_id in sessions:
            sessions[session_id]["turns"].clear()
            sessions[session_id]["last_state"] = None
        return JSONResponse(content={"status": "cleared", "session_id": session_id})

    # ──────────────── API: Session History ───────────────────────
    @app.get("/api/session/history")
    async def api_session_history(session_id: Optional[str] = None):
        if session_id and session_id in sessions:
            return JSONResponse(content={
                "session_id": session_id,
                "turns": sessions[session_id]["turns"],
                "last_state": sessions[session_id]["last_state"],
            })
        return JSONResponse(content={"session_id": session_id, "turns": [], "last_state": None})

    # ──────────────── API: Export Report ─────────────────────────
    @app.get("/api/session/export")
    async def api_session_export(session_id: Optional[str] = None):
        session_data = sessions.get(session_id, {"turns": [], "last_state": None}) if session_id else {"turns": [], "last_state": None}
        lines = [
            "# RepoPilot Investigation Report",
            f"- **Repository**: `{repo_root.name}` (`{repo_root}`)",
            f"- **Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Session ID**: `{session_id or 'default'}`",
            f"- **LLM Provider**: `{type(llm).__name__}`",
            "",
            "## Investigation Summary",
            "",
        ]
        for idx, turn in enumerate(session_data.get("turns", []), 1):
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

        state = session_data.get("last_state") or {}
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

        content = "\n".join(lines)
        return JSONResponse(content={
            "session_id": session_id,
            "markdown": content,
            "filename": f"repopilot_investigation_{session_id or 'session'}.md",
        })

    return app


def launch_web(repo_path: str, port: int = 8000, model: Optional[str] = None):
    """Launch the RepoPilot web dashboard and open in browser."""
    app = create_app(repo_path, model=model)
    url = f"http://localhost:{port}"
    print(f"\n  [*] RepoPilot Dashboard starting at {url}")
    print(f"  [>] Repository: {Path(repo_path).resolve()}\n")

    # Open browser after short delay
    import threading
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
