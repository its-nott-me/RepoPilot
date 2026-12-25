"""
Integration tests for RepoPilot Web Dashboard and chat streaming API.
"""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from demo_repo.setup_demo_repo import create_demo_repository
from repopilot.indexer.index_manager import IndexManager
from repopilot.web.app import create_app


@pytest.fixture(scope="module")
def web_client(tmp_path_factory):
    repo_dir = create_demo_repository(str(tmp_path_factory.mktemp("git") / "test_web_chat_repo"))
    IndexManager(str(repo_dir)).index_repository(force=True)
    app = create_app(str(repo_dir), model="mock")
    return TestClient(app)


def test_api_info_endpoint(web_client):
    resp = web_client.get("/api/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "repo_name" in data
    assert "llm_provider" in data


def test_api_tree_and_file_endpoints(web_client):
    tree_resp = web_client.get("/api/tree")
    assert tree_resp.status_code == 200
    tree_data = tree_resp.json()
    assert "entries" in tree_data

    file_resp = web_client.get("/api/file?path=auth/token.py")
    assert file_resp.status_code == 200
    file_data = file_resp.json()
    assert "content" in file_data
    assert "def generate_jwt_token" in file_data["content"]


def test_api_git_endpoints(web_client):
    log_resp = web_client.get("/api/git/log?limit=5")
    assert log_resp.status_code == 200
    log_data = log_resp.json()
    assert "commits" in log_data
    assert len(log_data["commits"]) >= 1

    diff_resp = web_client.get("/api/git/diff")
    assert diff_resp.status_code == 200
    assert "diff" in diff_resp.json()


def test_api_chat_stream_and_session(web_client):
    session_id = "test_sess_001"
    # Send investigation question
    resp = web_client.post(
        "/api/chat",
        json={"question": "Trace a request from /login to JWT generation.", "session_id": session_id},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    text = resp.text
    assert "event: step" in text
    assert "event: result" in text
    assert "event: done" in text

    # Verify session history endpoint
    hist_resp = web_client.get(f"/api/session/history?session_id={session_id}")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["session_id"] == session_id
    assert len(hist_data["turns"]) == 1
    assert hist_data["turns"][0]["question"] == "Trace a request from /login to JWT generation."

    # Verify session export endpoint
    export_resp = web_client.get(f"/api/session/export?session_id={session_id}")
    assert export_resp.status_code == 200
    export_data = export_resp.json()
    assert "markdown" in export_data
    assert "RepoPilot Investigation Report" in export_data["markdown"]
    assert "Trace a request from /login" in export_data["markdown"]

    # Verify clear session
    clear_resp = web_client.post("/api/session/clear", json={"session_id": session_id})
    assert clear_resp.status_code == 200
    assert clear_resp.json()["status"] == "cleared"

    # Confirm history is now empty
    hist_resp2 = web_client.get(f"/api/session/history?session_id={session_id}")
    assert len(hist_resp2.json()["turns"]) == 0
