"""
Automated benchmark repository generator for RepoPilot demonstration scenarios (PRD Section 19).
Initializes a Git repository with actual commits, tags (v1.0.0, v1.1.0), and realistic code.
"""
from __future__ import annotations

import os
import stat
import shutil
import subprocess
from pathlib import Path


def _remove_readonly(func, path, excinfo):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def create_demo_repository(target_dir: str = "fixtures/demo_repo") -> Path:
    repo_path = Path(target_dir).resolve()
    if repo_path.exists():
        shutil.rmtree(repo_path, onerror=_remove_readonly)
    repo_path.mkdir(parents=True, exist_ok=True)

    def run_git(args: list[str]):
        subprocess.run(
            ["git"] + args,
            cwd=str(repo_path),
            check=True,
            capture_output=True,
            text=True,
        )

    # 1. Initialize git
    run_git(["init"])
    run_git(["config", "user.name", "RepoPilot Author"])
    run_git(["config", "user.email", "author@repopilot.local"])

    # Generated repositories have their own Git boundary and ignore rules.
    (repo_path / ".gitignore").write_text(
        ".repopilot_index.db\n.repopilot_index.db-*\n__pycache__/\n*.py[cod]\n.pytest_cache/\n",
        encoding="utf-8",
    )

    # 2. Commit 1: Initial v1.0.0 release
    auth_dir = repo_path / "auth"
    tests_dir = repo_path / "tests"
    auth_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    # v1.0.0 auth/token.py
    with open(auth_dir / "token.py", "w", encoding="utf-8") as f:
        f.write('''"""
Authentication Token Service (v1.0.0).
Provides JWT generation and expiry validation.
"""
import time

DEFAULT_TOKEN_EXPIRY = 86400  # 24 hours in seconds
ALGORITHM = "HS256"


def generate_jwt_token(username: str, expiry_seconds: int = DEFAULT_TOKEN_EXPIRY) -> dict:
    """Generate signed JWT token dictionary."""
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + expiry_seconds,
        "alg": ALGORITHM,
    }
    return {
        "access_token": f"jwt.{username}.{payload['exp']}",
        "token_type": "bearer",
        "expires_in": expiry_seconds,
    }


def verify_token_expiry(token_payload: dict) -> bool:
    """Returns True if token is not expired."""
    return token_payload.get("exp", 0) > int(time.time())
''')

    # v1.0.0 auth/handler.py
    with open(auth_dir / "handler.py", "w", encoding="utf-8") as f:
        f.write('''"""
HTTP Authentication Request Handler.
Routes /login and /refresh endpoints.
"""
from auth.token import generate_jwt_token


def authenticate_user(username: str, password_hash: str) -> bool:
    """Mock database check for user credentials."""
    return username == "test_user" and len(password_hash) > 0


def login_handler(request: dict) -> dict:
    """
    Handles POST /login requests.
    Validates user credentials and delegates to generate_jwt_token.
    """
    username = request.get("username")
    password = request.get("password")

    if not authenticate_user(username, password or ""):
        return {"status": 401, "error": "Invalid credentials"}

    token = generate_jwt_token(username=username)
    return {
        "status": 200,
        "token": token,
    }
''')

    # Initial test
    with open(tests_dir / "test_auth.py", "w", encoding="utf-8") as f:
        f.write('''"""
Authentication Test Suite.
"""
import time
from auth.handler import login_handler
from auth.token import generate_jwt_token, verify_token_expiry


def test_login_flow():
    req = {"username": "test_user", "password": "secure_password"}
    res = login_handler(req)
    assert res["status"] == 200
    assert "access_token" in res["token"]
''')

    run_git(["add", "."])
    run_git(["commit", "-m", "Initial release: authentication service with HS256 (v1.0.0)"])
    run_git(["tag", "v1.0.0"])

    # 3. Commit 2: Release v1.1.0 (Scenario 3 change)
    with open(auth_dir / "token.py", "w", encoding="utf-8") as f:
        f.write('''"""
Authentication Token Service (v1.1.0).
Upgraded to RS256 asymmetric signing and 15-minute token expiry for security compliance.
"""
import time

# Security audit: reduced from 86400 (24h) to 900 (15m)
DEFAULT_TOKEN_EXPIRY = 900
ALGORITHM = "RS256"


def generate_jwt_token(username: str, expiry_seconds: int = DEFAULT_TOKEN_EXPIRY) -> dict:
    """Generate signed JWT token dictionary using RS256."""
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + expiry_seconds,
        "alg": ALGORITHM,
    }
    return {
        "access_token": f"rs256.{username}.{payload['exp']}",
        "token_type": "bearer",
        "expires_in": expiry_seconds,
    }


def verify_token_expiry(token_payload: dict) -> bool:
    """Returns True if token is not expired."""
    return token_payload.get("exp", 0) > int(time.time())


def generate_refresh_token(username: str) -> dict:
    """Issue 7-day refresh token."""
    return {"refresh_token": f"refresh.{username}", "expires_in": 7 * 86400}
''')

    with open(auth_dir / "handler.py", "w", encoding="utf-8") as f:
        f.write('''"""
HTTP Authentication Request Handler (v1.1.0).
Added refresh token support.
"""
from auth.token import generate_jwt_token, generate_refresh_token


def authenticate_user(username: str, password_hash: str) -> bool:
    return username == "test_user" and len(password_hash) > 0


def login_handler(request: dict) -> dict:
    """
    Handles POST /login requests.
    Validates user credentials and returns access token + refresh token.
    """
    username = request.get("username")
    password = request.get("password")

    if not authenticate_user(username, password or ""):
        return {"status": 401, "error": "Invalid credentials"}

    access_token = generate_jwt_token(username=username)
    refresh_token = generate_refresh_token(username=username)
    return {
        "status": 200,
        "token": access_token,
        "refresh": refresh_token,
    }
''')

    run_git(["add", "."])
    run_git(["commit", "-m", "Security hardening: upgrade to RS256, reduce expiry to 15m, add refresh tokens (v1.1.0)"])
    run_git(["tag", "v1.1.0"])

    # 4. Commit 3: Introduce failing test (Scenario 2 failure)
    with open(tests_dir / "test_auth.py", "w", encoding="utf-8") as f:
        f.write('''"""
Authentication Test Suite with failing expiration test.
"""
import time
from auth.handler import login_handler
from auth.token import generate_jwt_token, verify_token_expiry


def test_login_flow():
    req = {"username": "test_user", "password": "secure_password"}
    res = login_handler(req)
    assert res["status"] == 200
    assert "access_token" in res["token"]


def testLoginWithExpiredToken():
    """
    Tests token expiry window.
    Expects token issued with default expiry to remain valid for at least 30 minutes (1800s).
    FAILS because DEFAULT_TOKEN_EXPIRY was reduced to 900s (15 minutes).
    """
    token = generate_jwt_token("test_user")
    # Assert token provides at least 30 minutes of validity
    assert token["expires_in"] >= 1800, (
        f"Token expiry {token['expires_in']}s is less than required 1800s"
    )
''')

    run_git(["add", "."])
    run_git(["commit", "-m", "Add testLoginWithExpiredToken test coverage for token expiry"])

    return repo_path


if __name__ == "__main__":
    p = create_demo_repository()
    print(f"Created demo repository at: {p}")
