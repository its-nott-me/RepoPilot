"""
Unit tests for storage and indexing operations.
"""
import tempfile
from pathlib import Path
from repopilot.storage.sqlite_store import SQLiteCodeStore
from repopilot.parsing.models import CodeSymbol, CodeChunk, SymbolType


def test_sqlite_store_roundtrip():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test.db"
        store = SQLiteCodeStore(str(db_path))

        sym = CodeSymbol(
            id="auth.py::login",
            file_path="auth.py",
            language="python",
            name="login",
            symbol_type=SymbolType.FUNCTION,
            start_line=1,
            end_line=10,
            code_content="def login(): pass",
            callees=["verify_user"],
        )
        store.save_symbols([sym], "hash123")
        assert store.get_file_hash("auth.py") == "hash123"

        retrieved = store.get_symbol_by_name("login")
        assert len(retrieved) == 1
        assert retrieved[0].name == "login"

        chunk = CodeChunk(
            chunk_id="c1",
            file_path="auth.py",
            language="python",
            symbol_name="login",
            symbol_type=SymbolType.FUNCTION,
            start_line=1,
            end_line=10,
            content="def login():\n    return generate_jwt()",
            embedding=[0.1] * 384,
        )
        store.save_chunks([chunk])

        lex = store.search_lexical("login")
        assert len(lex) >= 1
        assert lex[0].chunk_id == "c1"

        vec = store.search_vector([0.1] * 384)
        assert len(vec) >= 1
        assert vec[0].chunk_id == "c1"

        store.close()


def test_save_chunks_replaces_stale_rows_for_a_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = SQLiteCodeStore(str(Path(tmp_dir) / "test.db"))
        old = CodeChunk(chunk_id="module.py::old", file_path="module.py", language="python", start_line=1, end_line=1, content="def old_name(): pass")
        new = CodeChunk(chunk_id="module.py::new", file_path="module.py", language="python", start_line=1, end_line=1, content="def new_name(): pass")
        store.save_chunks([old])
        store.save_chunks([new])
        assert all(chunk.chunk_id != "module.py::old" for chunk in store.search_lexical("old_name"))
        assert [chunk.chunk_id for chunk in store.search_lexical("new_name")] == ["module.py::new"]
        store.close()
