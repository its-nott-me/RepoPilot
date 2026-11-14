"""
Unit tests for Tree-sitter AST symbol parsing.
"""
from repopilot.parsing.tree_sitter_parser import CodeParser
from repopilot.parsing.models import SymbolType


def test_python_parsing():
    parser = CodeParser()
    code = """
import os

def generate_token(user: str) -> str:
    \"\"\"Docstring for token.\"\"\"
    return hash(user)

class AuthManager:
    def verify(self, token: str) -> bool:
        return len(token) > 0

def test_auth_success():
    assert True
"""
    symbols = parser.parse_file("auth.py", code)
    sym_map = {s.name: s for s in symbols}

    assert "generate_token" in sym_map
    assert sym_map["generate_token"].symbol_type == SymbolType.FUNCTION
    assert sym_map["generate_token"].docstring == "Docstring for token."

    assert "AuthManager" in sym_map
    assert sym_map["AuthManager"].symbol_type == SymbolType.CLASS

    assert "verify" in sym_map
    assert sym_map["verify"].symbol_type == SymbolType.METHOD
    assert sym_map["verify"].parent_symbol == "AuthManager"

    assert "test_auth_success" in sym_map
    assert sym_map["test_auth_success"].symbol_type == SymbolType.TEST


def test_typescript_parsing():
    parser = CodeParser()
    code = """
import { Request, Response } from 'express';

interface TokenPayload {
    sub: string;
    exp: number;
}

export class AuthService {
    issueToken(payload: TokenPayload): string {
        return sign(payload);
    }
}
"""
    symbols = parser.parse_file("service.ts", code)
    names = [s.name for s in symbols]
    assert "TokenPayload" in names
    assert "AuthService" in names
    assert "issueToken" in names
