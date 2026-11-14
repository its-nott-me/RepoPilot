"""
Tree-sitter based code symbol extractor supporting Python, TypeScript, JavaScript, Java, and C++.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple
import tree_sitter_language_pack as tslp
from tree_sitter import Node

from repopilot.parsing.models import CodeSymbol, SymbolType


LANGUAGE_MAP = {
    ".py": "python",
    ".pyw": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
}


class CodeParser:
    def __init__(self):
        self._parsers = {}

    def get_parser(self, lang_name: str):
        if lang_name not in self._parsers:
            self._parsers[lang_name] = tslp.get_parser(lang_name)
        return self._parsers[lang_name]

    def parse_file(self, file_path: str, source_code: str) -> List[CodeSymbol]:
        ext = Path(file_path).suffix.lower()
        lang_name = LANGUAGE_MAP.get(ext)
        if not lang_name:
            # Fallback line-based symbol for unsupported files
            return self._fallback_parse(file_path, source_code)

        try:
            parser = self.get_parser(lang_name)
            tree = parser.parse(source_code.encode("utf-8"))
            symbols: List[CodeSymbol] = []

            # Extract module level imports and docstrings
            file_imports = self._extract_imports(tree.root_node, lang_name, source_code)
            
            # Module symbol
            first_comment = self._extract_module_doc(tree.root_node, lang_name, source_code)
            symbols.append(CodeSymbol(
                id=f"{file_path}::module",
                file_path=file_path,
                language=lang_name,
                name=Path(file_path).name,
                symbol_type=SymbolType.MODULE,
                start_line=1,
                end_line=len(source_code.splitlines()) or 1,
                code_content=source_code[:1000],  # preview
                docstring=first_comment,
                imports=file_imports,
            ))

            # Traverse AST recursively
            self._walk_node(tree.root_node, file_path, lang_name, source_code, symbols, parent_name=None)
            return symbols
        except Exception as e:
            # Fallback gracefully if tree-sitter parse fails
            return self._fallback_parse(file_path, source_code)

    def _walk_node(
        self,
        node: Node,
        file_path: str,
        lang_name: str,
        source_code: str,
        symbols: List[CodeSymbol],
        parent_name: Optional[str] = None,
    ):
        symbol = self._extract_symbol_from_node(node, file_path, lang_name, source_code, parent_name)
        current_parent = parent_name
        if symbol:
            symbols.append(symbol)
            current_parent = symbol.name

        for child in node.children:
            self._walk_node(child, file_path, lang_name, source_code, symbols, current_parent)

    def _extract_symbol_from_node(
        self,
        node: Node,
        file_path: str,
        lang_name: str,
        source_code: str,
        parent_name: Optional[str],
    ) -> Optional[CodeSymbol]:
        node_type = node.type
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        node_text = source_code.encode("utf-8")[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

        # Python
        if lang_name == "python":
            if node_type == "function_definition":
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                
                # Check if it's a test or route
                is_test = name.startswith("test_") or name.startswith("test")
                is_route = False
                # Check decorators
                parent = node.parent
                decorators = []
                if parent and parent.type == "decorated_definition":
                    for child in parent.children:
                        if child.type == "decorator":
                            dec_text = child.text.decode("utf-8")
                            decorators.append(dec_text)
                            if any(route_token in dec_text.lower() for route_token in ["route", "get", "post", "put", "delete", "patch"]):
                                is_route = True

                sym_type = SymbolType.TEST if is_test else (SymbolType.ROUTE if is_route else (SymbolType.METHOD if parent_name else SymbolType.FUNCTION))
                
                docstring = self._extract_python_docstring(node)
                callees = self._extract_callees(node)

                return CodeSymbol(
                    id=f"{file_path}::{parent_name or ''}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                    docstring=docstring,
                    callees=callees,
                    metadata={"decorators": decorators} if decorators else {},
                )

            elif node_type == "class_definition":
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                docstring = self._extract_python_docstring(node)
                return CodeSymbol(
                    id=f"{file_path}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=SymbolType.CLASS,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                    docstring=docstring,
                )

        # TypeScript / JavaScript
        elif lang_name in ["typescript", "javascript"]:
            if node_type in ["function_declaration", "method_definition"]:
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                is_test = name.startswith("test") or "test" in name.lower() or "spec" in file_path.lower()
                sym_type = SymbolType.TEST if is_test else (SymbolType.METHOD if parent_name else SymbolType.FUNCTION)
                callees = self._extract_callees(node)
                return CodeSymbol(
                    id=f"{file_path}::{parent_name or ''}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                    callees=callees,
                )
            elif node_type in ["class_declaration", "interface_declaration"]:
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                sym_type = SymbolType.INTERFACE if node_type == "interface_declaration" else SymbolType.CLASS
                return CodeSymbol(
                    id=f"{file_path}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                )

        # Java
        elif lang_name == "java":
            if node_type == "method_declaration":
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                is_test = name.startswith("test") or "@Test" in node_text
                sym_type = SymbolType.TEST if is_test else SymbolType.METHOD
                callees = self._extract_callees(node)
                return CodeSymbol(
                    id=f"{file_path}::{parent_name or ''}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                    callees=callees,
                )
            elif node_type in ["class_declaration", "interface_declaration", "enum_declaration"]:
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                sym_type = SymbolType.ENUM if node_type == "enum_declaration" else (SymbolType.INTERFACE if node_type == "interface_declaration" else SymbolType.CLASS)
                return CodeSymbol(
                    id=f"{file_path}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                )

        # C++
        elif lang_name == "cpp":
            if node_type == "function_definition":
                declarator = node.child_by_field_name("declarator")
                name = "anonymous"
                if declarator:
                    name = declarator.text.decode("utf-8", errors="replace").split("(")[0].strip()
                callees = self._extract_callees(node)
                return CodeSymbol(
                    id=f"{file_path}::{parent_name or ''}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=SymbolType.METHOD if parent_name else SymbolType.FUNCTION,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                    callees=callees,
                )
            elif node_type in ["class_specifier", "struct_specifier"]:
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node else "anonymous"
                sym_type = SymbolType.STRUCT if node_type == "struct_specifier" else SymbolType.CLASS
                return CodeSymbol(
                    id=f"{file_path}::{name}",
                    file_path=file_path,
                    language=lang_name,
                    name=name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_name,
                    code_content=node_text,
                )

        return None

    def _extract_python_docstring(self, node: Node) -> Optional[str]:
        body = node.child_by_field_name("body")
        if body and len(body.children) > 0:
            first = body.children[0]
            if first.type == "string":
                raw = first.text.decode("utf-8", errors="replace")
                return raw.strip('"""').strip("'''").strip()
            elif first.type == "expression_statement":
                for child in first.children:
                    if child.type == "string":
                        raw = child.text.decode("utf-8", errors="replace")
                        return raw.strip('"""').strip("'''").strip()
        return None

    def _extract_module_doc(self, root: Node, lang_name: str, source_code: str) -> Optional[str]:
        if lang_name == "python" and len(root.children) > 0:
            first = root.children[0]
            if first.type == "string":
                return first.text.decode("utf-8", errors="replace").strip('"""').strip("'''").strip()
            elif first.type == "expression_statement":
                for child in first.children:
                    if child.type == "string":
                        return child.text.decode("utf-8", errors="replace").strip('"""').strip("'''").strip()
        return None

    def _extract_imports(self, root: Node, lang_name: str, source_code: str) -> List[str]:
        imports = []
        for child in root.children:
            if lang_name == "python":
                if child.type in ["import_statement", "import_from_statement"]:
                    imports.append(child.text.decode("utf-8", errors="replace").strip())
            elif lang_name in ["typescript", "javascript"]:
                if child.type == "import_statement":
                    imports.append(child.text.decode("utf-8", errors="replace").strip())
            elif lang_name == "java":
                if child.type == "import_declaration":
                    imports.append(child.text.decode("utf-8", errors="replace").strip())
            elif lang_name == "cpp":
                if child.type == "preproc_include":
                    imports.append(child.text.decode("utf-8", errors="replace").strip())
        return imports

    def _extract_callees(self, node: Node) -> List[str]:
        callees = []
        def walk(n: Node):
            if n.type in ["call", "call_expression"]:
                func_node = n.child_by_field_name("function")
                if func_node:
                    name = func_node.text.decode("utf-8", errors="replace").strip()
                    if name and name not in callees:
                        callees.append(name)
            for c in n.children:
                walk(c)
        walk(node)
        return callees[:20]

    def _fallback_parse(self, file_path: str, source_code: str) -> List[CodeSymbol]:
        lines = source_code.splitlines()
        return [
            CodeSymbol(
                id=f"{file_path}::file",
                file_path=file_path,
                language="text",
                name=Path(file_path).name,
                symbol_type=SymbolType.MODULE,
                start_line=1,
                end_line=len(lines) or 1,
                code_content=source_code[:1000],
            )
        ]
