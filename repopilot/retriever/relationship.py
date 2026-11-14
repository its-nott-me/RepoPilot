"""
Relationship graph expansion for code symbols (callers, callees, imports, tests).
"""
from __future__ import annotations

from typing import List, Dict, Any
from repopilot.parsing.models import CodeSymbol
from repopilot.storage.base import BaseCodeStore


class RelationshipExpander:
    def __init__(self, store: BaseCodeStore):
        self.store = store

    def expand(self, symbol_name: str) -> Dict[str, List[CodeSymbol]]:
        """
        Given a symbol name, retrieves:
        - callers: functions/methods calling this symbol
        - callees: symbols called by this symbol
        - related tests: test methods referencing this symbol
        """
        callers = self.store.get_callers(symbol_name)
        tests = self.store.get_related_tests(symbol_name)
        
        # Get target symbol to find its callees
        target_syms = self.store.get_symbol_by_name(symbol_name)
        callee_syms: List[CodeSymbol] = []
        if target_syms:
            for callee_name in target_syms[0].callees:
                callee_defs = self.store.get_symbol_by_name(callee_name)
                callee_syms.extend(callee_defs)

        return {
            "symbol": target_syms,
            "callers": callers,
            "callees": callee_syms,
            "tests": tests,
        }
