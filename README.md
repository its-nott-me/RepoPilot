# RepoPilot — Agentic Codebase Investigation Platform

> **An autonomous, MCP-enabled software-engineering agent that investigates local Git repositories using code-aware RAG, structured tool use, and evidence verification.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-enabled-purple.svg)](https://modelcontextprotocol.io/)
[![Tree-sitter](https://img.shields.io/badge/AST-Tree--sitter-green.svg)](https://tree-sitter.github.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

RepoPilot is a local-repository investigation agent designed for questions that normally require manually browsing an unfamiliar codebase.

Instead of returning the first relevant chunk, RepoPilot iteratively:

1. retrieves relevant code,
2. chooses and executes investigation tools,
3. verifies source files before treating them as factual evidence,
4. tracks hypotheses and findings in structured state,
5. prevents repetitive or invalid tool calls, and
6. stops only when the evidence is sufficient for the question.

---

## Why RepoPilot?

Traditional RAG is good at finding relevant text, but code investigation requires more than retrieval. A useful answer often requires following a chain such as:

```text
CLI → orchestrator → MCP tool → retriever → storage
```

or combining source code, tests, and Git history to explain why something changed.

RepoPilot treats investigation as a bounded agentic process rather than a single retrieval step.

## Core Capabilities

- **Code-aware indexing** with Tree-sitter symbol extraction.
- **Hybrid retrieval** combining lexical and vector search.
- **MCP tool use** for source inspection, repository browsing, Git history, tests, commands, and exhaustive text search.
- **Stateful investigation** with findings, hypotheses, tool history, and an evidence ledger.
- **Evidence verification** separating RAG candidates from inspected source evidence.
- **Question-aware stopping rules** for call traces and existence/absence questions.
- **Loop prevention and budgets** to bound autonomous investigations.
- **Path and command safety** around repository access and executable commands.
- **SQLite-first local deployment**, with PostgreSQL/pgvector support.

---

## Architecture

### High-level system

```mermaid
flowchart TD
    U[User / CLI] --> O[Investigation Orchestrator]

    O --> S[Investigation State]
    O --> P[Decision Policy]
    O --> L[LLM Client]
    O --> T[Tool Executor / MCP Tools]

    T --> R[Hybrid Retriever]
    R --> ST[Storage Backend]

    ST --> SQ[SQLite]
    ST --> PG[PostgreSQL + pgvector]

    O --> E[Evidence Ledger]
    E --> O

    T --> F[Repository Files]
    T --> G[Git History]
    T --> X[Tests / Allowlisted Commands]

    style O stroke-width:3px
    style E stroke-width:3px
```

### Typical code-trace path

For a question such as **“Trace how `search_code` works from the CLI to the storage layer”**, the intended investigation path is:

```mermaid
flowchart LR
    CLI[repopilot/cli/main.py] --> ORCH[InvestigationOrchestrator]
    ORCH --> EXEC[ToolExecutor]
    EXEC --> MCP[search_code / MCP tool]
    MCP --> RET[HybridRetriever]
    RET --> STORE[BaseCodeStore]
    STORE --> SQLITE[SQLiteCodeStore]
    STORE --> POSTGRES[PostgresCodeStore]
```

The agent does not have to blindly follow this diagram. It discovers the concrete path by retrieving and inspecting the repository sources.

### Investigation lifecycle

```mermaid
flowchart TD
    Q[User question] --> RAG[RAG candidate retrieval]
    RAG --> PLAN[LLM selects next action]
    PLAN --> VALIDATE[Decision policy validates action]
    VALIDATE --> TOOL[Execute MCP / local tool]
    TOOL --> VERIFY[Verify tool result]
    VERIFY --> EVIDENCE[Record verified evidence]
    EVIDENCE --> STATE[Update state / hypotheses / findings]
    STATE --> STOP{Enough evidence?}
    STOP -- No --> PLAN
    STOP -- Yes --> ANSWER[Synthesize evidence-backed answer]
```

---

## Evidence Model

A central design goal is preventing a retrieved chunk from automatically becoming a fact.

```mermaid
flowchart LR
    SEARCH[search_code] --> RAG[RAG candidate]
    RAG --> READ[read_file]
    READ --> SOURCE[Verified source evidence]

    EXACT[search_text] --> SEARCH_E[Verified search evidence]

    SOURCE --> CLAIM[Evidence-backed claim]
    SEARCH_E --> CLAIM

    CLAIM --> FINAL[Final answer]
```

### Evidence levels

| Evidence | Meaning |
|---|---|
| `RAG` | Candidate retrieved by search; not yet verified as source truth |
| `SEARCH` | A search operation was actually executed and recorded |
| `SOURCE` | Exact repository source was successfully inspected |
| `TEST` | A targeted test was executed |
| `GIT` | Git history or a diff was inspected |
| `COMMAND` | An allowlisted command was executed |

This distinction is especially important for negative questions such as **“Does the code include JWT authentication?”**. A top-k search result cannot, by itself, prove that a feature is absent from the production source tree.

---

## Retrieval & Indexing

RepoPilot uses code-aware retrieval rather than treating the repository as plain text.

```mermaid
flowchart LR
    SRC[Repository source] --> TS[Tree-sitter parsing]
    TS --> SYM[Symbols / files / relationships]
    SYM --> LEX[Lexical index / BM25]
    SYM --> VEC[Vector embeddings]

    Q[Investigation query] --> LEX
    Q --> VEC

    LEX --> RRF[Hybrid retrieval / ranking]
    VEC --> RRF
    RRF --> C[Candidate code chunks]
```

The indexed representation can include functions, classes, methods, routes, imports, docstrings, and relationships used to expand investigation context.

---

## MCP Tools

The MCP server exposes the repository investigation capabilities as tools. The current tool set includes:

| Tool | Purpose |
|---|---|
| `search_code` | Hybrid lexical + vector code retrieval |
| `search_text` | Exhaustive literal text search for existence/absence investigations |
| `read_file` | Inspect exact source content and line ranges |
| `list_files` | Browse repository structure |
| `git_log` | Inspect commit history |
| `git_diff` | Inspect revisions and diffs |
| `run_test` | Execute targeted tests |
| `run_command` | Execute commands through an allowlisted security policy |

### Security boundaries

`run_command` is restricted to approved categories:

```text
build
 test
 lint
 type-check
```

Repository file access is also checked against the repository root to prevent path traversal outside the investigated project.

---

## Agent Guardrails

RepoPilot is intentionally bounded.

```mermaid
flowchart TD
    DECIDE[LLM proposes action] --> CONTRACT[Action/tool contract]
    CONTRACT --> PATH[Filesystem / argument preflight]
    PATH --> LOOP[Duplicate-call detection]
    LOOP --> EXEC[Tool execution]
    EXEC --> RESULT[Result validation]
    RESULT --> LEDGER[Evidence ledger]
    LEDGER --> BUDGET[Iteration / tool / execution budgets]
    BUDGET --> FINISH{Finish requirements met?}
    FINISH -- No --> DECIDE
    FINISH -- Yes --> DONE[Return answer]
```

The decision policy currently protects against:

- invalid action/tool combinations,
- missing required arguments,
- repeated identical tool calls,
- nonexistent or unsafe file paths,
- unsupported finish decisions,
- unverified findings,
- excessive iterations and tool calls.

The controller checks evidence after each action. An exact function or class definition can answer a location question immediately. For broader questions, once minimum coverage is met, the model must name a specific missing fact before it can request another tool.

Soft targets range from 3 calls for a definition lookup to 12 for debugging. After repeated unproductive steps the controller prompts a strategy change, then stops after four consecutive stalls. Repeated retrieval hits, covered line ranges, and rejected actions count toward that limit. The configured hard budgets still apply. If the last permitted tool establishes coverage, the model can return an answer without running another tool.

Results include a `stop_reason`. A `partial` result preserves verified observations and remaining gaps. An `inconclusive` result means the investigation stopped without usable verification. Prior chat turns supply context, but each new answer needs current evidence.

---

## Storage

RepoPilot supports two storage modes:

### SQLite / local mode

The default path is designed for local development, student machines, and simple CI environments.

```mermaid
flowchart LR
    INDEX[Index / Scanner] --> SQLITE[SQLiteCodeStore]
    SQLITE --> BM25[Lexical search]
    SQLITE --> VEC[Stored vectors]
    RET[HybridRetriever] --> SQLITE
```

### PostgreSQL / pgvector mode

The same storage abstraction can target PostgreSQL with vector search support for a more production-oriented deployment.

```mermaid
flowchart LR
    RET[HybridRetriever] --> STORE[PostgresCodeStore]
    STORE --> PG[(PostgreSQL + pgvector)]
```

---

## Quickstart

### Retrieval configuration

RepoPilot tokenizes code identifiers and natural-language questions, checks exact symbol definitions and combines lexical and vector results. Test questions favor test files. Multiple chunks from one file compete for space in the result list. A literal search can recover definitions outside the index. Retrieved previews remain unverified until inspected.

The default embedding is a local 384-dimensional hashed representation. To use neural retrieval, install the optional `neural` dependencies and set `REPOPILOT_EMBEDDING_MODEL` to a locally cached 384-dimensional model such as `sentence-transformers/all-MiniLM-L6-v2`. No weights are downloaded automatically. Run `repopilot index <repository>` after changing models. Indexing checks the model version as well as the file hash. The same setting must be used for retrieval.

Outside the authentication demo, `--model mock` can locate definitions and return verified excerpts. It marks broader explanations as partial. Use a configured language model for synthesized answers.

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/RepoPilot.git
cd RepoPilot
python -m pip install -e .
```

Python 3.12+ is recommended.

### 2. Configure an LLM provider

Copy the environment template:

```bash
cp .env.example .env
```

Then configure the provider required by your setup. RepoPilot supports the configured LLM clients in the project; an offline/mock provider can be used for deterministic development and testing.

### 3. Index a repository

```bash
python -m repopilot.cli.main index /path/to/repo --force
```

### 4. Investigate a repository

```bash
python -m repopilot.cli.main investigate /path/to/repo "How does the cache invalidation service work?" --model gemini:gemini-3.1-flash-lite
```

Other examples:

```bash
python -m repopilot.cli.main investigate /path/to/repo "Where are payments processed?" --model groq:openai/gpt-oss-120b

python -m repopilot.cli.main investigate /path/to/repo "Trace /login" --model mock
```

### 5. Run the MCP server

```bash
python -m repopilot.cli.main mcp-serve /path/to/repo
```

The stdio MCP server can be connected to MCP-compatible clients.

---

## Example Investigations

### 1. Trace a call path

> **“Trace how `search_code` works from the CLI to the storage layer.”**

A successful investigation should establish the concrete source chain rather than merely naming likely components:

```text
CLI
  ↓
InvestigationOrchestrator
  ↓
ToolExecutor / MCP
  ↓
search_code
  ↓
HybridRetriever
  ↓
BaseCodeStore
  ↓
SQLiteCodeStore / PostgresCodeStore
```

### 2. Investigate a failure

> **“Why is `testLoginWithExpiredToken` failing?”**

The investigation can combine targeted test execution, source inspection, Git history, and diffs before forming a root-cause explanation.

### 3. Compare releases

> **“What changed in authentication between `v1.0.0` and `v1.1.0`?”**

The agent can use Git history and diffs to connect source changes to a specific release-to-release behavior change.

### 4. Check whether a feature exists

> **“Does the code include JWT auth?”**

Existence/absence questions use search evidence differently from ordinary relevance retrieval: an exhaustive source-scope search is needed before making a repository-wide absence claim.

---

## CLI Reference

### Index

```bash
python -m repopilot.cli.main index /path/to/repo --force
```

### Investigate

```bash
python -m repopilot.cli.main investigate /path/to/repo "<question>" --model <provider:model>
```

Examples:

```bash
python -m repopilot.cli.main investigate . "Trace the request flow for /login" --model gemini:gemini-3.1-flash-lite
python -m repopilot.cli.main investigate . "Why is the cache stale?" --model mock
```

### MCP server

```bash
python -m repopilot.cli.main mcp-serve /path/to/repo
```

---

## Testing

Run the full test suite with:

```bash
python -m pytest tests/ -v
```

The suite covers the major project areas, including agent state/policy behavior, MCP tools, security boundaries, parsers, storage, and end-to-end investigation scenarios.

---

## Project Structure

```text
repopilot/
├── agent/
│   ├── orchestrator.py       # Investigation loop and evidence flow
│   ├── decision_policy.py    # Tool contracts, budgets, stopping rules
│   ├── state.py              # Structured investigation state + evidence
│   ├── prompts.py            # Agent system instructions
│   └── llm_client.py         # Provider abstraction
│
├── cli/
│   └── main.py               # CLI entry point
│
├── mcp_server/
│   ├── server.py              # MCP server + in-process ToolExecutor
│   └── tools/
│       ├── code_tools.py      # search/read/list/exact search
│       ├── git_tools.py       # Git history and diffs
│       └── execution_tools.py # Tests and sandboxed commands
│
├── retriever/
│   └── hybrid_retriever.py   # Hybrid lexical/vector retrieval
│
├── storage/
│   ├── base.py               # Storage abstraction
│   ├── sqlite_store.py       # SQLite backend
│   └── postgres_store.py     # PostgreSQL backend
│
└── indexer/
    └── ...                   # Repository scanning and parsing
```

---

## Design Principles

### 1. Retrieval is not verification

A retrieved chunk is a lead. The agent needs source inspection before treating it as verified code evidence.

### 2. Different questions require different evidence

A call-trace question needs a verified execution path. An existence/absence question needs search coverage appropriate to the claim.

### 3. The LLM proposes; the policy constrains

The model selects the next action, but tool contracts, path validation, budgets, and stopping rules remain deterministic.

### 4. Failure should be explicit

Transient provider failures, invalid tool calls, and insufficient evidence should be surfaced instead of silently becoming confident answers.

---

## License

MIT License. Free for academic, personal, and portfolio use.
