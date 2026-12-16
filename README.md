# PR Agent — Autonomous PR Reviewer & Issue-Solving AI Coding Agent

[![CI](https://github.com/senemur/pr-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/senemur/pr-agent/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

A production-minded AI coding agent built **from first principles in Python** (no LangChain/CrewAI black-box wrappers), featuring:

- **Resilient Multi-Provider LLM Layer:** Async Google Gemini (`google-genai` with multi-turn `thought_signature` preservation) + automatic exponential-backoff retry and seamless failover to any OpenAI-compatible provider (Cerebras, Groq, OpenRouter, GitHub Models, Ollama).
- **Line-Grounded PR Reviewer:** Annotates unified diffs with exact new-file line numbers, filters lockfile/binary noise within a context budget, and deterministically validates LLM findings against valid diff hunks before posting inline GitHub comments (eliminating GitHub `422` line-hallucination errors).
- **Custom Tool-Calling Agent Loop + Docker Sandbox:** From-scratch ReAct loop with path-traversal-hardened coding tools (`list_files`, `search_code`, `read_file`, `edit_file`, `write_file`, `run_tests`, `git_diff`, `finish`), network-isolated Docker execution (`--network none --memory 512m --cpus 1 --pids-limit 128`), loop breaker, cost/step caps, and a **Verification Gate** that blocks premature `finish` calls if tests were not re-run after edits.
- **Mini SWE-bench Eval Harness:** 10 diverse bug-fix scenarios graded by **held-out hidden tests** injected only after the agent exits, measuring Pass@1, False Positive rate, steps, latency, tokens, and cost.

---

## Architecture

```mermaid
flowchart LR
    CLI[CLI: review / solve / eval] --> Router[LLMRouter<br/>Retry + 429 Failover + Cost]
    Router --> Gemini[Gemini 2.5 Flash<br/>thought_signature + JSON Schema]
    Router -. 429 / 5xx Failover .-> Fallback[OpenAI-Compat Fallback<br/>Cerebras / Groq / Ollama]

    CLI --> Reviewer[PRReviewer<br/>Diff Line Annotator + Grounding]
    Reviewer --> GitHub[GitHub REST v3 Client]

    CLI --> Loop[IssueSolverAgent Loop<br/>Verification Gate + Guardrails]
    Loop --> Tools[ToolRegistry<br/>Path-Safe Coding Tools]
    Tools --> Sandbox[DockerSandbox<br/>--network none, 512MB, 1 CPU]
    Loop --> Traces[JSON Execution Traces]
```

---

## Live Benchmark Results (Mini SWE-bench, Docker Sandbox)

Evaluated on 5 diverse tasks (`validation`, `LRU cache`, `security/path-traversal`, `multi-file invoice`, `hard config deep-merge`) inside `--network none` Docker containers, graded strictly by **held-out hidden tests**:

| Run Label | Model | Sandbox | Pass@1 (Hidden Grader) | False Positives | Avg Steps | Avg Time | Total Tokens | Total Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-2.5-flash` *(+ automatic 429 failover)* | `gemini-2.5-flash` | `docker` | **5/5 (100.0%)** | 0 | 11.2 | 27.39s | 120,768 | `$0.014741` |
| `cerebras-gpt-oss-120b` *(fallback only)* | `gpt-oss-120b` | `docker` | **4/5 (80.0%)** | 1 | 11.0 | 132.82s | 114,148 | `$0.000000` |

### Key Empirical Findings
1. **Failover Under Real Rate Limits:** During the 5-task run, Gemini hit its 15 RPM free-tier `429 RESOURCE_EXHAUSTED` quota; `LLMRouter` automatically failed over to Cerebras without losing a single task (`5/5 PASS`).
2. **Hidden Grader Caught a Real False Positive:** On `09_config_deep_merge` (hard), `gpt-oss-120b` passed the visible starter test and reported `tests_passed=True`, but the held-out hidden grader caught an unfixed deep-copy edge case (`FAIL (FP)`).

Full reports are stored in `evals/results/`.

---

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Configure API keys
cp .env.example .env
# Edit .env with GEMINI_API_KEY (and optional FALLBACK_* / GITHUB_TOKEN)

# 3. Verify environment & live LLM structured output
uv run pr-agent doctor
uv run pr-agent ping --provider primary
uv run pr-agent ping --provider fallback

# 4. Build the isolated Docker sandbox image (recommended)
docker build -f src/pr_agent/sandbox/Dockerfile.runner -t pr-agent-sandbox:py312 .
```

## Usage

```bash
# Review any public (or private with GITHUB_TOKEN) Pull Request
uv run pr-agent review owner/repo#123
uv run pr-agent review https://github.com/owner/repo/pull/123 --post

# Autonomously solve an issue in a local git repo inside Docker
uv run pr-agent solve --repo /path/to/repo --sandbox docker --issue "Fix off-by-one bug in pagination"
uv run pr-agent solve --repo /path/to/repo --sandbox docker --issue-url owner/repo#42

# End-to-end GitHub Issue -> Clone -> Branch -> Sandbox Fix -> Draft PR (HITL)
uv run pr-agent fix owner/repo#42 --sandbox docker
uv run pr-agent fix owner/repo#42 --sandbox docker --open-pr

# Run the Mini SWE-bench evaluation suite and compare models
uv run pr-agent eval --sandbox docker --label gemini-run
uv run pr-agent eval --sandbox docker --fallback --label fallback-run
uv run pr-agent eval-compare evals/results/<run1>.json evals/results/<run2>.json

# Launch the AI-Native Control Plane Dashboard & GitHub Webhook Server
uv run pr-agent serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
# Webhook endpoint: POST /webhooks/github (supports HMAC-SHA256 X-Hub-Signature-256)
```

## Development & Tests

```bash
uv run pytest -v
uv run ruff check .
```

## Roadmap

- [x] **Phase 1:** Multi-provider LLM layer (Gemini + OpenAI-compatible fallback), GitHub PR client, line-grounded PR Reviewer, JSON traces.
- [x] **Phase 2:** Network-isolated Docker sandbox, path-safe coding tools, custom tool-calling `IssueSolverAgent` loop with Verification Gate.
- [x] **Phase 3:** 10-task Mini SWE-bench suite with anti-tampering hidden grader, false-positive detection, and model benchmark comparison.
- [x] **Phase 4:** FastAPI Control Plane (`pr-agent serve`), HMAC-SHA256 GitHub Webhook receiver (`@pr-agent review`), live SSE step streaming, Eval/Trace viewer, and Human-in-the-Loop approval gate.
