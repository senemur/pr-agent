# PR Agent

Autonomous PR reviewer and issue-solving AI coding agent built from first principles (no heavy agent frameworks).

## Roadmap

- **Phase 1 — Structured PR Reviewer:** Multi-provider LLM layer (Gemini + OpenAI-compatible fallback), GitHub PR diff & context fetcher, structured inline review comments.
- **Phase 2 — Autonomous Issue Solver + Docker Sandbox:** Custom agent loop (`search_code`, `read_file`, `edit_file`, `run_tests`), self-correction on test failures, Draft PR creation (Human-in-the-Loop).
- **Phase 3 — Evals & Observability:** Mini SWE-bench suite (15–20 bug scenarios), pass@1, token/cost/latency metrics, step-by-step execution traces.
- **Phase 4 — Automation & Dashboard:** GitHub webhook triggers and a live approval/trace UI.

## Quickstart

```bash
uv sync
cp .env.example .env
# Add your GEMINI_API_KEY (and optional GITHUB_TOKEN / fallback provider) to .env

uv run pr-agent doctor
uv run pytest
```
