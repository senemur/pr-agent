"""FastAPI application serving the AI-Native Dashboard, SSE streams, and GitHub Webhooks."""

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from pr_agent import __version__
from pr_agent.api.jobs import JobManager
from pr_agent.api.webhook import extract_webhook_action, verify_github_signature
from pr_agent.config import Settings, get_settings
from pr_agent.evals import load_eval_report
from pr_agent.github import GitHubAPIError, GitOperationError
from pr_agent.sandbox import SandboxMode, is_docker_available

_STATIC_DIR = Path(__file__).parent / "static"


class StartReviewRequest(BaseModel):
    pr_url: str = Field(description="GitHub PR URL or 'owner/repo#123'.")
    use_fallback: bool = False


class StartSolveRequest(BaseModel):
    repo_path: str = Field(description="Absolute or relative path to a local git repository.")
    issue: str = Field(description="Bug or feature description to solve.")
    sandbox_mode: SandboxMode = "auto"
    test_cmd: str = "pytest"
    max_steps: int | None = Field(default=None, ge=1, le=50)
    use_fallback: bool = False


class StartFixRequest(BaseModel):
    issue_url: str = Field(description="GitHub Issue URL or 'owner/repo#42'.")
    sandbox_mode: SandboxMode = "auto"
    test_cmd: str = "pytest"
    max_steps: int | None = Field(default=None, ge=1, le=50)
    use_fallback: bool = False


class RejectRequest(BaseModel):
    reason: str = ""


def create_app(
    settings: Settings | None = None,
    *,
    job_manager: JobManager | None = None,
    eval_results_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the PR Agent FastAPI application."""
    cfg = settings or get_settings()
    manager = job_manager or JobManager(cfg)
    evals_dir = eval_results_dir or Path("evals/results")

    app = FastAPI(
        title="PR Agent — AI-Native Control Plane",
        version=__version__,
    )
    app.state.settings = cfg
    app.state.job_manager = manager

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "gemini_configured": cfg.has_gemini,
            "gemini_model": cfg.gemini_model,
            "fallback_configured": cfg.has_fallback,
            "fallback_model": cfg.fallback_model,
            "github_token_configured": bool(cfg.github_token),
            "webhook_secret_configured": bool(cfg.github_webhook_secret),
            "docker_sandbox_ready": is_docker_available(image="pr-agent-sandbox:py312"),
        }

    @app.get("/api/jobs")
    async def list_jobs() -> list[dict[str, Any]]:
        return [j.model_dump() for j in manager.list_jobs()]

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job.model_dump()

    @app.get("/api/jobs/{job_id}/stream")
    async def stream_job(job_id: str) -> StreamingResponse:
        if manager.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return StreamingResponse(
            manager.subscribe(job_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/jobs/review")
    async def start_review(req: StartReviewRequest) -> dict[str, Any]:
        job = manager.start_review_job(req.pr_url, use_fallback=req.use_fallback)
        return job.model_dump()

    @app.post("/api/jobs/solve")
    async def start_solve(req: StartSolveRequest) -> dict[str, Any]:
        repo = Path(req.repo_path)
        if not repo.exists() or not repo.is_dir():
            raise HTTPException(status_code=400, detail=f"Repository not found: {req.repo_path}")
        job = manager.start_solve_job(
            repo,
            req.issue,
            sandbox_mode=req.sandbox_mode,
            test_cmd=req.test_cmd,
            max_steps=req.max_steps,
            use_fallback=req.use_fallback,
        )
        return job.model_dump()

    @app.post("/api/jobs/fix")
    async def start_fix(req: StartFixRequest) -> dict[str, Any]:
        job = manager.start_issue_fix_job(
            req.issue_url,
            sandbox_mode=req.sandbox_mode,
            test_cmd=req.test_cmd,
            max_steps=req.max_steps,
            use_fallback=req.use_fallback,
        )
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/approve")
    async def approve_job(job_id: str) -> dict[str, Any]:
        try:
            job = await manager.approve_job(job_id)
            return job.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError, GitHubAPIError, GitOperationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/reject")
    async def reject_job(job_id: str, req: RejectRequest) -> dict[str, Any]:
        try:
            job = manager.reject_review_job(job_id, reason=req.reason)
            return job.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/evals")
    async def list_evals() -> list[dict[str, Any]]:
        if not evals_dir.exists():
            return []
        reports = []
        for path in sorted(evals_dir.glob("*.json"), reverse=True):
            try:
                reports.append(load_eval_report(path).model_dump())
            except Exception:
                continue
        return reports

    @app.get("/api/traces")
    async def list_traces() -> list[dict[str, Any]]:
        trace_dir = cfg.trace_dir
        if not trace_dir.exists():
            return []
        traces: list[dict[str, Any]] = []
        for path in sorted(trace_dir.glob("*.json"), reverse=True)[:20]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data["_file"] = path.name
                traces.append(data)
            except Exception:
                continue
        return traces

    @app.post("/webhooks/github")
    async def github_webhook(
        request: Request,
        x_github_event: str = Header(default="", alias="X-GitHub-Event"),
        x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        if cfg.github_webhook_secret:
            if not verify_github_signature(
                raw_body, x_hub_signature_256, cfg.github_webhook_secret
            ):
                raise HTTPException(status_code=401, detail="Invalid webhook signature.")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc

        action = extract_webhook_action(x_github_event, payload)
        if action is None:
            return {"accepted": False, "reason": f"Ignored event '{x_github_event}'."}

        if action["action"] == "fix":
            job = manager.start_issue_fix_job(action["issue_url"])
        else:
            job = manager.start_review_job(action["pr_url"])
        return {
            "accepted": True,
            "action": action["action"],
            "trigger": action["trigger"],
            "job_id": job.id,
            "status": job.status,
        }

    return app
