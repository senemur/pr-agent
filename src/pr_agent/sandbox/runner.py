"""Isolated command execution sandboxes (Docker container + local fallback)."""

import asyncio
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

SandboxMode = Literal["auto", "docker", "local"]


class CommandResult(BaseModel):
    """Normalized output of a command executed inside a sandbox."""

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: float = 0.0
    sandbox_mode: Literal["docker", "local"]

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def format_for_llm(self, *, max_chars: int = 6000) -> str:
        """Render concise, bounded output suitable for an agent tool response."""
        parts = [f"exit_code: {self.exit_code} (sandbox={self.sandbox_mode})"]
        if self.timed_out:
            parts.append("STATUS: COMMAND TIMED OUT")
        if self.stdout.strip():
            parts.append(f"--- STDOUT ---\n{self.stdout.strip()}")
        if self.stderr.strip():
            parts.append(f"--- STDERR ---\n{self.stderr.strip()}")
        text = "\n".join(parts)
        if len(text) > max_chars:
            half = max_chars // 2 - 40
            omitted = len(text) - (2 * half)
            text = f"{text[:half]}\n... [{omitted} chars truncated] ...\n{text[-half:]}"
        return text


class SandboxRunner(ABC):
    """Abstract interface for running shell/test commands against a repository."""

    mode: Literal["docker", "local"]

    def __init__(self, repo_path: Path) -> None:
        self.repo_path = repo_path.resolve()

    @abstractmethod
    async def run(self, command: str, *, timeout_seconds: int = 60) -> CommandResult:
        """Execute a command inside the sandboxed workspace."""


class LocalSandbox(SandboxRunner):
    """Runs commands locally inside repo_path with timeout protection."""

    mode: Literal["docker", "local"] = "local"

    async def run(self, command: str, *, timeout_seconds: int = 60) -> CommandResult:
        start = time.perf_counter()
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.repo_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return CommandResult(
            command=command,
            exit_code=-1 if timed_out else (proc.returncode or 0),
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_ms=duration_ms,
            sandbox_mode="local",
        )


class DockerSandbox(SandboxRunner):
    """Runs commands in an ephemeral, network-isolated, resource-limited Docker container."""

    mode: Literal["docker", "local"] = "docker"

    def __init__(
        self,
        repo_path: Path,
        *,
        image: str = "pr-agent-sandbox:py312",
        memory_limit: str = "512m",
        cpu_limit: str = "1",
        pids_limit: int = 128,
    ) -> None:
        super().__init__(repo_path)
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit

    async def run(self, command: str, *, timeout_seconds: int = 60) -> CommandResult:
        start = time.perf_counter()
        args = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--pids-limit",
            str(self.pids_limit),
            "-v",
            f"{self.repo_path}:/workspace",
            "-w",
            "/workspace",
            self.image,
            "sh",
            "-c",
            command,
        ]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return CommandResult(
            command=command,
            exit_code=-1 if timed_out else (proc.returncode or 0),
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_ms=duration_ms,
            sandbox_mode="docker",
        )


def is_docker_available(*, image: str | None = None) -> bool:
    """Return True if Docker daemon is reachable (and optionally if image exists locally)."""
    if shutil.which("docker") is None:
        return False
    try:
        info = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if info.returncode != 0:
            return False
        if image:
            inspect = subprocess.run(
                ["docker", "image", "inspect", image],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return inspect.returncode == 0
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False


def create_sandbox(
    repo_path: Path,
    *,
    mode: SandboxMode = "auto",
    docker_image: str = "pr-agent-sandbox:py312",
) -> SandboxRunner:
    """Create the requested sandbox runner, falling back cleanly in 'auto' mode."""
    if mode == "local":
        return LocalSandbox(repo_path)
    if mode == "docker":
        if not is_docker_available(image=docker_image):
            raise RuntimeError(
                f"Docker sandbox requested but image '{docker_image}' or Docker daemon "
                "is unavailable. Build it with: "
                f"docker build -f src/pr_agent/sandbox/Dockerfile.runner -t {docker_image} ."
            )
        return DockerSandbox(repo_path, image=docker_image)

    # mode == "auto": prefer Docker when both daemon and sandbox image are ready
    if is_docker_available(image=docker_image):
        return DockerSandbox(repo_path, image=docker_image)
    return LocalSandbox(repo_path)
