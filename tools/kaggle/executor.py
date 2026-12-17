"""Thin, testable wrapper around the official Kaggle CLI and its output formats."""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .errors import ConfigurationError, KaggleCommandError
from .files import is_safe_relative, posix
from .models import (
    CommandResult,
    KernelFetchResult,
    KernelStatusResult,
    KernelSubmission,
    RunStatus,
)


def run_command(
    args: Sequence[str], *, cwd: Path | None = None, timeout_seconds: float = 600
) -> CommandResult:
    """Default process boundary; tests inject a fake with the same signature."""
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [str(arg) for arg in args],
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        timeout=timeout_seconds,
        env=environment,
    )
    return CommandResult(
        tuple(str(arg) for arg in args), completed.returncode, completed.stdout, completed.stderr
    )


Runner = Callable[..., CommandResult]


_STATUS_LINE = re.compile(r'^.+? has status "(?P<status>[^"]+)"\s*$', re.MULTILINE)
_WORKER_STATUS = re.compile(r"^KernelWorkerStatus\.(?P<status>[A-Z_]+)$", re.IGNORECASE)
_FAILURE_LINE = re.compile(r'^Failure message: "(?P<message>.*)"\s*$', re.MULTILINE)
_PUSH_SUCCESS = re.compile(r"Kernel version\s+(?P<version>\d+)\s+successfully pushed\b", re.IGNORECASE)
_PUSH_URL = re.compile(r"progress at\s+(?P<url>https?://\S+)", re.IGNORECASE)
_PUSH_ERROR = re.compile(r"^Kernel push error:\s*(?P<message>.+)$", re.IGNORECASE | re.MULTILINE)
_PUSH_INVALID_INPUT = re.compile(
    r"The following are not valid (?:dataset|competition|kernel|model) sources and could not be added",
    re.IGNORECASE,
)
_WAIT_TIMEOUT_MESSAGE = (
    "Harness wait timed out; the remote kernel may still be running and was not cancelled."
)


def _is_absent_kernel_error(
    exc: Exception, *, owner: str, authenticated_username: str | None
) -> bool:
    """Recognize a missing slug without hiding a distinguishable auth failure.

    Kaggle's GetKernel endpoint returned HTTP 403 for a new private slug during
    the real acceptance run. Treat that response as absent only for the
    authenticated account's own namespace; a 403 for another owner remains an
    authorization error. Kaggle's conventional 404 remains unambiguously absent.
    """
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code == 404:
        return True
    return (
        status_code == 403
        and isinstance(authenticated_username, str)
        and owner.casefold() == authenticated_username.casefold()
    )


def _kernel_version_from_response(response: object) -> int:
    """Extract the current version from the SDK's GetKernel metadata envelope."""
    metadata = getattr(response, "metadata", None)
    version = getattr(metadata, "current_version_number", None)
    if not isinstance(version, int) or version <= 0:
        raise KaggleCommandError("Kaggle GetKernel response did not include a positive current version")
    return version


def remote_output_file_pattern(files: Sequence[str]) -> str | None:
    """Build a literal, anchored Kaggle output regex from safe relative paths."""
    normalized: list[str] = []
    for raw_path in files:
        if not is_safe_relative(raw_path):
            raise ConfigurationError(f"fetch_files entry must be a safe relative path: {raw_path}")
        normalized.append(str(posix(raw_path)))
    if not normalized:
        return None
    return r"\A(?:" + "|".join(re.escape(path) for path in dict.fromkeys(normalized)) + r")\Z"


def parse_kernel_status(output: str) -> KernelStatusResult:
    match = _STATUS_LINE.search(output.strip())
    if not match:
        raise KaggleCommandError(f"unrecognized Kaggle kernel status: {output.strip() or '<empty>'}")
    raw_status = match.group("status")
    worker_status = _WORKER_STATUS.fullmatch(raw_status.strip())
    normalized_status = worker_status.group("status") if worker_status else raw_status
    status_key = normalized_status.strip().lower().replace("_", "").replace("-", "")
    statuses = {
        "complete": RunStatus.SUCCESS,
        "running": RunStatus.RUNNING,
        "queued": RunStatus.QUEUED,
        "pending": RunStatus.QUEUED,
        "error": RunStatus.ERROR,
        "failed": RunStatus.ERROR,
        "cancelacknowledged": RunStatus.ERROR,
        "canceled": RunStatus.ERROR,
        "cancelled": RunStatus.ERROR,
    }
    if status_key not in statuses:
        raise KaggleCommandError(f"unsupported Kaggle kernel status: {raw_status}")
    failure_match = _FAILURE_LINE.search(output.strip())
    return KernelStatusResult(
        status=statuses[status_key],
        raw_status=raw_status,
        failure_message=failure_match.group("message") if failure_match else None,
        raw_output=output.strip(),
    )


def parse_kernel_submission(result: CommandResult) -> KernelSubmission:
    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    error_match = _PUSH_ERROR.search(output)
    if error_match:
        raise KaggleCommandError(f"Kaggle rejected kernel submission: {error_match.group('message')}")
    if _PUSH_INVALID_INPUT.search(output):
        raise KaggleCommandError(
            f"Kaggle pushed the kernel without one or more configured inputs: {output[:1000]}"
        )
    success_match = _PUSH_SUCCESS.search(output)
    if not success_match:
        detail = output[:1000] or "no CLI output"
        raise KaggleCommandError(
            f"Kaggle CLI exited successfully, but no pushed kernel version could be verified: {detail}"
        )
    url_match = _PUSH_URL.search(output)
    return KernelSubmission(
        command=result,
        version=int(success_match.group("version")),
        url=url_match.group("url").rstrip(".") if url_match else None,
    )


class KaggleKernelExecutor:
    def __init__(
        self,
        executable: str = "kaggle",
        runner: Runner = run_command,
        command_timeout_seconds: float = 600,
    ) -> None:
        self.executable = executable
        self.runner = runner
        if command_timeout_seconds <= 0:
            raise ConfigurationError("command timeout must be positive")
        self.command_timeout_seconds = command_timeout_seconds

    def _run(
        self,
        arguments: Sequence[str],
        *,
        check: bool = True,
        timeout_seconds: float | None = None,
    ) -> CommandResult:
        try:
            result = self.runner(
                [self.executable, *arguments],
                timeout_seconds=timeout_seconds or self.command_timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise KaggleCommandError(
                f"Kaggle CLI executable was not found: {self.executable}. Install it or pass --kaggle-bin."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise KaggleCommandError(
                f"Kaggle CLI command timed out after {exc.timeout} seconds: {' '.join(exc.cmd)}"
            ) from exc
        if check and result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "no CLI output"
            raise KaggleCommandError(
                f"Kaggle command failed ({result.returncode}): {detail}",
                returncode=result.returncode,
                stderr=result.stderr,
            )
        return result

    def doctor(self, *, check_auth: bool = False) -> CommandResult:
        version = self._run(["--version"])
        if check_auth:
            self._run(["kernels", "list", "-m", "--page-size", "1"])
        return version

    def passthrough(self, arguments: Sequence[str]) -> CommandResult:
        """Run any Kaggle CLI command; the caller interprets the exit code."""
        return self._run(arguments, check=False)

    def entered_competitions(self) -> set[str]:
        """Slugs of competitions whose rules the active account has accepted."""
        result = self._run(["competitions", "list", "--group", "entered", "--page-size", "200", "--csv"])
        return {
            match.group(1).casefold()
            for match in re.finditer(r"/competitions/([A-Za-z0-9_-]+)", result.stdout)
        }

    def quota(self) -> CommandResult:
        """Return the active account's GPU/TPU quota as JSON."""
        return self._run(["quota", "--format", "json"])

    def submit(self, staged_dir: Path, timeout_seconds: int) -> KernelSubmission:
        result = self._run(
            ["kernels", "push", "--path", str(staged_dir), "--timeout", str(timeout_seconds)]
        )
        return parse_kernel_submission(result)

    def kernel_current_version(self, kernel: str) -> int | None:
        """Return the latest remote version, or None only when the slug is absent.

        Kaggle's CLI exposes version-qualified operations but not the current
        version number. Its installed SDK is the CLI's own API client and exposes
        this metadata directly.
        """
        owner, slug = kernel.split("/", 1)
        authenticated_username: str | None = None
        try:
            from kaggle import KaggleApi
            from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

            api = KaggleApi()
            api.authenticate()
            configured_username = api.config_values.get("username")
            authenticated_username = (
                configured_username if isinstance(configured_username, str) else None
            )
            request = ApiGetKernelRequest()
            request.user_name = owner
            request.kernel_slug = slug
            with api.build_kaggle_client() as client:
                response = client.kernels.kernels_api_client.get_kernel(request)
            return _kernel_version_from_response(response)
        except Exception as exc:  # Kaggle SDK exposes HTTP errors by implementation version.
            if _is_absent_kernel_error(
                exc, owner=owner, authenticated_username=authenticated_username
            ):
                return None
            raise KaggleCommandError(
                f"could not determine current Kaggle kernel version for {kernel}: {exc}"
            ) from exc

    def status(self, kernel: str, *, timeout_seconds: float | None = None) -> KernelStatusResult:
        result = self._run(["kernels", "status", kernel], timeout_seconds=timeout_seconds)
        return parse_kernel_status(f"{result.stdout}\n{result.stderr}")

    def wait(
        self,
        kernel: str,
        *,
        timeout_seconds: int,
        poll_interval_seconds: int,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> KernelStatusResult:
        if timeout_seconds <= 0 or poll_interval_seconds <= 0:
            raise ConfigurationError("wait timeout and poll interval must be positive")
        deadline = clock() + timeout_seconds
        latest: KernelStatusResult | None = None
        while True:
            remaining = deadline - clock()
            if remaining <= 0:
                return KernelStatusResult(
                    RunStatus.TIMEOUT,
                    latest.raw_status if latest else None,
                    _WAIT_TIMEOUT_MESSAGE,
                    latest.raw_output if latest else "",
                )
            latest = self.status(kernel, timeout_seconds=min(self.command_timeout_seconds, remaining))
            if latest.status.terminal:
                return latest
            remaining = deadline - clock()
            if remaining <= 0:
                return KernelStatusResult(
                    RunStatus.TIMEOUT,
                    latest.raw_status,
                    _WAIT_TIMEOUT_MESSAGE,
                    latest.raw_output,
                )
            sleeper(min(poll_interval_seconds, remaining))

    def fetch(
        self, kernel: str, destination: Path, *, fetch_files: Sequence[str] = ()
    ) -> KernelFetchResult:
        destination.mkdir(parents=True, exist_ok=True)
        pattern = remote_output_file_pattern(fetch_files)
        arguments = ["kernels", "output", kernel, "--path", str(destination), "--force"]
        if pattern:
            arguments.extend(["--file-pattern", pattern])
        output = self._run(arguments, check=False)
        log_files = tuple(sorted(path for path in destination.rglob("*.log") if path.is_file()))
        if fetch_files:
            fetched_files = tuple(
                destination / posix(path)
                for path in fetch_files
                if (destination / posix(path)).is_file()
            )
        else:
            fetched_files = tuple(
                sorted(path for path in destination.rglob("*") if path.is_file() and path not in log_files)
            )
        return KernelFetchResult(
            command=output,
            log_files=log_files,
            fetched_files=fetched_files,
            requested_files=tuple(fetch_files),
        )
