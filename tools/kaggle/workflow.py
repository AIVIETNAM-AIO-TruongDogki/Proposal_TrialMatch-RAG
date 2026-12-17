"""Stage, push, wait, fetch, validate and record one Kaggle kernel run."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import ConfigurationError, MissingOutputError, OutputValidationError
from .executor import KaggleKernelExecutor
from .files import posix, sha256_file
from .models import KernelConfig, KernelFetchResult, RunMetadata, RunStatus
from .run_store import RunStore
from .validation import (
    load_artifact_manifest,
    observed_hardware_from_result,
    validate_expected_hardware,
    validate_outputs,
)

FETCH_ATTEMPTS = 3
ARTIFACT_MANIFEST = "artifact_manifest.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- naming and locking


def kaggle_slugify(title: str) -> str:
    """Derive the lowercase ASCII slug Kaggle assigns to an ordinary kernel title."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def validate_title_slug(config: KernelConfig) -> None:
    configured_slug = config.id.split("/", 1)[1]
    derived_slug = kaggle_slugify(config.title)
    if configured_slug != derived_slug:
        raise ConfigurationError(
            "kernel title/id slug mismatch: "
            f"configured slug={configured_slug!r}, derived slug={derived_slug!r}, "
            f"title={config.title!r}"
        )


def _lock_filename(kernel: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "-", kernel).strip("-.")[:80] or "kernel"
    digest = hashlib.sha256(kernel.encode("utf-8")).hexdigest()[:16]
    return f"{readable}-{digest}.lock"


@contextmanager
def kernel_lock(kernel: str, work_root: Path) -> Iterator[Path]:
    """Fail fast if another local process is already driving this kernel slug."""
    lock_dir = work_root / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / _lock_filename(kernel)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ConfigurationError(
            f"kernel {kernel!r} is already locked by another harness process: {lock_path}"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"kernel": kernel, "pid": os.getpid()}) + "\n")
        yield lock_path
    finally:
        lock_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- git provenance


def _git_root(path: Path) -> Path | None:
    resolved = path.resolve()
    return next(
        (candidate for candidate in (resolved, *resolved.parents) if (candidate / ".git").exists()),
        None,
    )


def _git(root: Path, *arguments: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *arguments],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_identity(source_dir: Path) -> tuple[str | None, bool | None]:
    """Return (HEAD commit, working tree dirty) or Nones outside a repository."""
    root = _git_root(source_dir)
    if root is None:
        return None, None
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    return (
        commit.stdout.strip() if commit and commit.returncode == 0 else None,
        bool(status.stdout.strip()) if status and status.returncode == 0 else None,
    )


def git_file_tracked(source_code: Path) -> bool | None:
    """Whether a file is tracked by Git, or None when Git cannot answer."""
    root = _git_root(source_code.parent)
    if root is None:
        return None
    try:
        relative = source_code.resolve().relative_to(root)
    except ValueError:
        return None
    result = _git(root, "ls-files", "--error-unmatch", "--", relative.as_posix())
    return None if result is None else result.returncode == 0


def validate_source_inside_repository(source_dir: Path, source_code: Path) -> None:
    """A source directory inside a repository may not point its code_file outside it."""
    root = _git_root(source_dir)
    if root is None:
        return
    try:
        source_code.resolve().relative_to(root)
    except ValueError as exc:
        raise ConfigurationError("code_file must remain within the repository") from exc


# --------------------------------------------------------------------------- staging


def kernel_metadata(config: KernelConfig) -> dict[str, Any]:
    """The kernel-metadata.json Kaggle expects; it never contains credentials."""
    metadata: dict[str, Any] = {
        "id": config.id,
        "title": config.title,
        "code_file": config.code_file,
        "language": config.language,
        "kernel_type": config.kernel_type,
        "is_private": config.is_private,
        "enable_gpu": config.enable_gpu,
        "enable_internet": config.enable_internet,
        "dataset_sources": list(config.dataset_sources),
        "competition_sources": list(config.competition_sources),
        "kernel_sources": list(config.kernel_sources),
        "model_sources": list(config.model_sources),
    }
    if config.machine_shape:
        metadata["machine_shape"] = config.machine_shape
    return metadata


def _parameter_wrapper(code: bytes, parameters: dict[str, Any], code_file: str) -> str:
    """Embed parameters into a self-contained script exposing HARNESS_PARAMETERS."""
    try:
        parameters_json = json.dumps(parameters, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"parameters must be finite JSON-compatible values: {exc}") from exc
    original = base64.b64encode(code).decode("ascii")
    encoded = base64.b64encode(parameters_json.encode("utf-8")).decode("ascii")
    return (
        "# Generated by tools.kaggle; this file is self-contained.\n"
        "import base64 as __harness_b64, json as __harness_json, os as __harness_os\n"
        f"__harness_parameters_json = __harness_b64.b64decode('{encoded}').decode('utf-8')\n"
        "__harness_os.environ['RESEARCH_HARNESS_PARAMETERS'] = __harness_parameters_json\n"
        "HARNESS_PARAMETERS = __harness_json.loads(__harness_parameters_json)\n"
        f"__harness_source = __harness_b64.b64decode('{original}').decode('utf-8')\n"
        f"exec(compile(__harness_source, {code_file!r}, 'exec'), globals(), globals())\n"
    )


def stage_kernel(source_dir: Path, build_dir: Path, config: KernelConfig) -> Path:
    """Copy code_file into a fresh build directory and write kernel-metadata.json."""
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise ConfigurationError(f"source directory does not exist: {source_dir}")
    if build_dir.exists():
        raise ConfigurationError(f"staging directory already exists: {build_dir}")
    source_code = source_dir / config.code_file
    validate_source_inside_repository(source_dir, source_code)
    if not source_code.is_file():
        raise ConfigurationError(f"code_file does not exist in source directory: {config.code_file}")
    if config.parameters and (config.kernel_type != "script" or config.language != "python"):
        raise ConfigurationError(
            "inline parameters require a Python script kernel; use an explicit Kaggle input otherwise"
        )
    build_dir.mkdir(parents=True)
    staged_code = build_dir / config.code_file
    staged_code.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_code, staged_code)
    if config.parameters:
        staged_code.write_text(
            _parameter_wrapper(staged_code.read_bytes(), config.parameters, config.code_file),
            encoding="utf-8",
        )
    (build_dir / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata(config), indent=2) + "\n", encoding="utf-8"
    )
    return build_dir


def preflight_kernel_submission(executor: KaggleKernelExecutor, config: KernelConfig) -> None:
    """Reject mutable producer reuse and changed evaluation sources before push."""
    if config.immutable_kernel:
        existing_version = executor.kernel_current_version(config.id)
        if existing_version is not None:
            raise ConfigurationError(
                f"immutable kernel slug already exists: {config.id} "
                f"(current version {existing_version}); use a new slug"
            )
    for expectation in config.kernel_source_expectations:
        latest_version = executor.kernel_current_version(expectation.kernel)
        if latest_version is None:
            raise ConfigurationError(
                f"could not determine current version for artifact source {expectation.kernel}"
            )
        if latest_version != expectation.version:
            raise ConfigurationError(
                f"Artifact source {expectation.kernel} was recorded at version "
                f"{expectation.version}, but Kaggle currently reports version {latest_version}. "
                "Refusing evaluation because kernel_sources cannot guarantee the original artifact version."
            )


# --------------------------------------------------------------------------- full run


def _combine_error(current: str | None, new: str) -> str:
    return f"{current}; {new}" if current else new


def execute_run(
    executor: KaggleKernelExecutor,
    config: KernelConfig,
    source_dir: Path,
    *,
    work_root: Path = Path(".work/kaggle"),
    runs_root: Path = Path("runs"),
    kind: str = "experiment",
    run_id: str | None = None,
    account: str | None = None,
) -> tuple[RunStatus, Path]:
    """Run one kernel to a terminal state; always leaves a finalized metadata.json."""
    if kind not in {"experiment", "smoke"}:
        raise ConfigurationError("kind must be 'experiment' or 'smoke'")
    validate_title_slug(config)
    store = RunStore(runs_root)
    run_id = run_id or store.next_id(kind)
    commit, dirty = git_identity(source_dir)
    source_path = (source_dir.resolve() / config.code_file).resolve()
    metadata = RunMetadata(
        run_id=run_id,
        status=RunStatus.QUEUED,
        executor="kaggle",
        kernel=config.id,
        account=account,
        git_commit=commit,
        requested_hardware=config.machine_shape or ("GPU" if config.enable_gpu else None),
        expected_hardware_contains=config.expected_hardware_contains,
        internet=config.enable_internet,
        started_at=utc_now(),
        git_dirty=dirty,
        source_dir=str(source_dir.resolve()),
        source_path=str(source_path),
        config=config.as_dict(),
    )
    run_dir = store.create(run_id, kind, metadata, config.as_dict())
    build_dir = work_root / "builds" / run_id

    status = RunStatus.QUEUED
    submission_succeeded = False
    local_failures: list[str] = []
    lock_stack = ExitStack()

    def append_log(name: str, value: str) -> None:
        try:
            store.append_log(run_dir, name, value)
        except OSError as exc:
            local_failures.append(f"could not persist {name}: {exc}")

    try:
        lock_stack.enter_context(kernel_lock(config.id, work_root))
        preflight_kernel_submission(executor, config)
        if source_path.is_file():
            metadata.source_sha256 = sha256_file(source_path)
            metadata.source_git_tracked = git_file_tracked(source_path)
        if kind == "experiment" and metadata.source_git_tracked is False:
            raise ConfigurationError(f"full experiment source is not Git tracked: {config.code_file}")
        stage_kernel(source_dir, build_dir, config)
        staged_code_sha256 = sha256_file(build_dir / config.code_file)
        submitted = executor.submit(build_dir, config.timeout_seconds)
        submission_succeeded = True
        metadata.submitted_code_sha256 = staged_code_sha256
        append_log("stdout.log", submitted.command.stdout)
        append_log("stderr.log", submitted.command.stderr)
        metadata.kernel_version = submitted.version
        metadata.status = RunStatus.RUNNING
        try:
            store.write_metadata(run_dir, metadata)
        except OSError as exc:
            local_failures.append(f"could not persist intermediate metadata: {exc}")

        remote_reached_terminal = False
        try:
            remote_status = executor.wait(
                config.id,
                timeout_seconds=config.wait_timeout_seconds or config.timeout_seconds,
                poll_interval_seconds=config.poll_interval_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - finalization must cover runner failures
            status = RunStatus.ERROR
            metadata.error = str(exc)
        else:
            status = remote_status.status
            remote_reached_terminal = status.terminal and status != RunStatus.TIMEOUT
            metadata.remote_status = remote_status.raw_status
            metadata.remote_failure_message = remote_status.failure_message
            append_log("stdout.log", remote_status.raw_output)
            if remote_status.failure_message:
                metadata.error = remote_status.failure_message

        if remote_reached_terminal:
            try:
                fetched = fetch_with_retries(
                    executor, config.id, run_dir / "artifacts", config.fetch_files
                )
            except Exception as exc:  # noqa: BLE001 - finalization covers fetch failures
                status = RunStatus.ERROR
                metadata.error = _combine_error(metadata.error, f"Kaggle fetch failed: {exc}")
            else:
                status = _process_fetched_run(fetched, status, metadata, config, run_dir, append_log)

    except Exception as exc:  # noqa: BLE001 - guarantee a terminal record after run creation
        status = RunStatus.ERROR if submission_succeeded else RunStatus.SUBMIT_ERROR
        metadata.error = _combine_error(metadata.error, str(exc))
        append_log("stderr.log", str(exc))
    finally:
        if local_failures:
            status = RunStatus.ERROR
            metadata.error = _combine_error(metadata.error, "; ".join(local_failures))
        if status != RunStatus.SUCCESS and not metadata.error:
            metadata.error = (
                f"Kaggle run finished with status {status.value}; inspect stdout.log and stderr.log"
            )
        metadata.status = status
        metadata.finished_at = utc_now()
        try:
            try:
                store.write_metadata(run_dir, metadata)
            except OSError:
                # Retry once for transient replace/locking failures; a second failure propagates
                # rather than reporting a run that was never finalized on disk.
                store.write_metadata(run_dir, metadata)
        finally:
            lock_stack.close()
    return status, run_dir


def _fetch_complete(fetched: KernelFetchResult, destination: Path) -> bool:
    return bool(
        fetched.command.returncode == 0
        and fetched.log_files
        and all((destination / posix(path)).is_file() for path in fetched.requested_files)
    )


def fetch_with_retries(
    executor: KaggleKernelExecutor,
    kernel: str,
    destination: Path,
    fetch_files: Sequence[str],
    attempts: int = FETCH_ATTEMPTS,
    pause: float = 5.0,
) -> KernelFetchResult:
    """Retry a transient download failure; the last attempt is returned either way."""
    fetched = executor.fetch(kernel, destination, fetch_files=fetch_files)
    for _ in range(attempts - 1):
        if _fetch_complete(fetched, destination):
            break
        time.sleep(pause)
        fetched = executor.fetch(kernel, destination, fetch_files=fetch_files)
    return fetched


def _process_fetched_run(
    fetched: KernelFetchResult,
    status: RunStatus,
    metadata: RunMetadata,
    config: KernelConfig,
    run_dir: Path,
    append_log: Callable[[str, str], None],
) -> RunStatus:
    """Persist fetched evidence and validate a remotely terminal run."""
    artifacts = run_dir / "artifacts"

    def fail(new_status: RunStatus, message: str) -> None:
        nonlocal status
        status = new_status
        metadata.error = _combine_error(metadata.error, message)

    try:
        output = fetched.command
        append_log("stderr.log", output.stderr)
        if output.returncode != 0:
            detail = output.stderr.strip() or output.stdout.strip() or "no CLI error output"
            fail(
                RunStatus.ERROR,
                f"Kaggle output fetch command failed (exit code {output.returncode}): {detail}",
            )
        missing = [path for path in fetched.requested_files if not (artifacts / posix(path)).is_file()]
        if missing:
            fail(
                RunStatus.MISSING_OUTPUT if status == RunStatus.SUCCESS else status,
                "Requested remote output was not found: " + ", ".join(missing),
            )
        if not fetched.log_files:
            fail(RunStatus.ERROR, "Kaggle output download completed but contained no .log file")
        for log_file in fetched.log_files:
            try:
                append_log("stdout.log", log_file.read_text(encoding="utf-8", errors="replace"))
            except OSError as exc:
                fail(RunStatus.ERROR, f"could not read downloaded Kaggle log {log_file}: {exc}")

        if status == RunStatus.SUCCESS:
            try:
                result_data = validate_outputs(artifacts, config, run_dir)
                metadata.observed_hardware = observed_hardware_from_result(result_data)
                validate_expected_hardware(
                    config.expected_hardware_contains, metadata.observed_hardware
                )
            except MissingOutputError as exc:
                fail(RunStatus.MISSING_OUTPUT, str(exc))
            except OutputValidationError as exc:
                fail(RunStatus.ERROR, str(exc))

        if status == RunStatus.SUCCESS and _declares_artifact_manifest(config):
            manifest_path = artifacts / ARTIFACT_MANIFEST
            try:
                load_artifact_manifest(manifest_path)
            except OutputValidationError as exc:
                fail(RunStatus.ERROR, str(exc))
            else:
                metadata.remote_artifacts = {
                    "provider": "kaggle_kernel",
                    "kernel": metadata.kernel,
                    "kernel_version": metadata.kernel_version,
                    "manifest": ARTIFACT_MANIFEST,
                    "manifest_sha256": sha256_file(manifest_path),
                }
    except Exception as exc:  # noqa: BLE001 - caller finalizes all local failures
        metadata.error = _combine_error(metadata.error, f"output processing failed: {exc}")
        return RunStatus.ERROR
    return status


def _declares_artifact_manifest(config: KernelConfig) -> bool:
    return ARTIFACT_MANIFEST in {
        posix(value).as_posix() for value in (*config.fetch_files, *config.required_outputs)
    }
