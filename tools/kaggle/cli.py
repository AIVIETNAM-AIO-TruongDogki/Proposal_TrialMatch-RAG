"""Non-interactive command-line interface for Kaggle execution.

Every command prints one JSON object on stdout (errors go to stderr) so an agent
can parse the result. Exit code 0 means success, 1 a failed run, 2 a harness error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .accounts import (
    account_names,
    accounts_dir,
    add_account,
    choose_account,
    gpu_quota_hours,
    using_account,
)
from .config import load_kernel_config
from .errors import ConfigurationError, KaggleHarnessError
from .executor import KaggleKernelExecutor
from .files import posix
from .models import KernelConfig, RunStatus
from .run_store import RunStore
from .workflow import (
    execute_run,
    kernel_lock,
    preflight_kernel_submission,
    stage_kernel,
    validate_title_slug,
)

_FAILED_STATUSES = {
    RunStatus.ERROR,
    RunStatus.TIMEOUT,
    RunStatus.MISSING_OUTPUT,
    RunStatus.SUBMIT_ERROR,
}


def _emit(**values: Any) -> None:
    print(json.dumps(values, indent=2, default=str))


# --------------------------------------------------------------------------- parser


def default_kaggle_bin() -> str:
    """Prefer `kaggle` on PATH, else the one installed next to this interpreter (unactivated venv)."""
    sibling = Path(sys.executable).parent / "kaggle"
    return shutil.which("kaggle") or (str(sibling) if sibling.is_file() else "kaggle")


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kaggle-bin", default=default_kaggle_bin(), help="Kaggle CLI executable")
    parser.add_argument(
        "--command-timeout",
        type=float,
        default=600,
        help="Maximum seconds allowed for each local Kaggle CLI process",
    )
    parser.add_argument(
        "--account",
        help="Connected Kaggle username, or 'auto' for quota-aware selection",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.kaggle",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="resource", required=True)

    doctor = commands.add_parser("doctor", help="Check that the Kaggle CLI is available")
    doctor.add_argument(
        "--check-auth",
        action="store_true",
        help="Also perform a harmless authenticated Kaggle API request",
    )
    _add_runtime_options(doctor)

    accounts = commands.add_parser("accounts", help="Inspect connected account profiles")
    account_commands = accounts.add_subparsers(dest="action", required=True)
    account_commands.add_parser("list", help="List local profile names without reading tokens")
    add = account_commands.add_parser("add", help="Connect a Kaggle API token")
    add.add_argument("username")
    add.add_argument("--token-file", type=Path, required=True)
    quota = account_commands.add_parser("quota", help="Show GPU quota for connected profiles")
    _add_runtime_options(quota)

    passthrough = commands.add_parser(
        "exec",
        help="Run any Kaggle CLI command as one connected account",
        description=(
            "Run an arbitrary Kaggle CLI command with the selected account's token, e.g. "
            "`exec --account me -- datasets version -p DIR -m msg --dir-mode zip`."
        ),
    )
    _add_runtime_options(passthrough)
    passthrough.add_argument("kaggle_args", nargs=argparse.REMAINDER, help="Arguments after --")

    kernel = commands.add_parser("kernel", help="Manage generic Kaggle kernel jobs")
    kernel_commands = kernel.add_subparsers(dest="action", required=True)

    push = kernel_commands.add_parser(
        "push", aliases=["create", "update"], help="Stage and push a kernel version, do not wait"
    )
    push.add_argument("--config", type=Path, required=True)
    push.add_argument("--source", type=Path, required=True)
    push.add_argument("--work-root", type=Path, default=Path(".work/kaggle"))
    _add_runtime_options(push)

    run = kernel_commands.add_parser("run", help="Push, wait, fetch, validate, and record a run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--source", type=Path, required=True)
    run.add_argument("--kind", choices=("smoke", "experiment"), default="experiment")
    run.add_argument("--run-id")
    run.add_argument("--work-root", type=Path, default=Path(".work/kaggle"))
    run.add_argument("--runs-root", type=Path, default=Path("runs"))
    _add_runtime_options(run)

    status = kernel_commands.add_parser("status", help="Get normalized latest-run status")
    status.add_argument("kernel")
    _add_runtime_options(status)

    wait = kernel_commands.add_parser(
        "wait", help="Block and poll internally until the latest run is terminal"
    )
    wait.add_argument("kernel")
    wait.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Maximum seconds to remain attached; does not cancel the remote kernel",
    )
    wait.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Seconds between internal status queries (default: 60)",
    )
    _add_runtime_options(wait)

    fetch = kernel_commands.add_parser("fetch", help="Fetch latest output and logs")
    fetch.add_argument("kernel")
    fetch.add_argument("--destination", type=Path, required=True)
    fetch_selection = fetch.add_mutually_exclusive_group()
    fetch_selection.add_argument(
        "--config", type=Path, help="Use fetch_files from a kernel configuration"
    )
    fetch_selection.add_argument(
        "--file", action="append", dest="files", help="Fetch one exact remote output path; repeatable"
    )
    _add_runtime_options(fetch)

    return parser


# --------------------------------------------------------------------------- account resolution


def _executor(args: argparse.Namespace) -> KaggleKernelExecutor:
    return KaggleKernelExecutor(args.kaggle_bin, command_timeout_seconds=args.command_timeout)


def _account_for_kernel(requested: str | None, kernel: str) -> str | None:
    """A read on an existing kernel must use the kernel owner's account."""
    if requested is None:
        return None
    owner = kernel.split("/", 1)[0]
    selected = owner if requested == "auto" else requested
    if selected.casefold() != owner.casefold():
        raise ConfigurationError(
            f"kernel {kernel!r} belongs to {owner!r}, not selected account {selected!r}"
        )
    return selected


def _account_for_config(
    args: argparse.Namespace,
    executor: KaggleKernelExecutor,
    config: KernelConfig,
    exclude: set[str] | None = None,
) -> str | None:
    if args.account != "auto":
        return args.account
    required = config.timeout_seconds / 3600 if config.enable_gpu else 0
    return choose_account(
        executor,
        required_gpu_hours=required,
        exclude=exclude,
        required_competitions=config.competition_sources,
    )


def _config_for_account(config: KernelConfig, account: str | None) -> KernelConfig:
    """Re-home the kernel slug under the account that will own it."""
    if account is None:
        return config
    return replace(config, id=f"{account}/{config.id.split('/', 1)[1]}")


def _quota_submission_failure(run_dir: Path) -> bool:
    metadata = RunStore.read_metadata(run_dir)
    error = str(metadata.get("error") or "").casefold()
    return (
        metadata.get("status") == RunStatus.SUBMIT_ERROR.value
        and metadata.get("kernel_version") is None
        and "quota" in error
        and any(word in error for word in ("exhaust", "exceed", "limit", "insufficient"))
    )


# --------------------------------------------------------------------------- commands


def _run_kernel(args: argparse.Namespace, executor: KaggleKernelExecutor) -> int:
    """Run once; with --account auto, fall over to the next account on a quota rejection."""
    base_config = load_kernel_config(args.config)
    attempts: list[dict[str, Any]] = []
    excluded: set[str] = set()
    while True:
        try:
            account = _account_for_config(args, executor, base_config, exclude=excluded)
        except ConfigurationError as exc:
            if not attempts:
                raise
            last = attempts[-1]
            _emit(
                status=RunStatus.SUBMIT_ERROR.value,
                kernel=last["kernel"],
                account=last["account"],
                run_dir=last["run_dir"],
                error=str(exc),
                attempts=attempts,
            )
            return 1
        config = _config_for_account(base_config, account)
        run_id = args.run_id
        if args.account == "auto" and run_id and account:
            run_id = f"{run_id}-{account}"
        with using_account(account):
            status, run_dir = execute_run(
                executor,
                config,
                args.source,
                work_root=args.work_root,
                runs_root=args.runs_root,
                kind=args.kind,
                run_id=run_id,
                account=account,
            )
        attempts.append({"account": account, "kernel": config.id, "run_dir": str(run_dir)})
        retry = args.account == "auto" and _quota_submission_failure(run_dir)
        if retry:
            excluded.add(account)
        if not retry or len(excluded) >= len(account_names()):
            _emit(
                status=status.value,
                kernel=config.id,
                account=account,
                run_dir=str(run_dir),
                error=RunStore.read_metadata(run_dir).get("error")
                if status != RunStatus.SUCCESS
                else None,
                attempts=attempts if len(attempts) > 1 else None,
            )
            return 0 if status == RunStatus.SUCCESS else 1


def _push_kernel(args: argparse.Namespace, executor: KaggleKernelExecutor) -> int:
    base_config = load_kernel_config(args.config)
    account = _account_for_config(args, executor, base_config)
    config = _config_for_account(base_config, account)
    with using_account(account):
        validate_title_slug(config)
        build = args.work_root / "builds" / f"push-{config.id.replace('/', '-')}-{uuid.uuid4().hex[:8]}"
        with kernel_lock(config.id, args.work_root):
            preflight_kernel_submission(executor, config)
            stage_kernel(args.source, build, config)
            result = executor.submit(build, config.timeout_seconds)
    _emit(
        status="QUEUED",
        kernel=config.id,
        account=account,
        kernel_version=result.version,
        url=result.url,
        output=result.command.stdout.strip(),
        staging=str(build),
    )
    return 0


def _read_kernel(args: argparse.Namespace, executor: KaggleKernelExecutor) -> int:
    account = _account_for_kernel(args.account, args.kernel)
    with using_account(account):
        if args.action in {"status", "wait"}:
            if args.action == "status":
                result = executor.status(args.kernel)
            else:
                result = executor.wait(
                    args.kernel, timeout_seconds=args.timeout, poll_interval_seconds=args.poll_interval
                )
            _emit(
                kernel=args.kernel,
                account=account,
                status=result.status.value,
                raw_status=result.raw_status,
                failure_message=result.failure_message,
            )
            if args.action == "status":
                return 1 if result.status in _FAILED_STATUSES else 0
            return 0 if result.status == RunStatus.SUCCESS else 1

        fetch_files: tuple[str, ...] = ()
        if args.config:
            fetch_files = load_kernel_config(args.config).fetch_files
        elif args.files:
            fetch_files = tuple(args.files)
        fetched = executor.fetch(args.kernel, args.destination, fetch_files=fetch_files)
    missing = [path for path in fetch_files if not (args.destination / posix(path)).is_file()]
    _emit(
        kernel=args.kernel,
        account=account,
        output_returncode=fetched.command.returncode,
        log_files=[str(path) for path in fetched.log_files],
        fetched_files=[str(path) for path in fetched.fetched_files],
        missing_files=missing,
    )
    return 0 if fetched.command.returncode == 0 and fetched.log_files and not missing else 1


def _exec(args: argparse.Namespace, executor: KaggleKernelExecutor) -> int:
    arguments = list(args.kaggle_args)
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    if not arguments:
        raise ConfigurationError("exec needs Kaggle CLI arguments after --")
    if args.account == "auto":
        raise ConfigurationError("exec requires one explicit account name")
    with using_account(args.account):
        result = executor.passthrough(arguments)
    _emit(
        account=args.account,
        command=["kaggle", *arguments],
        returncode=result.returncode,
        stdout=result.stdout.strip(),
        stderr=result.stderr.strip(),
    )
    return 0 if result.returncode == 0 else 1


def _accounts(args: argparse.Namespace) -> int:
    if args.action == "list":
        _emit(directory=str(accounts_dir()), accounts=account_names())
        return 0
    if args.action == "add":
        path = add_account(args.username, args.token_file)
        _emit(account=args.username, profile=str(path), connected=True)
        return 0
    if args.account:
        raise ConfigurationError("accounts quota inspects every profile; omit --account")
    executor = _executor(args)
    rows = []
    for name in account_names():
        try:
            with using_account(name):
                rows.append({"account": name, "gpu_remaining_hours": gpu_quota_hours(executor.quota().stdout)})
        except KaggleHarnessError as exc:
            rows.append({"account": name, "error": str(exc)})
    _emit(accounts=rows)
    return 0 if rows and all("error" not in row for row in rows) else 1


def _doctor(args: argparse.Namespace, executor: KaggleKernelExecutor) -> int:
    if args.account == "auto":
        raise ConfigurationError("doctor requires one account name")
    with using_account(args.account):
        result = executor.doctor(check_auth=args.check_auth)
    _emit(ok=True, version=result.stdout.strip(), account=args.account, auth_checked=args.check_auth)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.resource == "accounts":
            return _accounts(args)
        executor = _executor(args)
        if args.resource == "doctor":
            return _doctor(args, executor)
        if args.resource == "exec":
            return _exec(args, executor)
        if args.action in {"push", "create", "update"}:
            return _push_kernel(args, executor)
        if args.action == "run":
            return _run_kernel(args, executor)
        return _read_kernel(args, executor)
    except KaggleHarnessError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
