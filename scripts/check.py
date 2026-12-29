#!/usr/bin/env python3
"""Local developer checks mirroring CI: rustfmt, clippy, cargo test, ruff, and per-project pytest."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_MANIFEST = REPO_ROOT / "native" / "delayed_feedback_rust" / "Cargo.toml"
SKIP_DIRS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv", "target", "node_modules"}


def find_cargo() -> Path | None:
    """Locate cargo on PATH or in the default rustup install directory."""
    found = shutil.which("cargo")
    if found:
        return Path(found)
    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path.home() / ".cargo" / "bin" / f"cargo{suffix}"
    return candidate if candidate.is_file() else None


def build_env(cargo: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if cargo is not None:
        bin_dir = str(cargo.parent)
        parts = env.get("PATH", "").split(os.pathsep)
        if bin_dir not in parts:
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        env.setdefault("CARGO_HOME", str(cargo.parent.parent))
    env.setdefault("PYO3_PYTHON", sys.executable)
    return env


def run_step(name: str, command: list[str], env: dict[str, str]) -> bool:
    print(f"==> {name}: {' '.join(command)}", flush=True)
    proc = subprocess.run(command, cwd=REPO_ROOT, env=env)
    ok = proc.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
    return ok


def project_dirs() -> list[Path]:
    dirs: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("pyproject.toml")):
        if any(part in SKIP_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8")
        if any(line.strip() == "[project]" for line in text.splitlines()):
            dirs.append(path.parent)
    return dirs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-rust", action="store_true", help="Skip cargo fmt, clippy, and cargo test")
    args = parser.parse_args(argv)

    cargo = find_cargo()
    env = build_env(cargo)
    results: list[tuple[str, bool]] = []
    if args.skip_rust:
        print("==> Rust checks skipped (--skip-rust)")
    elif cargo is None:
        print("cargo not found on PATH or under ~/.cargo/bin; install a Rust toolchain first", file=sys.stderr)
        return 2
    else:
        manifest = NATIVE_MANIFEST.relative_to(REPO_ROOT).as_posix()
        results.append((
            "cargo fmt --check",
            run_step(
                "cargo fmt --check",
                [str(cargo), "fmt", "--manifest-path", manifest, "--check"],
                env,
            ),
        ))
        results.append((
            "cargo clippy -D warnings",
            run_step(
                "cargo clippy -D warnings",
                [
                    str(cargo), "clippy", "--manifest-path", manifest, "--all-targets",
                    "--features", "python", "--", "-D", "warnings",
                ],
                env,
            ),
        ))
        results.append((
            "cargo test",
            run_step("cargo test", [str(cargo), "test", "--manifest-path", manifest], env),
        ))

    results.append(("ruff check .", run_step("ruff check .", [sys.executable, "-m", "ruff", "check", "."], env)))
    for project in project_dirs():
        rel = project.relative_to(REPO_ROOT).as_posix()
        results.append((
            f"pytest {rel}",
            run_step(f"pytest {rel}", [sys.executable, "-m", "pytest", "-q", rel], env),
        ))

    print("\nSummary:")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [name for name, ok in results if not ok]
    if failed:
        print(f"{len(failed)} check(s) failed", file=sys.stderr)
        return 1
    print(f"All {len(results)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
