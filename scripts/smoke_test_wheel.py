from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print(f"$ {' '.join(command)}")
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def _find_wheel(wheel_dir: Path) -> Path:
    wheels = sorted(wheel_dir.resolve().glob("edh_rules_coach-*.whl"))
    if len(wheels) != 1:
        names = ", ".join(wheel.name for wheel in wheels) or "none"
        raise SystemExit(
            f"Expected exactly one edh-rules-coach wheel in {wheel_dir}; found: {names}"
        )
    return wheels[0]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Install a built wheel in an isolated environment and smoke-test it."
    )
    parser.add_argument("--wheel-dir", default="dist")
    parser.add_argument("--fixture", default="data/sample_state.json")
    args = parser.parse_args(argv)

    wheel = _find_wheel(Path(args.wheel_dir))
    fixture = Path(args.fixture).resolve()
    if not fixture.is_file():
        raise SystemExit(f"Tracked fixture does not exist: {fixture}")

    with tempfile.TemporaryDirectory(prefix="edh-wheel-smoke-") as temporary:
        temporary_path = Path(temporary)
        environment_dir = temporary_path / "venv"
        outside_checkout = temporary_path / "outside-checkout"
        outside_checkout.mkdir()
        venv.EnvBuilder(with_pip=True).create(environment_dir)

        scripts_dir = environment_dir / ("Scripts" if os.name == "nt" else "bin")
        python = scripts_dir / ("python.exe" if os.name == "nt" else "python")
        entrypoint = scripts_dir / ("edh-coach.exe" if os.name == "nt" else "edh-coach")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PYTHONUTF8"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"

        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                str(wheel),
            ],
            cwd=outside_checkout,
            env=environment,
        )
        _run([str(entrypoint), "--help"], cwd=outside_checkout, env=environment)
        _run(
            [
                str(entrypoint),
                "validate-state",
                "--state",
                str(fixture),
                "--json",
            ],
            cwd=outside_checkout,
            env=environment,
        )
        _run(
            [
                str(entrypoint),
                "recommend",
                "--state",
                str(fixture),
                "--generate-actions",
                "--top-k",
                "1",
            ],
            cwd=outside_checkout,
            env=environment,
        )

    print("Wheel smoke test passed from outside the source checkout.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
