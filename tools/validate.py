"""Validate a submission bundle the way the hackathon portal does (and more).

    python tools/validate.py                             # src/dme_simulator/agents/JackpotsAgent
    python tools/validate.py --bundle opponents/StrategistAgent

Checks, in order:
 1. file rules: <=64 files, <=20 MiB contents, allowed extensions, path syntax,
    no hidden files / links, exactly one agent.py (caches are excluded);
 2. every .py is UTF-8 and compiles; imports are stdlib / numpy / dme_simulator
    / relative only;
 3. builds the upload ZIP (outputs/submission/<name>.zip, <=20 MiB) and
    re-extracts it, then from the *extracted* copy:
 4. loads exactly one concrete BaseAgent subclass, constructs it with no args;
 5. portal smoke test: 3 default-scenario turns with the built-in agents -
    no exceptions, invalid decisions, timeouts or internal fallbacks;
 6. full default + scaled_market runs in a single process: decision latency
    (mean / p99 / max) against the 100 ms deadline.
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import statistics
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT  # this repo is the simulator
BUILTIN = SIM / "src" / "dme_simulator" / "agents" / "builtin_bundles"

ALLOWED_EXT = {
    ".py", ".bin", ".pt", ".pth", ".pkl", ".pickle", ".joblib", ".onnx",
    ".safetensors", ".npy", ".npz", ".h5", ".hdf5",
}
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_. \-]*$")
MAX_FILES = 64
MAX_BYTES = 20 * 1024 * 1024
ALLOWED_IMPORT_ROOTS = {"numpy", "dme_simulator"}

failures: list[str] = []
warnings: list[str] = []


def check(condition: bool, message: str) -> bool:
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)
    return condition


def collect_files(bundle: Path) -> list[Path]:
    files = []
    for path in sorted(bundle.rglob("*")):
        rel = path.relative_to(bundle)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        if path.is_dir():
            continue
        files.append(path)
    return files


def step_file_rules(bundle: Path) -> list[Path]:
    print("\n[1] file rules")
    files = collect_files(bundle)
    total = sum(path.stat().st_size for path in files)
    check(len(files) <= MAX_FILES, f"{len(files)} files (max {MAX_FILES})")
    check(total <= MAX_BYTES, f"{total} bytes of contents (max {MAX_BYTES})")
    agent_files = [p for p in files if p.name == "agent.py"]
    check(len(agent_files) == 1 and agent_files[0].parent == bundle, "exactly one agent.py, at bundle root")
    for path in files:
        rel = path.relative_to(bundle)
        rel_text = rel.as_posix()
        ok = True
        ok &= check(path.suffix in ALLOWED_EXT, f"{rel_text}: allowed extension") if path.suffix not in ALLOWED_EXT else True
        for part in (bundle.name, *rel.parts):
            if not NAME_RE.match(part):
                ok &= check(False, f"{rel_text}: invalid name component {part!r}")
        if len(rel_text) > 240:
            ok &= check(False, f"{rel_text}: path longer than 240 chars")
        if path.is_symlink():
            ok &= check(False, f"{rel_text}: links are rejected")
        if ok:
            print(f"  ok    {rel_text} ({path.stat().st_size} B)")
    return files


def step_compile(files: list[Path], bundle: Path) -> None:
    print("\n[2] compile + imports")
    stdlib = set(sys.stdlib_module_names)
    for path in files:
        if path.suffix != ".py":
            continue
        rel = path.relative_to(bundle).as_posix()
        try:
            source = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            check(False, f"{rel}: not valid UTF-8")
            continue
        try:
            tree = ast.parse(source, filename=rel)
            compile(source, rel, "exec")
        except SyntaxError as error:
            check(False, f"{rel}: does not compile ({error})")
            continue
        check(True, f"{rel}: UTF-8 + compiles")
        for node in ast.walk(tree):
            roots = []
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            for root in roots:
                if root not in stdlib and root not in ALLOWED_IMPORT_ROOTS:
                    check(False, f"{rel}: imports {root!r} (not stdlib/numpy/dme_simulator)")
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open":
                warnings.append(f"{rel}: calls open() - make sure it only reads bundled files")


def step_zip(files: list[Path], bundle: Path) -> Path:
    print("\n[3] build + re-extract upload ZIP")
    out_dir = ROOT / "outputs" / "submission"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{bundle.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, (Path(bundle.name) / path.relative_to(bundle)).as_posix())
    size = zip_path.stat().st_size
    check(size <= MAX_BYTES, f"{zip_path.relative_to(ROOT)}: {size} bytes (max {MAX_BYTES})")
    extract_root = ROOT / "outputs" / "validate_extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        check(len(names) == len(set(names)), "no duplicate ZIP entries")
        check(all(not n.startswith(("/", "\\")) and ".." not in Path(n).parts for n in names), "no unsafe ZIP paths")
        archive.extractall(extract_root)
    extracted = extract_root / bundle.name
    check((extracted / "agent.py").is_file(), "extracted bundle has agent.py")
    return extracted


def _monitor(agent, timeout_ms: float):
    from dme_simulator.agents import BaseAgent
    from dme_simulator.runner import _validate_decision

    class Monitor(BaseAgent):
        def __init__(self):
            self.inner = agent
            self.times: list[float] = []
            self.problems: list[str] = []

        def decide(self, state, goods_config):
            started = perf_counter()
            try:
                decision = self.inner.decide(state, goods_config)
            except Exception as error:
                self.problems.append(f"turn {state.turn}: exception {error!r}")
                raise
            finally:
                self.times.append((perf_counter() - started) * 1000.0)
            try:
                _validate_decision(decision, state, goods_config)
            except Exception as error:
                self.problems.append(f"turn {state.turn}: invalid decision {error!r}")
            if self.times[-1] >= timeout_ms:
                self.problems.append(f"turn {state.turn}: {self.times[-1]:.1f} ms >= {timeout_ms} ms deadline")
            return decision

    return Monitor()


def _run(agent_class, config_name: str, turns: int | None, seed: int | None):
    from dme_simulator.agents.loader import load_agent_bundle_class
    from dme_simulator.config import load_config
    from dme_simulator.runner import run_simulation

    config = load_config(SIM / "config" / config_name)
    config = replace(config, output=replace(config.output, render_plots=False, dashboard="none"))
    ours = _monitor(agent_class(), config.agents.decide_timeout_ms)
    agents = {"Submission": ours}
    for name in ("DummyAgent", "PatientAgent", "PriceWarAgent"):
        agents[name] = load_agent_bundle_class(BUILTIN / name)()
    simulator = run_simulation(config, agents, seed_override=seed, turns_override=turns, quiet=True)
    return ours, simulator


def step_load(extracted: Path):
    print("\n[4] load + construct (from the extracted ZIP)")
    from dme_simulator.agents.loader import load_agent_bundle_class

    try:
        agent_class = load_agent_bundle_class(extracted)
    except Exception as error:
        check(False, f"bundle loads: {error!r}")
        return None
    check(True, f"bundle loads: class {agent_class.__name__}")
    try:
        agent_class()
        check(True, "constructs with no arguments")
    except Exception as error:
        check(False, f"constructs with no arguments: {error!r}")
        return None
    return agent_class


def step_smoke(agent_class) -> None:
    print("\n[5] portal smoke test: 3 default-scenario turns")
    started = perf_counter()
    ours, simulator = _run(agent_class, "default.yaml", turns=3, seed=None)
    wall = perf_counter() - started
    inner = ours.inner
    check(not ours.problems, "no exceptions / invalid decisions / timeouts" + (f": {ours.problems}" if ours.problems else ""))
    check(getattr(inner, "error_count", 0) == 0, f"no internal fallbacks ({getattr(inner, 'error_count', 0)})")
    check(len(ours.times) == 3, f"3 decisions made ({len(ours.times)})")
    check(wall < 10.0, f"wall clock {wall:.2f}s (portal limit 10s, includes the simulator)")


def step_latency(agent_class) -> None:
    print("\n[6] full runs: latency + health")
    for config_name, seed in (("default.yaml", None), ("scaled_market.yaml", None), ("default.yaml", 7)):
        ours, simulator = _run(agent_class, config_name, turns=None, seed=seed)
        times = sorted(ours.times)
        p99 = times[min(len(times) - 1, int(0.99 * len(times)))]
        capitals = {team: round(state.capital) for team, state in simulator.teams_state.items()}
        print(f"  {config_name} seed={seed}: mean {statistics.mean(times):.2f} ms, p99 {p99:.2f} ms, "
              f"max {times[-1]:.2f} ms | final cash {capitals}")
        check(not ours.problems, f"{config_name}: no problems" + (f": {ours.problems[:3]}" if ours.problems else ""))
        check(getattr(ours.inner, "error_count", 0) == 0, f"{config_name}: no internal fallbacks"
              + (f"\n{ours.inner.last_error}" if getattr(ours.inner, "error_count", 0) else ""))
        check(times[-1] < 50.0, f"{config_name}: max decision {times[-1]:.1f} ms < 50 ms safety margin")
        best_other = max(v for k, v in capitals.items() if k != "Submission")
        check(capitals["Submission"] > best_other, f"{config_name}: beats the built-in agents")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default=str(ROOT / "src" / "dme_simulator" / "agents" / "JackpotsAgent"))
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve()
    print(f"Validating bundle {bundle}")
    files = step_file_rules(bundle)
    step_compile(files, bundle)
    extracted = step_zip(files, bundle)
    agent_class = step_load(extracted)
    if agent_class is not None:
        step_smoke(agent_class)
        step_latency(agent_class)
    for warning in warnings:
        print(f"  WARN  {warning}")
    print("\n" + ("PASS - bundle ready to upload: outputs/submission/" + bundle.name + ".zip"
                  if not failures else f"FAIL - {len(failures)} check(s) failed"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
