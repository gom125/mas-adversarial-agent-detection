"""Prepare Python dependencies, validate inputs, rerun and export figures."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.request import urlopen
import venv


ROOT = Path(__file__).resolve().parent
DATASET_URL = "https://raw.githubusercontent.com/XG-Guard/XG-Guard/main/"
TRAIN = "MA_CSQA_local_train_dataset.json"
DEVELOPMENT = "MA_CSQA_local_test_dataset.json"
TOLERANCE = 1e-6


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch_data(name, expected, explicit, offline):
    data_directory = explicit if explicit is not None else ROOT / "data"
    destination = data_directory / name
    if destination.is_file():
        digest = sha256(destination)
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {destination}: {digest}. Expected {expected}.")
        return destination
    if explicit is not None or offline:
        raise FileNotFoundError(f"Missing checksum-verified data: {destination}")
    data_directory.mkdir(exist_ok=True)
    print(f"Downloading public dataset {name}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=data_directory, delete=False) as handle:
            temporary = Path(handle.name)
            with urlopen(DATASET_URL + name, timeout=45) as source:
                shutil.copyfileobj(source, handle)
        if sha256(temporary) != expected:
            raise ValueError(f"The current upstream version of {name} differs from the reference SHA-256.")
        temporary.replace(destination)
    except (URLError, OSError) as error:
        raise RuntimeError(f"Could not download {DATASET_URL + name}. Place the author JSON in {data_directory}.") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def package_versions_match(required):
    try:
        return all(importlib.metadata.version(name) == version for name, version in required.items())
    except importlib.metadata.PackageNotFoundError:
        return False


def environment_python(offline):
    required = dict(line.split("==", 1) for line in (ROOT / "requirements.txt").read_text().splitlines() if line)
    inherited = package_versions_match(required)
    target = ROOT / (".venv-local" if inherited else ".venv")
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if offline and not inherited and not python.exists():
        raise RuntimeError("Offline mode requires an existing environment with the pinned packages.")
    if not python.exists():
        venv.EnvBuilder(system_site_packages=inherited, with_pip=not inherited).create(target)
    probe = (
        "import importlib.metadata as m, json, sys\n"
        "required = json.loads(sys.argv[1])\n"
        "installed = {d.metadata['Name'].lower(): d.version for d in m.distributions()}\n"
        "sys.exit(0 if all(installed.get(n.lower()) == v for n,v in required.items()) else 1)"
    )
    if subprocess.run([str(python), "-c", probe, json.dumps(required)]).returncode:
        if offline or inherited:
            raise RuntimeError(f"Pinned package versions are unavailable in {target}.")
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
        subprocess.run([str(python), "-c", probe, json.dumps(required)], check=True)
    return python


def reproduction_check(reference, result):
    gates = ("four_round_source", "one_round_development_audit_only", "epochs")
    same_inputs = all(reference[key] == result[key] for key in gates)
    same_splits = ([item["splits"] for item in reference["runs"]] ==
                   [item["splits"] for item in result["runs"]])
    differences = {name: {metric: abs(result["mean"][name][metric] - value)
                          for metric, value in values.items()}
                   for name, values in reference["mean"].items()}
    maximum = max(value for values in differences.values() for value in values.values())
    return {"match": same_inputs and same_splits and maximum <= TOLERANCE,
            "same_dataset_and_epochs": same_inputs, "same_question_splits": same_splits,
            "absolute_metric_tolerance": TOLERANCE, "max_absolute_metric_difference": maximum,
            "absolute_metric_differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Folder containing both original author JSON files")
    parser.add_argument("--offline", action="store_true", help="Use local data and packages without downloads")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        parser.error("Use Python 3.11-3.14. The reference run used Python 3.12.")
    reference = json.loads((ROOT / "reference_results.json").read_text(encoding="utf-8"))
    run_directory = ROOT / "results"
    run_directory.mkdir(exist_ok=True)
    result_path = run_directory / "mas_xg_results.json"
    train = fetch_data(TRAIN, reference["four_round_source"]["sha256"], args.data_dir, args.offline)
    development = fetch_data(DEVELOPMENT, reference["one_round_development_audit_only"]["sha256"],
                             args.data_dir, args.offline)
    print(f"Dataset (4 rounds): {train.resolve()}", file=sys.stderr, flush=True)
    print(f"Dataset (1 round, audit only): {development.resolve()}", file=sys.stderr, flush=True)
    python = environment_python(args.offline)
    runtime_env = dict(os.environ, OPENBLAS_NUM_THREADS="2")
    subprocess.run([str(python), str(ROOT / "mas_xg_benchmark.py"), "--train-json", str(train),
                    "--development-json", str(development), "--epochs", str(reference["epochs"]), "--seeds",
                    *[str(row["seed"]) for row in reference["runs"]], "--output", str(result_path)],
                   check=True, env=runtime_env)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    check = reproduction_check(reference, result)
    (run_directory / "reproduction_check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    subprocess.run([str(python), str(ROOT / "plot_results.py"), str(result_path)], check=True, env=runtime_env)
    print(f"Reference match: {check['match']}; max metric difference: {check['max_absolute_metric_difference']:.6g}")
    print(f"Outputs: {run_directory}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Experiment stopped: {error}")
