"""Prepare a local DriveZero checkout without modifying or vendoring it."""

import argparse
import shutil
import subprocess
from pathlib import Path

REVISION = "73f4cd3bdc2afe3ea042b3dd276b025cdc5d83f4"


def prepare(checkout, out):
    checkout = checkout.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"Use the pinned DriveZero revision {REVISION}")
    if out.exists() or out.resolve().is_relative_to(checkout):
        raise ValueError("Use a new output outside the upstream checkout")
    source = checkout / "DriveRL"
    feature_map = source / "nuplan-devkit/nuplan/planning/script/driverl_runtime_map_features.py"
    builder = source / "src/driverl/nuplan/feature_builder.py"
    original = builder.read_text()
    hook = "        if initialization is None:\n            arrays = _empty_map_arrays("
    module = "from nuplan.planning.script.driverl_runtime_map_features import"
    if original.count(hook) != 1 or module not in original or not feature_map.is_file():
        raise ValueError("Unexpected DriveRL source layout")
    for step in (2400, 3800):
        checkpoint = source / f"release/checkpoints/checkpoint_{step}.pt"
        if checkpoint.stat().st_size < 1024:
            raise ValueError("DriveRL weights were not materialized")
    out.mkdir(parents=True)
    for folder in ("src", "release"):
        shutil.copytree(
            source / folder, out / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    shutil.copyfile(feature_map, out / "src/driverl_runtime_map_features.py")
    patched = original.replace(module, "from driverl_runtime_map_features import").replace(
        hook,
        '        if hasattr(current_input, "navsafe_map"):\n'
        "            arrays, route_points = current_input.navsafe_map\n"
        "        elif initialization is None:\n            arrays = _empty_map_arrays(",
    )
    (out / "src/driverl/nuplan/feature_builder.py").write_text(patched)
    (out / "REVISION").write_text(REVISION + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.checkout, args.output)


if __name__ == "__main__":
    main()
