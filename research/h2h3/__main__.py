"""Run the no-training historical checks and export the four pre-specified designs."""

import argparse
from pathlib import Path

from . import assemble, design, history, outcomes


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    design.build(out / "design")
    history.run(out / "history")
    assemble.assemble(out / "panels")
    result = outcomes.run(out / "panels/retrospective.csv", out / "retrospective")
    print("Historical strict regression B-A in pp:", result["groups"]["keep"]["strict_regress"])
    print("Historical source screen:", result["source_screen"])
    print("No training or new simulator calls. Read research/h2h3/README.md before the pilot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    run(parser.parse_args().out)
