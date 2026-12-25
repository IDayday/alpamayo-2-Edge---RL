"""Generate the stage 1.5 replay and probe lists. Never launches training."""

import argparse
from pathlib import Path

from .plan import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
