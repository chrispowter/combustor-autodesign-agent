"""Command-line entry point for the bundled synthetic workflow."""

import argparse
import json
from pathlib import Path

from .demo import run_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic AutoDesign workflow")
    parser.add_argument("--runtime", type=Path, default=Path("outputs/github-demo"))
    parser.add_argument("--resume", action="store_true", help="Resume the demo in this directory")
    options = parser.parse_args()

    result = run_demo(options.runtime, "github-demo", resume=options.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
