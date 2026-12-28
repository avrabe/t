#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Draft JEPA-IDS judge boundary")
    parser.add_argument("--card", required=True)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    missing = [path for path in (args.card, args.evidence) if not Path(path).is_file()]
    if missing:
        print("Missing draft judge inputs: " + ", ".join(missing), file=sys.stderr)
        return 2
    print(
        "No verdict produced: card-specific metric, acceptance, safety, and human-review logic is not implemented. "
        "Do not freeze or cite this draft judge as experimental evidence.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
