import argparse
import subprocess
import sys

from pathlib import Path


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--csv")

    p.add_argument(

        "--out",

        default="results/synthetic"
    )

    p.add_argument(

        "--repeats",

        type=int,

        default=30
    )

    args = p.parse_args()

    base = Path(__file__).resolve().parent

    cmd = [

        sys.executable,

        str(base / "benchmark.py"),

        "--out",

        args.out,

        "--repeats",

        str(args.repeats)
    ]

    if args.csv:

        cmd += [
            "--csv",
            args.csv
        ]

    subprocess.run(
        cmd,
        check=True
    )

    subprocess.run(

        [

            sys.executable,

            str(base / "summarize.py"),

            "--out",

            args.out
        ],

        check=True
    )
