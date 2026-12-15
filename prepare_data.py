import argparse
import glob
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd


COLS = [
    "stime",
    "saddr",
    "daddr",
    "dur",
    "pkts",
    "bytes",
    "rate",
    "attack",
    "category",
    "subcategory"
]


def prepare(paths, output, cap=2000, seed=42):

    rng = np.random.default_rng(seed)

    pools = {}
    counts = {}
    sources = []

    for path in sorted(set(paths)):

        h = hashlib.sha256()

        with open(path, "rb") as f:

            for b in iter(
                lambda: f.read(1024 * 1024),
                b""
            ):
                h.update(b)

        sources.append({
            "name": Path(path).name,
            "sha256": h.hexdigest()
        })

        for df in pd.read_csv(
            path,
            usecols=COLS,
            chunksize=100000
        ):

            df = df.dropna(
                subset=COLS
            ).copy()

            for c in [
                "stime",
                "dur",
                "pkts",
                "bytes",
                "rate",
                "attack"
            ]:

                df[c] = pd.to_numeric(
                    df[c],
                    errors="coerce"
                )

            df = (
                df.replace(
                    [np.inf, -np.inf],
                    np.nan
                )
                .dropna(subset=COLS)
            )

            df = df[
                df.attack.isin([0, 1])
                & (
                    df[
                        ["dur", "pkts", "bytes", "rate"]
                    ] >= 0
                ).all(axis=1)
            ].copy()

            df["family"] = np.where(

                df.attack.eq(0),

                "benign",

                df.category.astype(str)
                .str.strip()
                .str.lower()

                + "/"

                + df.subcategory.astype(str)
                .str.strip()
                .str.lower()
            )

            df["priority"] = rng.random(len(df))

            for family, g in df.groupby("family"):

                counts[family] = (
                    counts.get(family, 0) + len(g)
                )

                pools[family] = pd.concat(
                    [
                        pools.get(family, g.iloc[:0]),
                        g
                    ],
                    ignore_index=True
                ).nsmallest(cap, "priority")

    if "benign" not in pools or len(pools) < 3:

        raise ValueError(
            "Need benign and at least two attack subtypes"
        )

    df = pd.concat(
        pools.values(),
        ignore_index=True
    ).drop(
        columns=[
            "priority",
            "category",
            "subcategory"
        ]
    ).drop_duplicates()

    df = df.rename(columns={

        "stime": "timestamp",

        "saddr": "src_ip",

        "daddr": "dst_ip",

        "dur": "duration",

        "attack": "label"
    })

    df = df.sort_values(
        "timestamp",
        kind="stable"
    ).reset_index(drop=True)

    endpoints = pd.unique(
        pd.concat(
            [df.src_ip, df.dst_ip],
            ignore_index=True
        )
    )

    mapping = {
        v: f"host_{i}"
        for i, v in enumerate(endpoints)
    }

    df["src_ip"] = df.src_ip.map(mapping)

    df["dst_ip"] = df.dst_ip.map(mapping)

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output, index=False)

    metadata = {

        "source": (
            "BoT-IoT official CSVs (user supplied)"
        ),

        "files": sources,

        "seed": seed,

        "cap_per_subtype": cap,

        "valid_input_rows": counts,

        "output_counts": (
            df.family.value_counts().to_dict()
        ),

        "sampling": (
            "uniform random priority per subtype; "
            "duplicate sampled rows removed; "
            "timestamps sorted"
        )
    }

    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(
        df.family.value_counts().to_string()
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--input",
        nargs="+",
        required=True
    )

    p.add_argument(
        "--output",
        default="data/bot_iot.csv"
    )

    p.add_argument(
        "--cap",
        type=int,
        default=2000
    )

    args = p.parse_args()

    paths = [

        x

        for pattern in args.input

        for x in glob.glob(pattern)
    ]

    assert paths, "No input CSV files found"

    prepare(
        paths,
        args.output,
        args.cap
    )
