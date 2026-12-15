import argparse
import json

from pathlib import Path

import pandas as pd
import numpy as np


def verify(ref, new):

    ref = Path(ref)

    new = Path(new)

    a = json.loads(

        (ref / "environment.json").read_text()
    )

    b = json.loads(

        (new / "environment.json").read_text()
    )

    assert (

        a["data_sha256"] == b["data_sha256"]

    ), "Data hash differs"

    pd.testing.assert_frame_equal(

        pd.read_csv(
            ref / "dataset_counts.csv"
        ),

        pd.read_csv(
            new / "dataset_counts.csv"
        )
    )

    cols = [

        "f1",

        "macro_f1",

        "precision",

        "recall",

        "fpr",

        "tn",

        "fp",

        "fn",

        "tp"
    ]

    a = pd.read_csv(

        ref / "per_fold.csv"

    ).set_index(

        ["family", "model"]

    ).sort_index()

    b = pd.read_csv(

        new / "per_fold.csv"

    ).set_index(

        ["family", "model"]

    ).sort_index()

    assert a.index.equals(
        b.index
    ), "Fold/model mismatch"

    np.testing.assert_allclose(

        a[cols],

        b[cols],

        rtol=0,

        atol=1e-12
    )

    keys = [

        "family",

        "model",

        "row_id"
    ]

    pd.testing.assert_frame_equal(

        pd.read_csv(

            ref / "predictions.csv"

        ).sort_values(keys).reset_index(drop=True),

        pd.read_csv(

            new / "predictions.csv"

        ).sort_values(keys).reset_index(drop=True)
    )

    print(

        "PASS: data hash, class counts, "
        "per-fold classification metrics and "
        "predictions match. Latency/RSS are "
        "hardware-dependent and were not compared."
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(

        "--reference",

        default="results/synthetic"
    )

    p.add_argument(

        "--candidate",

        default="results/reproduction"
    )

    a = p.parse_args()

    verify(
        a.reference,
        a.candidate
    )
