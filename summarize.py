import argparse

from pathlib import Path

import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def summarize(out):

    out = Path(out)

    f = pd.read_csv(
        out / "per_fold.csv"
    )

    t = pd.read_csv(
        out / "timing_raw.csv"
    )

    cols = [

        "f1",
        "macro_f1",
        "precision",
        "recall",
        "fpr",
        "weight_bytes",
        "head_bytes",
        "serialized_bytes",
        "rss_baseline_bytes",
        "rss_sampled_peak_bytes",
        "python_heap_peak_bytes"
    ]

    s = f.groupby("model")[cols].mean()

    med = t.groupby(
        ["family", "model"]
    )[
        [
            "preprocess_ms",
            "graph_ms",
            "propagation_ms",
            "head_ms",
            "total_ms"
        ]
    ].median()

    s = s.join(
        med.groupby("model").mean()
    )

    s.to_csv(
        out / "summary.csv"
    )

    tm = t.groupby(
        ["family", "model"]
    ).total_ms.agg(

        median="median",

        q1=lambda x: x.quantile(.25),

        q3=lambda x: x.quantile(.75),

        p95=lambda x: x.quantile(.95)
    )

    tm.to_csv(
        out / "latency_by_fold.csv"
    )

    wide = f.pivot(

        index="family",

        columns="model",

        values="f1"
    )

    latency = med.total_ms.unstack()

    delta = pd.DataFrame({

        "f1_gain": (
            wide["Graph-FP32"]
            - wide["Flat-LR"]
        ),

        "f1_drop": (
            wide["Graph-FP32"]
            - wide["Graph-INT8"]
        ),

        "total_latency_ratio": (
            latency["Graph-INT8"]
            / latency["Graph-FP32"]
        )
    })

    delta.to_csv(
        out / "paired_effects.csv"
    )

    fp = s.loc["Graph-FP32"]

    q = s.loc["Graph-INT8"]

    flat = s.loc["Flat-LR"]

    guards = [

        (
            "End-to-end latency reduction",
            1 - q.total_ms / fp.total_ms,
            .30,
            ">=",
            "descriptive"
        ),

        (
            "Raw weight reduction",
            1 - q.weight_bytes / fp.weight_bytes,
            .40,
            ">=",
            "weights only"
        ),

        (
            "Full head payload reduction",
            1 - q.head_bytes / fp.head_bytes,
            .40,
            ">=",
            "includes scales and bias"
        ),

        (
            "INT8 precision",
            q.precision,
            .92,
            ">=",
            "descriptive"
        ),

        (
            "Attack-class F1 drop",
            fp.f1 - q.f1,
            .02,
            "<=",
            "descriptive"
        ),

        (
            "Graph F1 gain",
            fp.f1 - flat.f1,
            .15,
            ">=",
            "descriptive"
        ),

        (
            "FPR change",
            fp.fpr - flat.fpr,
            0,
            "<=",
            "descriptive"
        )
    ]

    pd.DataFrame([

        {

            "criterion": n,

            "observed": v,

            "threshold": b,

            "operator": o,

            "meets_numeric_target": bool(
                v >= b if o == ">=" else v <= b
            ),

            "scope": scope
        }

        for n, v, b, o, scope in guards

    ]).to_csv(

        out / "guardrails.csv",

        index=False
    )

    (out / "statistics_note.txt").write_text(

        "Descriptive paired fold effects only. "
        "LOAO training sets overlap and benign test "
        "rows are reused. Timing repeats are not "
        "independent attack families. No confirmatory "
        "p-value is claimed. Synthetic scenarios do "
        "not establish real-world detection.\n"
    )

    order = [

        "Flat-LR",

        "Random Forest",

        "Graph-1hop",

        "Graph-FP32",

        "Graph-INT8"
    ]

    s = s.reindex(order)

    # Figure 1: F1-score

    fig, ax = plt.subplots(
        figsize=(6.4, 3.0)
    )

    ax.bar(
        range(len(s)),
        s.f1
    )

    ax.set_xticks(
        range(len(s)),
        ["Flat-LR", "RF", "1-hop", "FP32", "INT8"]
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Mean attack-class F1"
    )

    fig.tight_layout()

    fig.savefig(
        out / "f1.png",
        dpi=240
    )

    fig.savefig(
        out / "f1.pdf"
    )

    plt.close(fig)

    # Figure 2: Latency

    fig, ax = plt.subplots(
        figsize=(6.4, 3.0)
    )

    bottom = np.zeros(len(s))

    stages = [

        ("preprocess_ms", "Scaling"),

        ("graph_ms", "Graph"),

        ("propagation_ms", "Propagation"),

        ("head_ms", "Head")
    ]

    for key, label in stages:

        a = s[key].to_numpy()

        ax.bar(

            range(len(s)),

            a,

            bottom=bottom,

            label=label
        )

        bottom += a

    ax.set_xticks(

        range(len(s)),

        ["Flat-LR", "RF", "1-hop", "FP32", "INT8"]
    )

    ax.set_ylabel(
        "Mean fold-median stage time (ms)"
    )

    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        out / "latency.png",
        dpi=240
    )

    fig.savefig(
        out / "latency.pdf"
    )

    plt.close(fig)

    print(
        s[
            [
                "f1",
                "macro_f1",
                "precision",
                "recall",
                "fpr",
                "head_ms",
                "total_ms",
                "head_bytes",
                "serialized_bytes"
            ]
        ].round(4).to_string()
    )

    print(
        delta.round(4).to_string()
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--out",
        default="results/synthetic"
    )

    summarize(
        p.parse_args().out
    )
