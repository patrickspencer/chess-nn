# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the AsciiDoc summary of built datasets for the docs, from their manifests.

uv run python -m dataprep report small-v1 human-v1 > docs/data-small-v1.adoc
"""

from chessnn.core.paths import data_dir
from chessnn.data import manifest as M


def _fmt(n) -> str:
    return f"{n:,}"


def report(dataset: str, testset: str | None) -> str:
    parts = [("datasets", dataset)] + ([("testsets", testset)] if testset else [])
    manifests = {name: M.read_manifest(data_dir() / sub / name) for sub, name in parts}
    splits = []  # (label, split summary)
    for name, m in manifests.items():
        order = {"train": 0, "val": 1, "test": 2}
        for split, s in sorted(m["splits"].items(), key=lambda kv: order.get(kv[0], 9)):
            splits.append((f"{name} {split}", s, m))
    out = [f"==== What `{dataset}` contains", ""]
    out.append(
        "Generated from the manifests by `python -m dataprep report`; "
        "counts are games (positions in the last rows)."
    )
    out.append("")
    labels = [lbl for lbl, _, _ in splits]
    out.append(f'[cols="2,{",".join("1" for _ in labels)}"]')
    out.append("|===")
    out.append("| Average rating | " + " | ".join(labels))
    out.append("")
    buckets = sorted(
        {int(b) for _, s, _ in splits for b in s["games_per_avg_rating_bucket"]},
    )
    for b in buckets:
        row = [_fmt(s["games_per_avg_rating_bucket"].get(str(b), 0)) for _, s, _ in splits]
        out.append(f"| {b}-{b + 99} | " + " | ".join(row))
    out.append("")
    out.append("| *Games* | " + " | ".join(f"*{_fmt(s['games'])}*" for _, s, _ in splits))
    for tc in ("blitz", "rapid"):
        cells = [_fmt(s["games_per_time_control"].get(tc, 0)) for _, s, _ in splits]
        out.append(f"| {tc.capitalize()} games | " + " | ".join(cells))
    out.append(
        "| Games with evaluations | " + " | ".join(_fmt(s["games_with_eval"]) for _, s, _ in splits)
    )
    out.append("| *Positions* | " + " | ".join(f"*{_fmt(s['positions'])}*" for _, s, _ in splits))
    out.append(
        "| Positions flagged low clock | "
        + " | ".join(_fmt(s["positions_flagged_low_clock"]) for _, s, _ in splits)
    )
    out.append("|===")
    out.append("")
    out.append("Sources and build:")
    out.append("")
    for name, m in manifests.items():
        months = []
        compressed = 0
        seen = kept = 0
        for split, infos in m["sources"].items():
            for info in infos:
                months.append(f"{info['month']} ({split})")
                compressed += info.get("source", {}).get("compressed_bytes", 0)
                seen += info["prefilter"]["seen"]
                kept += info["prefilter"]["kept"]
        out.append(
            f"* `{name}`: {', '.join(months)}; {compressed / 1e9:.2f} GB read; "
            f"{_fmt(seen)} games seen, {_fmt(kept)} passed the filters before balancing; "
            f"built in {m['build_seconds'] / 60:.0f} min at commit `{m['code']['commit'][:7]}`."
        )
    return "\n".join(out) + "\n"
