"""Summarize Tool Hang Scheme A robustness evaluation JSON files."""
import argparse
import json
from pathlib import Path


METHODS = [
    ("clean_bc", "Clean BC", "selected clean checkpoint"),
    ("vdr", "VDR", "visual domain randomization baseline"),
    ("ours_v22", "Ours-v2.2", "sequence-consistent two-stage robust training"),
]
CORRUPTIONS = ["clean", "color", "noise", "occlusion"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a markdown Tool Hang robustness table from run_robustness_eval JSON outputs."
    )
    parser.add_argument(
        "--result_dir",
        default="robustness_results/tool_hang_main_eval_20260707",
        help="Directory containing files named {method}_{corruption}_50.json.",
    )
    parser.add_argument(
        "--output_markdown",
        default=None,
        help="Optional path to write the markdown table.",
    )
    return parser.parse_args()


def read_success(path):
    if not path.is_file():
        return None
    data = json.load(open(path))
    return float(data["average_stats"]["Success_Rate"])


def fmt(value):
    if value is None:
        return "TBD"
    return "{:.3f}".format(value).rstrip("0").rstrip(".")


def build_table(result_dir):
    rows = []
    for method_key, label, note in METHODS:
        scores = {}
        for corruption in CORRUPTIONS:
            path = result_dir / "{}_{}_50.json".format(method_key, corruption)
            scores[corruption] = read_success(path)
        corruption_scores = [scores[name] for name in ["color", "noise", "occlusion"]]
        if all(value is not None for value in corruption_scores):
            avg_corruption = sum(corruption_scores) / len(corruption_scores)
            worst_corruption = min(corruption_scores)
        else:
            avg_corruption = None
            worst_corruption = None
        rows.append((label, scores, avg_corruption, worst_corruption, note))

    lines = [
        "| Method | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, scores, avg_corruption, worst_corruption, note in rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                label,
                fmt(scores["clean"]),
                fmt(scores["color"]),
                fmt(scores["noise"]),
                fmt(scores["occlusion"]),
                fmt(avg_corruption),
                fmt(worst_corruption),
                note,
            )
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    result_dir = Path(args.result_dir).expanduser()
    table = build_table(result_dir)
    print(table)
    if args.output_markdown is not None:
        output_path = Path(args.output_markdown).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table)
        print("Wrote {}".format(output_path))


if __name__ == "__main__":
    main()
