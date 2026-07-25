"""Prepare Tool Hang Ours-v2.2 Stage2 config after Stage1 finishes."""
import argparse
import json
from pathlib import Path


DEFAULT_STAGE2_CONFIG = Path(
    "robomimic/exps/templates/bc-rnn-gmm-vision-ours-v22-stage2-tool-hang.json"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Point Tool Hang Ours-v2.2 Stage2 config at a completed Stage1 run."
    )
    parser.add_argument(
        "--stage1_run_dir",
        required=True,
        help="Path to a completed bc_rnn_gmm_tool_ours_v22_stage1_cache_all timestamp directory.",
    )
    parser.add_argument(
        "--output_config",
        default=str(DEFAULT_STAGE2_CONFIG),
        help="Config JSON to update or write. Defaults to the Stage2 Tool Hang template.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    stage1_run_dir = Path(args.stage1_run_dir).expanduser().resolve()
    stage1_last = stage1_run_dir / "last.pth"
    if not stage1_run_dir.is_dir():
        raise SystemExit("Stage1 run dir does not exist: {}".format(stage1_run_dir))
    if not stage1_last.is_file():
        raise SystemExit("Stage1 last checkpoint does not exist: {}".format(stage1_last))

    output_config = Path(args.output_config).expanduser()
    config = json.load(open(output_config))
    config["experiment"]["ckpt_path"] = str(stage1_last)
    output_config.write_text(json.dumps(config, indent=4) + "\n")

    print("Updated {}".format(output_config))
    print("Stage2 ckpt_path={}".format(stage1_last))


if __name__ == "__main__":
    main()
