"""
Generate qualitative visualizations for robustness experiments.

Outputs:
  1. A Lift / Can / Square x clean / color / noise / occlusion perturbation grid.
  2. Square occlusion failure-case videos and frame strips where VDR fails and
     Ours-v2.2 succeeds after validating the rerun result.

The videos contain policy-facing RGB observations only, concatenating the
configured image keys horizontally. Simulator state, dynamics, controller, and
proprioception are not modified by this script.
"""
import argparse
import csv
import json
import os
from copy import deepcopy

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
from robomimic.scripts.run_robustness_eval import (
    VisualCorruptor,
    apply_perturbation_profile,
    make_video_frame,
)


CONDITIONS = ("clean", "color", "noise", "occlusion")
DEFAULT_IMAGE_NAMES = ("agentview_image", "robot0_eye_in_hand_image")

TASKS = {
    "lift": {
        "agent": "bc_trained_models/bc_lift_clean/20260603153734/last.pth",
        "profile": "lift",
        "horizon": 400,
    },
    "can": {
        "agent": "bc_trained_models/bc_rnn_gmm_can_clean333/20260604201312/models/model_epoch_50_image_v15_success_0.82.pth",
        "profile": "can",
        "horizon": 400,
    },
    "square": {
        "agent": "bc_trained_models/bc_rnn_gmm_square_clean333/20260604201339/last.pth",
        "profile": "square",
        "horizon": 400,
    },
}

FAILURE_CASE = {
    "task": "square",
    "corruption": "occlusion",
    "profile": "square",
    "horizon": 400,
    "vdr_agent": "bc_trained_models/bc_rnn_gmm_square_vdr/20260702121135/last.pth",
    "ours_agent": "bc_trained_models/bc_rnn_gmm_square_ours_v22_stage2/20260703155132/last.pth",
    "vdr_results": "robustness_results/vdr_eval_rerun_20260703/square/occlusion.json",
    "ours_results": "robustness_results/ours_v22_eval_20260703/square/occlusion.json",
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=str, default="qualitative_visuals_20260704")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--corruption_seed", type=int, default=1000)
    parser.add_argument("--video_skip", type=int, default=5)
    parser.add_argument("--example_rollouts", type=int, default=3)
    parser.add_argument("--num_failure_cases", type=int, default=3)
    parser.add_argument(
        "--failure_scan_rollouts",
        type=int,
        default=25,
        help="number of Square occlusion rollouts to save and scan for VDR-fail / Ours-success cases",
    )
    parser.add_argument(
        "--failure_cases",
        type=int,
        nargs="*",
        default=None,
        help="optional 1-indexed rollout indices to scan instead of 1..failure_scan_rollouts",
    )
    parser.add_argument("--skip_examples", action="store_true")
    parser.add_argument("--skip_failures", action="store_true")
    parser.add_argument("--image_names", type=str, nargs="+", default=list(DEFAULT_IMAGE_NAMES))
    return parser


def main(args):
    repo_root = os.getcwd()
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    manifest = []
    if not args.skip_examples:
        manifest.extend(generate_perturbation_examples(args, repo_root, output_dir))
    if not args.skip_failures:
        manifest.extend(generate_failure_cases(args, repo_root, output_dir))

    write_manifest(output_dir, manifest)
    print("Wrote qualitative outputs to {}".format(output_dir))


def generate_perturbation_examples(args, repo_root, output_dir):
    manifest = []
    selected = {}

    for task_name, task in TASKS.items():
        task_selected = {}
        clean_refs = []
        for condition in CONDITIONS:
            video_paths = {
                rollout_index: os.path.join(
                    output_dir,
                    "raw_videos",
                    "perturbation_examples",
                    task_name,
                    "{}_candidate{:03d}.mp4".format(condition, rollout_index),
                )
                for rollout_index in range(1, args.example_rollouts + 1)
            }
            results = render_selected_rollouts(
                agent=os.path.join(repo_root, task["agent"]),
                corruption=condition,
                profile=task["profile"],
                horizon=task["horizon"],
                seed=args.seed,
                corruption_seed=args.corruption_seed,
                image_names=args.image_names,
                selected_video_paths=video_paths,
                video_skip=args.video_skip,
            )
            for rollout_index, video_path in video_paths.items():
                manifest.append(
                    manifest_row(
                        kind="perturbation_example",
                        task=task_name,
                        method="clean_bc",
                        corruption=condition,
                        rollout_index=rollout_index,
                        result=results[rollout_index],
                        video_path=video_path,
                        figure_path="",
                        note="candidate",
                    )
                )

            if condition == "clean":
                frame_path, score = select_clean_frame(
                    video_paths[1],
                    os.path.join(output_dir, "frames", "perturbation_examples", task_name, "clean.png"),
                )
                clean_refs = read_video_frames(video_paths[1])
            else:
                frame_path, score = select_strongest_frame(
                    list(video_paths.values()),
                    clean_refs,
                    os.path.join(output_dir, "frames", "perturbation_examples", task_name, "{}.png".format(condition)),
                )
            task_selected[condition] = {"frame_path": frame_path, "score": score}
        selected[task_name] = task_selected

    figure_path = os.path.join(output_dir, "figures", "figure_visual_perturbation_examples.png")
    make_perturbation_grid(selected, figure_path)
    manifest.append(figure_row("lift_can_square", "clean_bc", "all", args, figure_path, "final perturbation grid"))
    return manifest


def generate_failure_cases(args, repo_root, output_dir):
    if args.failure_cases:
        scan_cases = sorted(dict.fromkeys(args.failure_cases))
    else:
        scan_cases = list(range(1, args.failure_scan_rollouts + 1))
    if not scan_cases:
        raise RuntimeError("No Square occlusion scan cases were requested")

    method_specs = [
        ("vdr", "VDR failed", FAILURE_CASE["vdr_agent"]),
        ("ours_v22", "Ours-v2.2 success", FAILURE_CASE["ours_agent"]),
    ]
    method_results = {}
    method_videos = {}
    manifest = []

    for method_key, label, rel_agent in method_specs:
        video_paths = {
            case_index: os.path.join(
                output_dir,
                "raw_videos",
                "failure_scan",
                "square_occlusion",
                method_key,
                "rollout{:03d}.mp4".format(case_index),
            )
            for case_index in scan_cases
        }
        method_videos[method_key] = video_paths
        method_results[method_key] = render_selected_rollouts(
            agent=os.path.join(repo_root, rel_agent),
            corruption=FAILURE_CASE["corruption"],
            profile=FAILURE_CASE["profile"],
            horizon=FAILURE_CASE["horizon"],
            seed=args.seed,
            corruption_seed=args.corruption_seed,
            image_names=args.image_names,
            selected_video_paths=video_paths,
            video_skip=args.video_skip,
        )
        for case_index, result in method_results[method_key].items():
            success_tag = "success" if float(result["Success_Rate"]) == 1.0 else "failed"
            tagged_path = video_paths[case_index].replace(".mp4", "_{}.mp4".format(success_tag))
            if tagged_path != video_paths[case_index]:
                os.replace(video_paths[case_index], tagged_path)
                method_videos[method_key][case_index] = tagged_path
            manifest.append(
                manifest_row(
                    kind="failure_scan",
                    task="square",
                    method=method_key,
                    corruption="occlusion",
                    rollout_index=case_index,
                    result=result,
                    video_path=tagged_path,
                    figure_path="",
                    note=label,
                )
            )

    valid_cases = []
    for case_index in scan_cases:
        vdr_success = float(method_results["vdr"][case_index]["Success_Rate"])
        ours_success = float(method_results["ours_v22"][case_index]["Success_Rate"])
        if vdr_success == 0.0 and ours_success == 1.0:
            valid_cases.append(case_index)
    selected_cases = valid_cases[: args.num_failure_cases]
    selected_path = os.path.join(output_dir, "selected_failure_cases.json")
    with open(selected_path, "w") as f:
        json.dump(
            {
                "scan_cases": scan_cases,
                "valid_vdr_fail_ours_success_cases": valid_cases,
                "selected_cases": selected_cases,
            },
            f,
            indent=4,
        )
    if not selected_cases:
        write_manifest(output_dir, manifest)
        raise RuntimeError(
            "Scan found no VDR-fail / Ours-success case in {} rollouts. Check manifest.csv.".format(len(scan_cases))
        )

    strips = []
    for case_index in selected_cases:
        for method_key, label, _ in method_specs:
            video_path = method_videos[method_key][case_index]
            result = method_results[method_key][case_index]
            frame_dir = os.path.join(
                output_dir,
                "frames",
                "failure_cases",
                "square_occlusion",
                "case{:03d}".format(case_index),
                method_key,
            )
            frame_paths = extract_even_frames(video_path, frame_dir, num_frames=4)
            strips.append((case_index, method_key, label, frame_paths, result["Success_Rate"]))
            manifest.append(
                manifest_row(
                    kind="failure_case_selected",
                    task="square",
                    method=method_key,
                    corruption="occlusion",
                    rollout_index=case_index,
                    result=result,
                    video_path=video_path,
                    figure_path="",
                    note=label,
                )
            )

    figure_path = os.path.join(output_dir, "figures", "figure_square_occlusion_failure_cases.png")
    make_failure_grid(strips, figure_path)
    manifest.append(
        figure_row(
            "square",
            "vdr_vs_ours_v22",
            "occlusion",
            args,
            figure_path,
            "validated cases from this scan: {}".format(",".join(str(x) for x in selected_cases)),
        )
    )
    print("Valid VDR-fail / Ours-success cases from this scan: {}".format(valid_cases))
    print("Selected cases: {}".format(selected_cases))
    return manifest

def render_selected_rollouts(
    agent,
    corruption,
    profile,
    horizon,
    seed,
    corruption_seed,
    image_names,
    selected_video_paths,
    video_skip,
):
    selected_indices = sorted(selected_video_paths)
    if not selected_indices:
        raise ValueError("selected_video_paths must not be empty")

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=agent, device=device, verbose=False)
    env, _ = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        env_name=None,
        render=False,
        render_offscreen=False,
        verbose=False,
    )

    np.random.seed(seed)
    torch.manual_seed(seed)

    profile_args = argparse.Namespace(
        perturbation_profile=profile,
        brightness_min=0.97,
        brightness_max=1.03,
        contrast_min=0.97,
        contrast_max=1.03,
        saturation_min=0.97,
        saturation_max=1.03,
        hue_min=-0.005,
        hue_max=0.005,
        noise_std=10.0,
        occlusion_size=12,
        occlusion_value=128,
    )
    apply_perturbation_profile(profile_args)

    corruptor = VisualCorruptor(
        corruption=corruption,
        image_names=image_names,
        rng=np.random.RandomState(corruption_seed),
        brightness_range=(profile_args.brightness_min, profile_args.brightness_max),
        contrast_range=(profile_args.contrast_min, profile_args.contrast_max),
        saturation_range=(profile_args.saturation_min, profile_args.saturation_max),
        hue_range=(profile_args.hue_min, profile_args.hue_max),
        noise_std=profile_args.noise_std,
        occlusion_size=profile_args.occlusion_size,
        occlusion_value=profile_args.occlusion_value,
    )

    results = {}
    selected_set = set(selected_indices)
    for rollout_index in range(1, max(selected_indices) + 1):
        writer = None
        try:
            if rollout_index in selected_set:
                video_path = selected_video_paths[rollout_index]
                os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
                writer = imageio.get_writer(video_path, fps=20, macro_block_size=None)
            stats = rollout_once(policy, env, corruptor, horizon, writer, video_skip)
            if rollout_index in selected_set:
                stats.update(
                    {
                        "agent": os.path.abspath(agent),
                        "corruption": corruption,
                        "profile": profile,
                        "seed": seed,
                        "corruption_seed": corruption_seed,
                        "rollout_index": rollout_index,
                    }
                )
                results[rollout_index] = stats
                print(
                    "{} {} rollout {} success {}".format(
                        os.path.basename(os.path.dirname(os.path.dirname(agent))),
                        corruption,
                        rollout_index,
                        stats["Success_Rate"],
                    )
                )
        finally:
            if writer is not None:
                writer.close()
    return results


def rollout_once(policy, env, corruptor, horizon, video_writer=None, video_skip=5):
    policy.start_episode()
    corruptor.start_episode()
    obs = env.reset()
    state_dict = env.get_state()
    obs = env.reset_to(state_dict)

    total_reward = 0.0
    success = False
    step_i = -1
    video_count = 0
    try:
        for step_i in range(horizon):
            policy_obs = corruptor.apply(obs)
            if video_writer is not None and video_count % video_skip == 0:
                video_writer.append_data(make_video_frame(policy_obs, corruptor.image_names))
            video_count += 1

            act = policy(ob=policy_obs)
            next_obs, reward, done, _ = env.step(act)
            total_reward += reward
            success = env.is_success()["task"]
            if done or success:
                break
            obs = deepcopy(next_obs)
    except env.rollout_exceptions as exception:
        print("WARNING: got rollout exception {}".format(exception))

    return {"Return": float(total_reward), "Horizon": int(step_i + 1), "Success_Rate": float(success)}


def find_failure_candidates(repo_root):
    with open(os.path.join(repo_root, FAILURE_CASE["vdr_results"]), "r") as f:
        vdr = json.load(f)["rollouts"]
    with open(os.path.join(repo_root, FAILURE_CASE["ours_results"]), "r") as f:
        ours = json.load(f)["rollouts"]

    cases = []
    for index, (vdr_stats, ours_stats) in enumerate(zip(vdr, ours), start=1):
        if float(vdr_stats["Success_Rate"]) == 0.0 and float(ours_stats["Success_Rate"]) == 1.0:
            cases.append(index)
    print("Candidate cases from existing JSON: {}".format(cases))
    return cases


def read_video_frames(video_path):
    return [np.asarray(frame, dtype=np.uint8) for frame in imageio.mimread(video_path)]


def select_clean_frame(video_path, output_path):
    frames = read_video_frames(video_path)
    index = max(0, len(frames) // 2)
    save_frame(frames[index], output_path)
    return output_path, 0.0


def select_strongest_frame(video_paths, clean_refs, output_path):
    best_frame = None
    best_score = -1.0
    for video_path in video_paths:
        frames = read_video_frames(video_path)
        for index, frame in enumerate(frames):
            ref = clean_refs[min(index, len(clean_refs) - 1)] if clean_refs else None
            score = frame_score(frame, ref)
            if score > best_score:
                best_score = score
                best_frame = frame
    save_frame(best_frame, output_path)
    return output_path, float(best_score)


def frame_score(frame, reference):
    frame_f = frame.astype(np.float32)
    if reference is None:
        return float(np.std(frame_f))
    ref = reference
    if ref.shape != frame.shape:
        ref = np.asarray(Image.fromarray(ref).resize((frame.shape[1], frame.shape[0])))
    return float(np.mean(np.abs(frame_f - ref.astype(np.float32))))


def extract_even_frames(video_path, output_dir, num_frames=4):
    os.makedirs(output_dir, exist_ok=True)
    frames = read_video_frames(video_path)
    if not frames:
        raise RuntimeError("No frames in {}".format(video_path))
    indices = np.linspace(0, len(frames) - 1, num=num_frames).round().astype(int).tolist()
    paths = []
    for out_index, frame_index in enumerate(indices):
        path = os.path.join(output_dir, "frame_{:02d}.png".format(out_index + 1))
        save_frame(frames[frame_index], path)
        paths.append(path)
    return paths


def save_frame(frame, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(frame).save(path)


def make_perturbation_grid(selected, output_path):
    tasks = ("lift", "can", "square")
    cell_w, cell_h = 480, 240
    label_h = 48
    left_w = 110
    canvas = Image.new("RGB", (left_w + cell_w * 4, label_h + cell_h * 3), "white")
    draw = ImageDraw.Draw(canvas)
    font = get_font(24)
    small = get_font(20)

    for col, condition in enumerate(CONDITIONS):
        draw.text((left_w + col * cell_w + 12, 12), condition.title(), fill="black", font=font)
    for row, task in enumerate(tasks):
        draw.text((12, label_h + row * cell_h + 96), task.title(), fill="black", font=font)
        for col, condition in enumerate(CONDITIONS):
            frame = Image.open(selected[task][condition]["frame_path"]).convert("RGB")
            frame = fit_image(frame, cell_w, cell_h)
            x = left_w + col * cell_w
            y = label_h + row * cell_h
            canvas.paste(frame, (x, y))
            draw.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], outline=(180, 180, 180), width=1)
            if condition != "clean":
                score = selected[task][condition]["score"]
                draw.text((x + 8, y + cell_h - 28), "visual score {:.1f}".format(score), fill=(20, 20, 20), font=small)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    canvas.save(output_path)


def make_failure_grid(strips, output_path):
    cell_w, cell_h = 480, 240
    label_w = 220
    label_h = 45
    rows = len(strips)
    cols = 4
    canvas = Image.new("RGB", (label_w + cols * cell_w, label_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = get_font(22)
    small = get_font(18)
    headings = ("early", "approach", "manipulation", "final")
    for col, heading in enumerate(headings):
        draw.text((label_w + col * cell_w + 12, 10), heading, fill="black", font=font)

    for row, (case_index, method_key, label, frame_paths, success) in enumerate(strips):
        y = label_h + row * cell_h
        result_label = "success" if float(success) == 1.0 else "failed"
        draw.text((12, y + 78), "case {:03d}".format(case_index), fill="black", font=font)
        draw.text((12, y + 110), label, fill="black", font=small)
        draw.text((12, y + 136), "rerun: {}".format(result_label), fill="black", font=small)
        for col, frame_path in enumerate(frame_paths):
            frame = Image.open(frame_path).convert("RGB")
            frame = fit_image(frame, cell_w, cell_h)
            x = label_w + col * cell_w
            canvas.paste(frame, (x, y))
            draw.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], outline=(180, 180, 180), width=1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    canvas.save(output_path)


def fit_image(image, width, height):
    image = image.copy()
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    x = (width - image.width) // 2
    y = (height - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def get_font(size):
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def manifest_row(kind, task, method, corruption, rollout_index, result, video_path, figure_path, note):
    return {
        "kind": kind,
        "task": task,
        "method": method,
        "corruption": corruption,
        "seed": result["seed"],
        "corruption_seed": result["corruption_seed"],
        "rollout_index": rollout_index,
        "success": result["Success_Rate"],
        "horizon": result["Horizon"],
        "video_path": video_path,
        "figure_path": figure_path,
        "note": note,
    }


def figure_row(task, method, corruption, args, figure_path, note):
    return {
        "kind": "figure",
        "task": task,
        "method": method,
        "corruption": corruption,
        "seed": args.seed,
        "corruption_seed": args.corruption_seed,
        "rollout_index": "",
        "success": "",
        "horizon": "",
        "video_path": "",
        "figure_path": figure_path,
        "note": note,
    }


def write_manifest(output_dir, rows):
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "manifest.json")
    csv_path = os.path.join(output_dir, "manifest.csv")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=4)
    fieldnames = [
        "kind",
        "task",
        "method",
        "corruption",
        "seed",
        "corruption_seed",
        "rollout_index",
        "success",
        "horizon",
        "video_path",
        "figure_path",
        "note",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main(build_parser().parse_args())
