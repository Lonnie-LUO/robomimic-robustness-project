"""
Evaluate a trained policy under visual observation corruptions.

The corruption is applied to raw HWC uint8 image observations immediately before
they are passed to the policy. Videos contain the exact corrupted policy inputs,
concatenated horizontally at their original resolution.
"""
import argparse
import json
import os
from copy import deepcopy

import imageio
import numpy as np
from PIL import Image, ImageEnhance
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
from robomimic.algo import RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.envs.wrappers import EnvWrapper


CORRUPTION_TYPES = ("clean", "color", "noise", "occlusion")
DEFAULT_IMAGE_NAMES = ("agentview_image", "robot0_eye_in_hand_image")


PERTURBATION_PROFILES = {
    "default": {},
    "can": {},
    "square": {
        "brightness_min": 0.95,
        "brightness_max": 1.05,
        "contrast_min": 0.95,
        "contrast_max": 1.05,
        "saturation_min": 0.95,
        "saturation_max": 1.05,
        "hue_min": -0.01,
        "hue_max": 0.01,
    },
    "tool_hang": {
        "brightness_min": 0.85,
        "brightness_max": 1.15,
        "contrast_min": 0.85,
        "contrast_max": 1.15,
        "saturation_min": 0.85,
        "saturation_max": 1.15,
        "hue_min": -0.03,
        "hue_max": 0.03,
        "noise_std": 25.0,
        "occlusion_size": 32,
        "occlusion_value": 0,
    },
    "lift": {
        "brightness_min": 0.85,
        "brightness_max": 1.15,
        "contrast_min": 0.85,
        "contrast_max": 1.15,
        "saturation_min": 0.85,
        "saturation_max": 1.15,
        "hue_min": -0.03,
        "hue_max": 0.03,
        "noise_std": 25.0,
        "occlusion_size": 11,
        "occlusion_value": 0,
    },
}


def apply_perturbation_profile(args):
    """Apply task-specific corruption defaults to parsed CLI arguments."""
    profile = getattr(args, "perturbation_profile", "default")
    if profile not in PERTURBATION_PROFILES:
        raise ValueError("Unsupported perturbation_profile '{}'".format(profile))
    for key, value in PERTURBATION_PROFILES[profile].items():
        setattr(args, key, value)
    return args


class VisualCorruptor:
    """Apply reproducible corruptions to selected RGB observation keys."""

    def __init__(
        self,
        corruption,
        image_names,
        rng,
        brightness_range=(0.97, 1.03),
        contrast_range=(0.97, 1.03),
        saturation_range=(0.97, 1.03),
        hue_range=(-0.005, 0.005),
        noise_std=10.0,
        occlusion_size=12,
        occlusion_value=128,
    ):
        if corruption not in CORRUPTION_TYPES:
            raise ValueError("Unsupported corruption '{}'. Choose from {}.".format(corruption, CORRUPTION_TYPES))
        if noise_std < 0:
            raise ValueError("noise_std must be non-negative")
        if occlusion_size <= 0:
            raise ValueError("occlusion_size must be positive")
        if not 0 <= occlusion_value <= 255:
            raise ValueError("occlusion_value must be in [0, 255]")

        self.corruption = corruption
        self.image_names = tuple(image_names)
        self.rng = rng
        self.brightness_range = tuple(brightness_range)
        self.contrast_range = tuple(contrast_range)
        self.saturation_range = tuple(saturation_range)
        self.hue_range = tuple(hue_range)
        self.noise_std = float(noise_std)
        self.occlusion_size = int(occlusion_size)
        self.occlusion_value = int(occlusion_value)
        self.episode_state = None

    def start_episode(self):
        """Reset trajectory-level corruption parameters."""
        if self.corruption == "color":
            self.episode_state = {
                "brightness": self.rng.uniform(*self.brightness_range),
                "contrast": self.rng.uniform(*self.contrast_range),
                "saturation": self.rng.uniform(*self.saturation_range),
                "hue": self.rng.uniform(*self.hue_range),
            }
        elif self.corruption == "occlusion":
            self.episode_state = {"boxes": {}}
        else:
            self.episode_state = {}

    def apply(self, obs):
        """Return an observation dictionary with selected images corrupted."""
        if self.episode_state is None:
            raise RuntimeError("start_episode must be called before apply")

        result = dict(obs)
        for image_name in self.image_names:
            if image_name not in obs:
                raise KeyError("Image observation '{}' was not found".format(image_name))
            image = self._validate_image(obs[image_name], image_name)
            result[image_name] = self._apply_image(image, image_name)
        return result

    @staticmethod
    def _validate_image(image, image_name):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                "Image observation '{}' must have shape [H, W, 3], got {}".format(image_name, image.shape)
            )
        if image.dtype != np.uint8:
            raise ValueError(
                "Image observation '{}' must have dtype uint8, got {}".format(image_name, image.dtype)
            )
        return image

    def _apply_image(self, image, image_name):
        if self.corruption == "clean":
            return np.array(image, copy=True)
        if self.corruption == "color":
            return self._apply_color(image)
        if self.corruption == "noise":
            return self._apply_noise(image)
        if self.corruption == "occlusion":
            return self._apply_occlusion(image, image_name)
        raise RuntimeError("Unreachable corruption type '{}'".format(self.corruption))

    def _apply_color(self, image):
        params = self.episode_state
        pil_image = Image.fromarray(image, mode="RGB")
        pil_image = ImageEnhance.Brightness(pil_image).enhance(params["brightness"])
        pil_image = ImageEnhance.Contrast(pil_image).enhance(params["contrast"])
        pil_image = ImageEnhance.Color(pil_image).enhance(params["saturation"])

        hsv = np.asarray(pil_image.convert("HSV"), dtype=np.uint8).copy()
        hue_offset = int(round(params["hue"] * 255.0))
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + hue_offset) % 256
        return np.array(Image.fromarray(hsv, mode="HSV").convert("RGB"), dtype=np.uint8, copy=True)

    def _apply_noise(self, image):
        noise = self.rng.normal(loc=0.0, scale=self.noise_std, size=image.shape)
        return np.clip(image.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    def _apply_occlusion(self, image, image_name):
        height, width = image.shape[:2]
        if self.occlusion_size > min(height, width):
            raise ValueError(
                "occlusion_size {} exceeds image shape {}".format(self.occlusion_size, image.shape)
            )

        boxes = self.episode_state["boxes"]
        if image_name not in boxes:
            max_x = width - self.occlusion_size
            max_y = height - self.occlusion_size
            boxes[image_name] = (
                self.rng.randint(0, max_x + 1),
                self.rng.randint(0, max_y + 1),
            )

        x, y = boxes[image_name]
        result = np.array(image, copy=True)
        result[y : y + self.occlusion_size, x : x + self.occlusion_size] = self.occlusion_value
        return result

    def settings(self):
        """Return JSON-serializable corruption settings."""
        return {
            "type": self.corruption,
            "image_names": list(self.image_names),
            "brightness_range": list(self.brightness_range),
            "contrast_range": list(self.contrast_range),
            "saturation_range": list(self.saturation_range),
            "hue_range": list(self.hue_range),
            "noise_std": self.noise_std,
            "occlusion_size": self.occlusion_size,
            "occlusion_value": self.occlusion_value,
        }


def make_video_frame(obs, image_names):
    """Concatenate the exact policy RGB inputs horizontally without resizing."""
    frames = []
    expected_height = None
    for image_name in image_names:
        if image_name not in obs:
            raise KeyError("Image observation '{}' was not found".format(image_name))
        frame = VisualCorruptor._validate_image(obs[image_name], image_name)
        if expected_height is None:
            expected_height = frame.shape[0]
        elif frame.shape[0] != expected_height:
            raise ValueError("All video images must have the same height")
        frames.append(frame)
    return np.concatenate(frames, axis=1)


def rollout(policy, env, corruptor, horizon, video_writer=None, video_skip=5):
    """Run one rollout with corruption applied only to the policy observation."""
    assert isinstance(env, (EnvBase, EnvWrapper))
    assert isinstance(policy, RolloutPolicy)
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    policy.start_episode()
    corruptor.start_episode()
    obs = env.reset()
    state_dict = env.get_state()

    # Necessary for deterministic robosuite action playback.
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

    return {
        "Return": total_reward,
        "Horizon": step_i + 1,
        "Success_Rate": float(success),
    }


def run_robustness_eval(args):
    """Load a checkpoint and evaluate it under one visual corruption."""
    if args.n_rollouts <= 0:
        raise ValueError("n_rollouts must be positive")
    if args.video_skip <= 0:
        raise ValueError("video_skip must be positive")

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent,
        device=device,
        verbose=True,
    )

    rollout_horizon = args.horizon
    if rollout_horizon is None:
        config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
        rollout_horizon = config.experiment.rollout.horizon

    env, _ = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        env_name=args.env,
        render=False,
        render_offscreen=False,
        verbose=True,
    )

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    apply_perturbation_profile(args)

    corruption_rng = np.random.RandomState(args.corruption_seed)
    corruptor = VisualCorruptor(
        corruption=args.corruption,
        image_names=args.image_names,
        rng=corruption_rng,
        brightness_range=(args.brightness_min, args.brightness_max),
        contrast_range=(args.contrast_min, args.contrast_max),
        saturation_range=(args.saturation_min, args.saturation_max),
        hue_range=(args.hue_min, args.hue_max),
        noise_std=args.noise_std,
        occlusion_size=args.occlusion_size,
        occlusion_value=args.occlusion_value,
    )

    print("============= Visual Corruption =============")
    print(json.dumps(corruptor.settings(), indent=4))

    video_writer = None
    if args.video_path is not None:
        _make_parent_dir(args.video_path)
        # Disable imageio's default macroblock resizing so 84x84 inputs remain unchanged.
        video_writer = imageio.get_writer(args.video_path, fps=20, macro_block_size=None)

    rollout_stats = []
    try:
        for rollout_index in range(args.n_rollouts):
            print("Rollout {} / {}".format(rollout_index + 1, args.n_rollouts))
            stats = rollout(
                policy=policy,
                env=env,
                corruptor=corruptor,
                horizon=rollout_horizon,
                video_writer=video_writer,
                video_skip=args.video_skip,
            )
            rollout_stats.append(stats)
    finally:
        if video_writer is not None:
            video_writer.close()

    rollout_stats_dict = TensorUtils.list_of_flat_dict_to_dict_of_list(rollout_stats)
    average_stats = {key: float(np.mean(values)) for key, values in rollout_stats_dict.items()}
    average_stats["Num_Success"] = float(np.sum(rollout_stats_dict["Success_Rate"]))

    result = {
        "agent": os.path.abspath(args.agent),
        "corruption": args.corruption,
        "corruption_settings": corruptor.settings(),
        "seed": args.seed,
        "corruption_seed": args.corruption_seed,
        "n_rollouts": args.n_rollouts,
        "horizon": rollout_horizon,
        "average_stats": average_stats,
        "rollouts": rollout_stats,
    }

    print("Average Rollout Stats")
    print(json.dumps(average_stats, indent=4))

    if args.result_path is not None:
        _make_parent_dir(args.result_path)
        with open(args.result_path, "w") as result_file:
            json.dump(result, result_file, indent=4)
        print("Wrote result to {}".format(args.result_path))

    return result


def _make_parent_dir(path):
    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained policy under visual observation corruptions.",
    )
    parser.add_argument("--agent", type=str, required=True, help="path to saved checkpoint pth file")
    parser.add_argument(
        "--corruption",
        type=str,
        choices=CORRUPTION_TYPES,
        required=True,
        help="visual corruption applied to policy image observations",
    )
    parser.add_argument("--n_rollouts", type=int, default=50, help="number of rollouts")
    parser.add_argument("--horizon", type=int, default=None, help="override rollout horizon from checkpoint")
    parser.add_argument("--env", type=str, default=None, help="override environment name from checkpoint")
    parser.add_argument("--seed", type=int, default=0, help="environment and policy random seed")
    parser.add_argument("--corruption_seed", type=int, default=1000, help="independent corruption random seed")
    parser.add_argument(
        "--image_names",
        type=str,
        nargs="+",
        default=list(DEFAULT_IMAGE_NAMES),
        help="raw RGB observation keys to corrupt and write to video",
    )
    parser.add_argument("--video_path", type=str, default=None, help="optional output video path")
    parser.add_argument("--video_skip", type=int, default=5, help="write one video frame every n steps")
    parser.add_argument("--result_path", type=str, default=None, help="optional output JSON result path")
    parser.add_argument(
        "--perturbation_profile",
        type=str,
        choices=tuple(PERTURBATION_PROFILES.keys()),
        default="default",
        help="task-specific perturbation defaults applied before evaluation",
    )

    parser.add_argument("--brightness_min", type=float, default=0.97)
    parser.add_argument("--brightness_max", type=float, default=1.03)
    parser.add_argument("--contrast_min", type=float, default=0.97)
    parser.add_argument("--contrast_max", type=float, default=1.03)
    parser.add_argument("--saturation_min", type=float, default=0.97)
    parser.add_argument("--saturation_max", type=float, default=1.03)
    parser.add_argument("--hue_min", type=float, default=-0.005)
    parser.add_argument("--hue_max", type=float, default=0.005)
    parser.add_argument("--noise_std", type=float, default=10.0)
    parser.add_argument("--occlusion_size", type=int, default=12)
    parser.add_argument("--occlusion_value", type=int, default=128)
    return parser


if __name__ == "__main__":
    run_robustness_eval(build_parser().parse_args())
