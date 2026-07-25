import numpy as np

from robomimic.scripts.run_robustness_eval import (
    VisualCorruptor,
    apply_perturbation_profile,
    build_parser,
    make_video_frame,
)


IMAGE_NAMES = ["agentview_image", "robot0_eye_in_hand_image"]


def make_obs(value=128):
    return {
        "agentview_image": np.full((84, 84, 3), value, dtype=np.uint8),
        "robot0_eye_in_hand_image": np.full((84, 84, 3), value, dtype=np.uint8),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float32),
    }


def test_clean_corruption_preserves_values_without_mutating_observation():
    obs = make_obs()
    corruptor = VisualCorruptor("clean", IMAGE_NAMES, np.random.RandomState(0))
    corruptor.start_episode()

    result = corruptor.apply(obs)

    assert np.array_equal(result["agentview_image"], obs["agentview_image"])
    assert np.array_equal(result["robot0_eef_pos"], obs["robot0_eef_pos"])
    assert result is not obs
    assert result["agentview_image"] is not obs["agentview_image"]


def test_color_corruption_is_shared_across_cameras_and_fixed_within_episode():
    obs = make_obs()
    corruptor = VisualCorruptor("color", IMAGE_NAMES, np.random.RandomState(1))
    corruptor.start_episode()

    first = corruptor.apply(obs)
    second = corruptor.apply(obs)

    assert np.array_equal(first["agentview_image"], first["robot0_eye_in_hand_image"])
    assert np.array_equal(first["agentview_image"], second["agentview_image"])
    assert not np.array_equal(first["agentview_image"], obs["agentview_image"])
    assert first["agentview_image"].flags.writeable


def test_noise_corruption_changes_each_frame_and_each_camera():
    obs = make_obs()
    corruptor = VisualCorruptor("noise", IMAGE_NAMES, np.random.RandomState(2), noise_std=20.0)
    corruptor.start_episode()

    first = corruptor.apply(obs)
    second = corruptor.apply(obs)

    assert not np.array_equal(first["agentview_image"], obs["agentview_image"])
    assert not np.array_equal(first["agentview_image"], first["robot0_eye_in_hand_image"])
    assert not np.array_equal(first["agentview_image"], second["agentview_image"])
    assert first["agentview_image"].dtype == np.uint8


def test_occlusion_is_fixed_per_camera_within_episode():
    obs = make_obs(value=255)
    corruptor = VisualCorruptor(
        "occlusion",
        IMAGE_NAMES,
        np.random.RandomState(3),
        occlusion_size=28,
        occlusion_value=64,
    )
    corruptor.start_episode()

    first = corruptor.apply(obs)
    second = corruptor.apply(obs)

    for name in IMAGE_NAMES:
        occluded_pixels = np.all(first[name] == 64, axis=-1)
        assert occluded_pixels.sum() == 28 * 28
        assert np.array_equal(first[name], second[name])


def test_video_frame_concatenates_policy_images_without_upscaling():
    obs = make_obs()

    frame = make_video_frame(obs, IMAGE_NAMES)

    assert frame.shape == (84, 168, 3)
    assert frame.dtype == np.uint8

def test_parser_defaults_match_recoverable_medium_corruption_spec():
    args = build_parser().parse_args(["--agent", "model.pth", "--corruption", "color"])

    assert args.brightness_min == 0.97
    assert args.brightness_max == 1.03
    assert args.contrast_min == 0.97
    assert args.contrast_max == 1.03
    assert args.saturation_min == 0.97
    assert args.saturation_max == 1.03
    assert args.hue_min == -0.005
    assert args.hue_max == 0.005
    assert args.noise_std == 10.0
    assert args.occlusion_size == 12
    assert args.occlusion_value == 128


def test_lift_profile_sets_task_specific_recoverable_perturbations():
    args = build_parser().parse_args([
        "--agent", "model.pth",
        "--corruption", "noise",
        "--perturbation_profile", "lift",
    ])

    apply_perturbation_profile(args)

    assert args.brightness_min == 0.85
    assert args.brightness_max == 1.15
    assert args.contrast_min == 0.85
    assert args.contrast_max == 1.15
    assert args.saturation_min == 0.85
    assert args.saturation_max == 1.15
    assert args.hue_min == -0.03
    assert args.hue_max == 0.03
    assert args.noise_std == 25.0
    assert args.occlusion_size == 11
    assert args.occlusion_value == 0


def test_square_profile_only_strengthens_color_defaults():
    args = build_parser().parse_args([
        "--agent", "model.pth",
        "--corruption", "color",
        "--perturbation_profile", "square",
    ])

    apply_perturbation_profile(args)

    assert args.brightness_min == 0.95
    assert args.brightness_max == 1.05
    assert args.contrast_min == 0.95
    assert args.contrast_max == 1.05
    assert args.saturation_min == 0.95
    assert args.saturation_max == 1.05
    assert args.hue_min == -0.01
    assert args.hue_max == 0.01
    assert args.noise_std == 10.0
    assert args.occlusion_size == 12
    assert args.occlusion_value == 128


def test_tool_hang_profile_sets_240px_perturbations():
    args = build_parser().parse_args([
        "--agent", "model.pth",
        "--corruption", "color",
        "--perturbation_profile", "tool_hang",
    ])

    apply_perturbation_profile(args)

    assert args.brightness_min == 0.85
    assert args.brightness_max == 1.15
    assert args.contrast_min == 0.85
    assert args.contrast_max == 1.15
    assert args.saturation_min == 0.85
    assert args.saturation_max == 1.15
    assert args.hue_min == -0.03
    assert args.hue_max == 0.03
    assert args.noise_std == 25.0
    assert args.occlusion_size == 32
    assert args.occlusion_value == 0
