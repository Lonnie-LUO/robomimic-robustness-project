from collections import OrderedDict

import torch

from robomimic.algo.algo import upgrade_legacy_state_dict_keys


def test_upgrade_legacy_state_dict_keys_renames_old_visual_core_modules_only():
    state_dict = OrderedDict(
        [
            (
                "policy.nets.encoder.nets.obs.obs_nets.sideview_image.vis_core.nets.0.weight",
                torch.ones(1),
            ),
            (
                "policy.nets.encoder.nets.obs.obs_nets.sideview_image.pool_net.nets.weight",
                torch.ones(2),
            ),
            (
                "policy.nets.rnn.nets.weight_ih_l0",
                torch.ones(3),
            ),
        ]
    )

    upgraded = upgrade_legacy_state_dict_keys(state_dict)

    assert list(upgraded.keys()) == [
        "policy.nets.encoder.nets.obs.obs_nets.sideview_image.backbone.nets.0.weight",
        "policy.nets.encoder.nets.obs.obs_nets.sideview_image.pool.nets.weight",
        "policy.nets.rnn.nets.weight_ih_l0",
    ]
    assert upgraded[
        "policy.nets.encoder.nets.obs.obs_nets.sideview_image.backbone.nets.0.weight"
    ] is state_dict[
        "policy.nets.encoder.nets.obs.obs_nets.sideview_image.vis_core.nets.0.weight"
    ]


def test_upgrade_legacy_robosuite_controller_config_wraps_single_arm_part_controller():
    from robomimic.utils.env_utils import upgrade_legacy_controller_configs

    legacy = {
        "type": "OSC_POSE",
        "input_max": 1,
        "input_min": -1,
        "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
        "output_min": [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
        "kp": 150,
        "damping": 1,
        "control_delta": True,
    }

    upgraded = upgrade_legacy_controller_configs(legacy)

    assert upgraded["type"] == "BASIC"
    right_arm = upgraded["body_parts"]["right"]
    assert right_arm["type"] == "OSC_POSE"
    assert right_arm["damping_ratio"] == 1
    assert right_arm["input_type"] == "delta"
    assert right_arm["input_ref_frame"] == "base"
    assert right_arm["gripper"] == {"type": "GRIP"}
    assert "damping" not in right_arm
    assert "control_delta" not in right_arm
