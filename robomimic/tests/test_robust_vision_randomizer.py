import torch

from robomimic.models.obs_core import RobustVisionRandomizer


def test_robust_vision_randomizer_eval_is_identity():
    randomizer = RobustVisionRandomizer(input_shape=(3, 84, 84))
    randomizer.eval()
    images = torch.rand(2, 3, 84, 84)

    output = randomizer.forward_in(images)

    assert torch.equal(output, images)
    assert randomizer.output_shape_in((3, 84, 84)) == [3, 84, 84]
    assert randomizer.output_shape_out((64,)) == [64]


def test_robust_vision_randomizer_training_keeps_shape_and_range():
    randomizer = RobustVisionRandomizer(
        input_shape=(3, 84, 84),
        clean_prob=0.0,
        color_prob=0.0,
        noise_prob=1.0,
        occlusion_prob=0.0,
        noise_std=(20.0 / 255.0),
    )
    randomizer.train()
    images = torch.full((4, 3, 84, 84), 0.5)

    output = randomizer.forward_in(images)

    assert output.shape == images.shape
    assert output.dtype == images.dtype
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)
    assert not torch.equal(output, images)


def test_robust_vision_randomizer_occlusion_is_fixed_within_sequence():
    randomizer = RobustVisionRandomizer(
        input_shape=(3, 84, 84),
        clean_prob=0.0,
        color_prob=0.0,
        noise_prob=0.0,
        occlusion_prob=1.0,
        occlusion_size_range=(10, 10),
        occlusion_value=0.0,
    )
    randomizer.train()
    images = torch.ones(2, 5, 3, 84, 84)

    output = randomizer.forward_in(images)

    assert output.shape == images.shape
    for batch_index in range(output.shape[0]):
        first_mask = torch.all(output[batch_index, 0] == 0.0, dim=0)
        assert first_mask.sum().item() == 100
        for time_index in range(1, output.shape[1]):
            time_mask = torch.all(output[batch_index, time_index] == 0.0, dim=0)
            assert torch.equal(first_mask, time_mask)


def test_robust_vision_randomizer_flattened_rnn_batch_can_be_sequence_consistent():
    randomizer = RobustVisionRandomizer(
        input_shape=(3, 84, 84),
        clean_prob=0.0,
        color_prob=0.0,
        noise_prob=0.0,
        occlusion_prob=1.0,
        occlusion_size_range=(10, 10),
        occlusion_value=0.0,
        sequence_consistent=True,
        sequence_length=5,
    )
    randomizer.train()
    images = torch.ones(10, 3, 84, 84)

    output = randomizer.forward_in(images)

    assert output.shape == images.shape
    sequences = output.reshape(2, 5, 3, 84, 84)
    for batch_index in range(sequences.shape[0]):
        first_mask = torch.all(sequences[batch_index, 0] == 0.0, dim=0)
        assert first_mask.sum().item() == 100
        for time_index in range(1, sequences.shape[1]):
            time_mask = torch.all(sequences[batch_index, time_index] == 0.0, dim=0)
            assert torch.equal(first_mask, time_mask)


def test_robust_vision_randomizer_samples_noise_std_range():
    randomizer = RobustVisionRandomizer(
        input_shape=(3, 84, 84),
        clean_prob=0.0,
        color_prob=0.0,
        noise_prob=1.0,
        occlusion_prob=0.0,
        noise_std=0.0,
        noise_std_range=(0.1, 0.1),
    )
    randomizer.train()
    images = torch.full((2, 3, 84, 84), 0.5)

    output = randomizer.forward_in(images)

    assert output.shape == images.shape
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)
    assert not torch.equal(output, images)


def test_robust_vision_randomizer_samples_occlusion_value_range():
    randomizer = RobustVisionRandomizer(
        input_shape=(3, 84, 84),
        clean_prob=0.0,
        color_prob=0.0,
        noise_prob=0.0,
        occlusion_prob=1.0,
        occlusion_size_range=(6, 6),
        occlusion_value_range=(0.25, 0.25),
    )
    randomizer.train()
    images = torch.ones(1, 3, 84, 84)

    output = randomizer.forward_in(images)

    occluded_pixels = torch.all(output[0] == 0.25, dim=0)
    assert occluded_pixels.sum().item() == 36
