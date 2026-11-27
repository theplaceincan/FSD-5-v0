"""
tests/test_phase3.py — Checks for the network, training pipeline and driver
(docs/08_the_network.md, docs/09_training.md, docs/10_closed_loop.md).

Run from the repo root:   python -m pytest -q
"""

import numpy as np
import pytest
import torch

from fsd5.brain.driver import FSD5Driver
from fsd5.brain.model import FSD5Net, ModelConfig, load_checkpoint, save_checkpoint
from fsd5.brain.preprocess import FRAME_OFFSETS, crop_top, input_shape, prepare_frame, stack_indices
from fsd5.core.types import FULL_SIZE_SEDAN, RC_1_10, Controls, Observation
from fsd5.data.recorder import GenConfig, record_episode, save_episode, write_meta
from fsd5.learn.cache import TrainingCache, build_cache
from fsd5.learn.train import TrainConfig, make_batch, split_episodes, train


def small_model(profile=FULL_SIZE_SEDAN) -> FSD5Net:
    c, h, w = input_shape(profile.camera)
    return FSD5Net(ModelConfig(c, h, w, max_speed=profile.max_speed))


# ----------------------------------------------------------------- preprocess
def test_crop_keeps_rows_just_above_horizon():
    # Sedan camera: horizon at row 60 - 80*tan(8 deg) = 48.76 -> keep from row 48 - 8 = 40.
    assert crop_top(FULL_SIZE_SEDAN.camera) == 40
    assert input_shape(FULL_SIZE_SEDAN.camera) == (9, 80, 160)


def test_prepare_frame_is_channels_first():
    img = np.zeros((120, 160, 3), np.uint8)
    img[100, 5] = (10, 20, 30)
    out = prepare_frame(img, FULL_SIZE_SEDAN.camera)
    assert out.shape == (3, 80, 160)
    assert tuple(out[:, 100 - 40, 5]) == (10, 20, 30)


def test_stack_indices_pad_at_episode_start():
    assert FRAME_OFFSETS == (-4, -2, 0)
    assert stack_indices(t=100, first=100) == [100, 100, 100]   # first frame: no history
    assert stack_indices(t=103, first=100) == [100, 101, 103]
    assert stack_indices(t=110, first=100) == [106, 108, 110]


# ---------------------------------------------------------------------- model
def test_model_output_shape_and_decode():
    m = small_model().eval()
    out = m(torch.zeros(2, 9, 80, 160, dtype=torch.uint8), torch.tensor([0.0, 5.0]),
            torch.tensor([13.4, 24.6]))
    assert out.shape == (2, 17)
    wp, v = m.decode(out)
    assert wp.shape == (2, 8, 2) and v.shape == (2,)


def test_encode_decode_round_trip():
    m = small_model()
    m.wp_mean.fill_(3.0)
    m.wp_std.fill_(2.0)
    wp = torch.randn(4, 8, 2) * 5
    ts = torch.rand(4) * 10
    dwp, dts = m.decode(m.encode_targets(wp, ts))
    assert torch.allclose(dwp, wp, atol=1e-5) and torch.allclose(dts, ts, atol=1e-5)


def test_model_can_overfit_one_batch():
    """If a network can't memorize 8 examples, something is broken (a classic sanity check)."""
    torch.manual_seed(0)
    m = small_model().train()
    x = torch.randint(0, 255, (8, 9, 80, 160), dtype=torch.uint8)
    s = torch.rand(8) * 10
    lim = torch.full((8,), 13.4)
    y = torch.randn(8, 17)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for _ in range(60):
        loss = torch.nn.functional.mse_loss(m(x, s, lim), y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_checkpoint_round_trip(tmp_path):
    m = small_model().eval()
    p = str(tmp_path / "m.pt")
    save_checkpoint(p, m, {"camera": {}})
    m2, _ = load_checkpoint(p)
    x, s, lim = torch.zeros(1, 9, 80, 160), torch.tensor([3.0]), torch.tensor([13.4])
    assert torch.allclose(m(x, s, lim), m2(x, s, lim))


# ------------------------------------------------------------ data pipeline
@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ds"))
    cfg = GenConfig(frames_per_episode=24, maps=("suburban",))
    for e in range(3):
        save_episode(d, e, record_episode(cfg, e))
    write_meta(d, cfg, 3)
    return d


def test_cache_matches_raw_episodes(tiny_dataset):
    from fsd5.data.dataset_io import list_episodes, load_episode
    cache = TrainingCache(build_cache(tiny_dataset, verbose=False))
    ep1 = load_episode(list_episodes(tiny_dataset)[1])
    first = int(np.flatnonzero(cache.episode == 1)[0])
    assert np.array_equal(cache.frames[first + 5], prepare_frame(ep1["images"][5], FULL_SIZE_SEDAN.camera))
    assert np.allclose(cache.waypoints[first + 5], ep1["waypoints"][5])
    assert list(cache.stack[first]) == [first] * 3           # history never crosses episodes


def test_batches_have_the_right_frames(tiny_dataset):
    cache = TrainingCache(build_cache(tiny_dataset, verbose=False))
    idx = np.array([10, 3, 30])
    x, s, lim, wp, ts = make_batch(cache, idx, rng=None)
    order = np.argsort(idx)                                   # make_batch sorts its indices
    for row, i in enumerate(idx[order]):
        expected = np.concatenate([cache.frames[j] for j in cache.stack[i]], axis=0)
        assert np.array_equal(x[row].numpy().astype(np.uint8), expected)
        assert s[row].item() == pytest.approx(float(cache.speed[i]))
        assert lim[row].item() == pytest.approx(float(cache.speed_limit[i]))


def test_validation_split_is_by_episode(tiny_dataset):
    cache = TrainingCache(build_cache(tiny_dataset, verbose=False))
    tr, va = split_episodes(cache, 0.34)
    assert set(cache.episode[tr]).isdisjoint(set(cache.episode[va]))


def test_training_runs_end_to_end(tiny_dataset, tmp_path):
    best = train(TrainConfig(data_dir=tiny_dataset, out_dir=str(tmp_path), epochs=1,
                             batch_size=8, warmup_steps=2), log=lambda m: None)
    driver = FSD5Driver(best, FULL_SIZE_SEDAN)
    driver.reset()
    obs = Observation(image=np.zeros((120, 160, 3), np.uint8), speed=0.0, timestamp=0.0,
                      speed_limit=0.5)
    for _ in range(6):                                        # more than the 5-frame history
        c = driver.drive(obs)
    assert isinstance(c, Controls) and -1 <= c.steer <= 1 and -1 <= c.throttle <= 1
    assert driver.last_plan.waypoints.shape == (8, 2)
    assert 0.0 <= driver.last_plan.target_speed <= 0.5      # never above the posted limit


def test_driver_refuses_wrong_camera(tiny_dataset, tmp_path):
    best = train(TrainConfig(data_dir=tiny_dataset, out_dir=str(tmp_path), epochs=1,
                             batch_size=8, max_batches_per_epoch=1), log=lambda m: None)
    with pytest.raises(ValueError):
        FSD5Driver(best, RC_1_10)
