"""Render RGB / gate-mask pairs around the 2026 course and train the RGB-only gate detector on them.

The simulator's gate mask is the training label only. At run time the detector sees the RGB frame alone.
"""
import argparse
from multiprocessing import Pool
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

os.environ.setdefault("A2RL_COURSE", "2026-practice")
from tools.time_optimal_lap import GATES, NORMAL  # noqa: E402
from training import gate_detector as net  # noqa: E402
from training.sim import CameraRenderer, load_sim  # noqa: E402

LOW, HIGH = np.array([-.5, -1.5, .3]), np.array([25.5, 35., 6.])
CONDITIONS = [(1., 0.), (.7, 0.), (1.3, 0.), (1., .35), (.8, .5)]  # exposure, video breakup
_renderers = None


def quaternion(yaw, pitch, roll):
    """Body attitude as x, y, z, w for yaw about z, then pitch about y (nose down positive), then roll about x."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(roll / 2), np.sin(roll / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def sample_pose(rng):
    gate = rng.integers(len(GATES))
    center, normal = GATES[gate, :3], NORMAL[gate]
    side = np.array([-normal[1], normal[0], 0.])
    position = center + normal * rng.uniform(-9., 6.) + side * rng.uniform(-3., 3.)
    position[2] = rng.uniform(.5, 5.)
    position = np.clip(position, LOW, HIGH)
    toward = center - position
    heading = np.arctan2(toward[1], toward[0]) + rng.normal(0., np.radians(30.))
    pitch = np.radians(rng.uniform(-10., 75.) if rng.random() < .8 else rng.uniform(-10., 20.))
    roll = rng.normal(0., np.radians(22.))
    return [*position, 0., 0., 0., *quaternion(heading, pitch, roll), 0., 0., 0.]


def init_worker():
    global _renderers
    lib = load_sim()
    _renderers = [CameraRenderer(lib, 480, 360, exposure=e, breakup=b, video_seed=i + 1) for i, (e, b) in enumerate(CONDITIONS)]


def render(job):
    seed, count = job
    rng = np.random.default_rng(seed)
    frames = np.empty((count, net.INPUT[1], net.INPUT[0], 3), np.uint8)
    labels = np.empty((count, net.INPUT[1], net.INPUT[0]), np.uint8)
    for i in range(count):
        state = sample_pose(rng)
        renderer = _renderers[rng.integers(len(_renderers))]
        frames[i] = cv2.resize(renderer.render_pose(state, rng.uniform(0., 60.)), net.INPUT, interpolation=cv2.INTER_AREA)
        mask = (renderer.render_gate_mask(state, 10**6)[..., 0] > 0).astype(np.float32)
        labels[i] = np.rint(255 * cv2.resize(mask, net.INPUT, interpolation=cv2.INTER_AREA))
    return frames, labels


def make_data(count, workers):
    chunk = 250
    jobs = [(1000 + i, min(chunk, count - i * chunk)) for i in range((count + chunk - 1) // chunk)]
    with Pool(workers, initializer=init_worker) as pool:
        parts = pool.map(render, jobs)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def augment(x, generator):
    n = len(x)
    gain = 1 + .25 * (torch.rand(n, 3, 1, 1, generator=generator) - .5) + .2 * (torch.rand(n, 1, 1, 1, generator=generator) - .5)
    return x * gain + .06 * torch.randn(x.shape, generator=generator) * torch.rand(n, 1, 1, 1, generator=generator) \
        + .08 * (torch.rand(n, 1, 1, 1, generator=generator) - .5)


def iou(logits, target):
    prediction, truth = logits > 0, target > .5
    return ((prediction & truth).sum() / (prediction | truth).sum().clamp(min=1)).item()


def train(frames, labels, epochs, out):
    torch.set_num_threads(os.cpu_count())
    generator = torch.Generator().manual_seed(0)
    order = torch.randperm(len(frames), generator=generator)
    cut = int(.9 * len(frames))
    train_index, val_index = order[:cut], order[cut:]
    x_all, y_all = net.to_tensor(frames), torch.from_numpy(labels).float().div(255.)
    model = net.GateNet()
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-4)
    steps = epochs * (cut // 64)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    start = time.time()
    for epoch in range(epochs):
        model.train()
        shuffled = train_index[torch.randperm(cut, generator=generator)]
        for i in range(cut // 64):
            batch = shuffled[i * 64:(i + 1) * 64]
            x, y = augment(x_all[batch], generator), y_all[batch]
            logits = model(x)
            probability = torch.sigmoid(logits)
            dice = 1 - (2 * (probability * y).sum() + 1) / (probability.sum() + y.sum() + 1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(3.)) + dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(x_all[val_index[i:i + 256]]) for i in range(0, len(val_index), 256)])
        print(f"epoch {epoch + 1}/{epochs}  loss {loss.item():.3f}  val IoU {iou(logits, y_all[val_index]):.3f}  "
              f"{time.time() - start:.0f} s", flush=True)
        torch.save(model.state_dict(), out)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = args.out.with_suffix(".data.npz")
    if data.exists():
        loaded = np.load(data)
        frames, labels = loaded["frames"], loaded["labels"]
    else:
        start = time.time()
        frames, labels = make_data(args.samples, args.workers)
        np.savez_compressed(data, frames=frames, labels=labels)
        print(f"rendered {len(frames)} pairs in {time.time() - start:.0f} s; gate pixels {100 * (labels > 127).mean():.2f}%", flush=True)
    train(frames, labels, args.epochs, args.out)


if __name__ == "__main__":
    main()
