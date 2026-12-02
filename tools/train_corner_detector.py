"""Add the four gate-corner heatmaps to the RGB-only detector and report corner accuracy against simulator truth.

Labels (gate mask and projected inner corners) come from the simulator and are used for training and scoring only.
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
from tools import train_gate_detector as base  # noqa: E402
from training import gate_detector as net  # noqa: E402
from training.gate_geometry import gate_corners_in_image  # noqa: E402

MIN_SIZE = 4.  # corners of gates smaller than this many pixels (diagonal) are not labeled
SIGMA = 1.5


def render(job):
    seed, count = job
    rng = np.random.default_rng(seed)
    width, height = net.INPUT
    frames = np.empty((count, height, width, 3), np.uint8)
    masks = np.empty((count, height, width), np.uint8)
    corners = np.full((count, 12, 4, 2), np.nan, np.float32)
    for i in range(count):
        state = base.sample_pose(rng)
        renderer = base._renderers[rng.integers(len(base._renderers))]
        frames[i] = cv2.resize(renderer.render_pose(state, rng.uniform(0., 60.)), net.INPUT, interpolation=cv2.INTER_AREA)
        mask = (renderer.render_gate_mask(state, 10 ** 6)[..., 0] > 0).astype(np.float32)
        masks[i] = np.rint(255 * cv2.resize(mask, net.INPUT, interpolation=cv2.INTER_AREA))
        pixels, visible = gate_corners_in_image(state, width, height)
        size = np.linalg.norm(pixels[:, 0] - pixels[:, 2], axis=1)
        keep = visible & (size[:, None] >= MIN_SIZE)
        corners[i][keep] = pixels[keep]
    return frames, masks, corners


def make_data(count, workers):
    chunk = 250
    jobs = [(5000 + i, min(chunk, count - i * chunk)) for i in range((count + chunk - 1) // chunk)]
    with Pool(workers, initializer=base.init_worker) as pool:
        parts = pool.map(render, jobs)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def heatmaps(corners, agnostic=False):
    """Gaussian heatmaps (B, 4, H, W), or (B, 1, H, W) merged over corner ids, from (B, gates, 4, 2) pixel corners (NaN where
    a corner is not labeled)."""
    width, height = net.INPUT
    xs, ys = torch.arange(width)[None, :], torch.arange(height)[:, None]
    px, py = corners[..., 0][..., None, None], corners[..., 1][..., None, None]
    g = torch.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2 * SIGMA ** 2))
    heat = torch.nan_to_num(g, nan=0.).max(dim=1).values
    return heat.max(dim=1, keepdim=True).values if agnostic else heat


def corner_score(model, frames, corners, tolerance=3.):
    """Precision, recall and mean pixel error of detected corners against the labeled ones (same corner id)."""
    true_positive = detected = labeled = 0
    errors = []
    with torch.no_grad():
        for i in range(0, len(frames), 128):
            heat = torch.sigmoid(model(net.to_tensor(frames[i:i + 128]))[:, 1:])
            for k in range(len(heat)):
                peaks = net.corner_peaks(heat[k], .3)
                truth = corners[i + k]
                detected += len(peaks)
                labeled += int(np.isfinite(truth[..., 0]).sum())
                for corner, x, y, _ in peaks:
                    candidates = truth.reshape(-1, 2) if heat.shape[1] == 1 else truth[:, int(corner)]
                    candidates = candidates[np.isfinite(candidates[:, 0])]
                    if len(candidates):
                        distance = np.hypot(candidates[:, 0] - x, candidates[:, 1] - y).min()
                        if distance <= tolerance:
                            true_positive += 1
                            errors.append(distance)
    return true_positive / max(detected, 1), true_positive / max(labeled, 1), float(np.mean(errors)) if errors else float("nan")


def train(frames, masks, corners, epochs, out, init, agnostic=False):
    torch.set_num_threads(os.cpu_count())
    generator = torch.Generator().manual_seed(1)
    order = torch.randperm(len(frames), generator=generator)
    cut = int(.95 * len(frames))
    train_index, val_index = order[:cut], order[cut:]
    x_all, m_all = net.to_tensor(frames), torch.from_numpy(masks).float().div(255.)
    c_all = torch.from_numpy(corners)
    model = net.GateNet(outputs=2 if agnostic else 5)
    if init:
        state = torch.load(init, map_location="cpu")
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head")}, strict=False)
        model.head.weight.data[0] = state["head.weight"][0]
        model.head.bias.data[0] = state["head.bias"][0]
    optimizer = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (cut // 48)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    start = time.time()
    for epoch in range(epochs):
        model.train()
        shuffled = train_index[torch.randperm(cut, generator=generator)]
        for i in range(cut // 48):
            batch = shuffled[i * 48:(i + 1) * 48]
            x = base.augment(x_all[batch], generator)
            logits = model(x)
            mask_target, heat_target = m_all[batch], heatmaps(c_all[batch], agnostic)
            probability = torch.sigmoid(logits[:, 0])
            dice = 1 - (2 * (probability * mask_target).sum() + 1) / (probability.sum() + mask_target.sum() + 1)
            mask_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:, 0], mask_target, pos_weight=torch.tensor(3.)) + dice
            heat = torch.sigmoid(logits[:, 1:])
            heat_loss = ((1 + 30 * heat_target) * (heat - heat_target) ** 2).mean() * 100
            loss = mask_loss + heat_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        precision, recall, error = corner_score(model, frames[val_index.numpy()], corners[val_index.numpy()])
        print(f"epoch {epoch + 1}/{epochs}  loss {loss.item():.3f}  corners precision {precision:.3f} recall {recall:.3f} "
              f"mean error {error:.2f} px (160x120)  {time.time() - start:.0f} s", flush=True)
        torch.save(model.state_dict(), out)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--init", type=Path, help="checkpoint whose shared layers and mask channel to start from")
    parser.add_argument("--agnostic", action="store_true", help="one corner heatmap that does not name the corner")
    parser.add_argument("--data", type=Path, help="reuse rendered samples from this .data.npz")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = args.data or args.out.with_suffix(".data.npz")
    if data.exists():
        loaded = np.load(data)
        frames, masks, corners = loaded["frames"], loaded["masks"], loaded["corners"]
    else:
        start = time.time()
        frames, masks, corners = make_data(args.samples, args.workers)
        np.savez_compressed(data, frames=frames, masks=masks, corners=corners)
        print(f"rendered {len(frames)} samples in {time.time() - start:.0f} s; labeled corners per frame "
              f"{np.isfinite(corners[..., 0]).sum() / len(frames):.1f}", flush=True)
    train(frames, masks, corners, args.epochs, args.out, args.init, args.agnostic)


if __name__ == "__main__":
    main()
