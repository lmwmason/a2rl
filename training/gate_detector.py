"""Gate-frame segmentation from a single RGB frame: a small U-Net on 160x120 input."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

INPUT = (160, 120)  # width, height


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class GateNet(nn.Module):
    """Output channel 0 is the gate-frame mask. Channels 1-4 are per-corner heatmaps (5 outputs); a single channel 1 is a
    corner heatmap that does not say which corner it is (2 outputs)."""

    def __init__(self, width=16, outputs=1):
        super().__init__()
        self.outputs = outputs
        self.down1, self.down2, self.bottom = block(3, width), block(width, 2 * width), block(2 * width, 4 * width)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2), block(4 * width, 2 * width)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2), block(2 * width, width)
        self.head = nn.Conv2d(width, outputs, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.bottom(F.max_pool2d(b, 2))
        b = self.dec2(torch.cat([self.up2(c), b], 1))
        a = self.dec1(torch.cat([self.up1(b), a], 1))
        out = self.head(a)
        return out[:, 0] if self.outputs == 1 else out


def to_tensor(frames):
    """uint8 (N, 120, 160, 3) RGB to the normalized network input."""
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div(255.) - .5


def load(path):
    state = torch.load(path, map_location="cpu")
    model = GateNet(outputs=state["head.weight"].shape[0])
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def detect(model, rgb):
    """Gate probability for one RGB frame of any size, returned at the frame's resolution."""
    import cv2

    height, width = rgb.shape[:2]
    small = cv2.resize(rgb, INPUT, interpolation=cv2.INTER_AREA)
    out = model(to_tensor(small[None]))
    probability = torch.sigmoid(out if model.outputs == 1 else out[:, 0])[0].numpy()
    return cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def detect_corners(model, rgb, threshold=.3):
    """Corner detections from one RGB frame: rows of (corner id, x, y, score) in input-network pixels (160x120)."""
    import cv2

    small = cv2.resize(rgb, INPUT, interpolation=cv2.INTER_AREA)
    heat = torch.sigmoid(model(to_tensor(small[None]))[:, 1:])
    return corner_peaks(heat[0], threshold)


def corner_peaks(heat, threshold=.3):
    """Local maxima of (4, H, W) corner heatmaps, refined by a 3x3 probability-weighted centroid."""
    heat = torch.as_tensor(heat)
    peaks = (heat == F.max_pool2d(heat[None], 5, 1, 2)[0]) & (heat > threshold)
    rows = []
    for corner, y, x in peaks.nonzero().tolist():
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, heat.shape[1]), max(x - 1, 0), min(x + 2, heat.shape[2])
        patch = heat[corner, y0:y1, x0:x1]
        ys, xs = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
        rows.append((corner, float((patch * xs).sum() / patch.sum()), float((patch * ys).sum() / patch.sum()),
                     float(heat[corner, y, x])))
    return np.array(rows, dtype=np.float64).reshape(-1, 4)
