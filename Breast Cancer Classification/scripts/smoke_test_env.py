"""Environment smoke test: read one CMMD subtype image, build Luo et al.'s DenseNet121-CBAM, run one training step on GPU.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\smoke_test_env.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external' / 'molsub-main'))
from mob_cbam import add_cbam_for_densenet  # noqa: E402
from utils import convert_three_to_one_channel  # noqa: E402


def build_densenet121_cbam(num_classes=2):
    """Same construction as MolSub(model_type='densenet121-cbam', input_channel=1) in molsub-main/model.py."""
    net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    net = convert_three_to_one_channel(net)  # average RGB weights of the first conv -> 1 channel
    net = add_cbam_for_densenet(net)
    net.classifier = nn.Linear(net.classifier.in_features, num_classes)
    return net


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('torch', torch.__version__, '| device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')

    row = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images.csv').iloc[0]
    ds = pydicom.dcmread(ROOT / row.path)
    img = ds.pixel_array.astype(np.float32)
    print(f'image {row.patient_id} {row.side}-{row.view}: shape {img.shape}, range {img.min():.0f}-{img.max():.0f}, '
          f'subtype={row.subtype}, luminal={row.luminal}, fold={row.fold}')

    # Placeholder ROI: centre crop of the image (to be replaced by the heatmap-guided ROI later)
    h, w = img.shape
    s = min(h, w) // 2
    crop = img[h // 2 - s // 2: h // 2 + s // 2, w // 2 - s // 2: w // 2 + s // 2] / 255.0
    x = torch.from_numpy(crop)[None, None]
    x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False).repeat(4, 1, 1, 1).to(device)
    y = torch.tensor([int(row.luminal)] * 4, device=device)

    net = build_densenet121_cbam().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    t = time.time()
    loss = F.cross_entropy(net(x), y)
    loss.backward()
    opt.step()
    if device == 'cuda':
        torch.cuda.synchronize()
        print(f'peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
    print(f'one training step OK: loss {loss.item():.4f}, {time.time() - t:.2f}s, '
          f'params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M')


if __name__ == '__main__':
    main()
