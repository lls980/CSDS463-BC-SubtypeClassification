"""Train a Luminal vs non-Luminal classifier on CMMD with patient-level 5-fold cross-validation.

Input modes (what the CNN sees):
    whole   the whole preprocessed breast (1520 x 912 canvas), resized to --whole-size
    center  a square crop around the centre of the breast, resized to 224  (placeholder ROI / control)
    random  a square crop at a random position inside the breast, resized to 224 (control)
    roi     a square crop around a box from --roi-csv (heatmap-guided ROI), plus --margin, resized to 224
    fusion  both 'whole' and 'roi': two DenseNet121-CBAM branches, pooled features concatenated -> linear head;
            each branch also has its own head, trained with an auxiliary loss (--aux-weight)
    whole_hm  'whole' plus the FPN-MIL heatmap as a second input channel (soft guidance instead of a hard crop);
            heatmaps come from scripts/prepare_heatmap_channel.py (--heatmap-npz). The first convolution gets a second
            input channel initialised to zero, so training starts from exactly the whole-image model.

Backbone: DenseNet121-CBAM with a 1-channel input, built exactly like Luo et al. (molsub-main/model.py).
For each test fold k, fold (k+1) % 5 is used for model selection (best validation AUC) and the other 3 for training.
CC and MLO predictions of the same patient are averaged, and AUC is computed per patient.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\train_classifier.py --mode whole  --run whole_v1
    .venv\\Scripts\\python.exe scripts\\train_classifier.py --mode center --run center_v1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external' / 'molsub-main'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mob_cbam import add_cbam_for_densenet  # noqa: E402
from utils import convert_three_to_one_channel  # noqa: E402
from eval_utils import summarize, fmt  # noqa: E402
from preprocess_cmmd import imread_unicode  # noqa: E402


# ----------------------------------------------------------------------------------------------- data
def content_box(r):
    """Breast area on the padded PNG canvas: (x0, y0, x1, y1)."""
    return 0, 0, int(r.content_w), int(r.content_h)


def square_crop(img, cx, cy, side):
    """Square crop centred at (cx, cy), zero-padded where it leaves the image."""
    half = side // 2
    padded = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    cx = int(round(np.clip(cx, 0, img.shape[1]))) + half  # keep the centre on the image (jitter can push it off)
    cy = int(round(np.clip(cy, 0, img.shape[0]))) + half
    return padded[cy - half: cy - half + side, cx - half: cx - half + side]


class CMMDDataset(torch.utils.data.Dataset):
    def __init__(self, df, mode, args, train):
        self.df = df.reset_index(drop=True)
        self.mode, self.args, self.train = mode, args, train
        self.rng = np.random.default_rng(args.seed)
        self.roi = None
        if mode in ('roi', 'fusion'):
            self.roi = pd.read_csv(args.roi_csv).set_index('png')
        # Cache images in RAM (1,498 images; downsized for 'whole', full resolution for crops; both for 'fusion')
        self.cache, self.cache_whole = [], []
        h, w = args.whole_size
        self.hm = None
        if mode == 'whole_hm':
            z = np.load(ROOT / args.heatmap_npz, allow_pickle=False)
            idx = {p: n for n, p in enumerate(z['png'])}
            maps = z['maps']
            assert maps.shape[1:] == (h, w), f'heatmap size {maps.shape[1:]} != --whole-size {(h, w)}'
            self.hm = [maps[idx[p]] for p in self.df.png]
        for r in self.df.itertuples():
            img = imread_unicode(ROOT / r.png)
            small = (cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                     if mode in ('whole', 'fusion', 'whole_hm') else None)
            self.cache.append(small if mode in ('whole', 'whole_hm') else img)
            if mode == 'fusion':
                self.cache_whole.append(small)

    def __len__(self):
        return len(self.df)

    def crop(self, i):
        r = self.df.iloc[i]
        img = self.cache[i]
        x0, y0, x1, y1 = content_box(r)
        side = self.args.crop_size
        if self.mode == 'center':
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        elif self.mode == 'random':
            # fixed per image at test time so the control is reproducible
            g = self.rng if self.train else np.random.default_rng(self.args.seed + i)
            cx = g.uniform(x0 + side / 2, max(x0 + side / 2, x1 - side / 2))
            cy = g.uniform(y0 + side / 2, max(y0 + side / 2, y1 - side / 2))
        else:  # roi / fusion
            b = self.roi.loc[r.png]
            bw, bh = b.x_max - b.x_min, b.y_max - b.y_min
            if self.args.roi_size == 'box':  # box + margin (Luo et al.)
                side = int(max(bw, bh) + 2 * self.args.margin)
            cx, cy = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2  # 'fixed': --crop-size around the box centre
        if self.train:  # small positional jitter
            j = 0.05 * side
            cx += self.rng.uniform(-j, j)
            cy += self.rng.uniform(-j, j)
        out = square_crop(img, cx, cy, int(side))
        s = self.args.input_size
        return cv2.resize(out, (s, s), interpolation=cv2.INTER_AREA)

    def affine(self, img):
        """Small random rotation / scale / shift (zero fill), for --aug strong."""
        h, w = img.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), self.rng.uniform(-10, 10), self.rng.uniform(0.9, 1.1))
        m[:, 2] += self.rng.uniform(-0.04, 0.04, 2) * (w, h)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    def __getitem__(self, i):
        y = int(self.df.luminal.iloc[i])
        if self.mode == 'fusion':
            return (self.to_tensor(self.cache_whole[i]), self.to_tensor(self.crop(i))), y, i
        if self.mode == 'whole_hm':
            return self.to_tensor(self.cache[i], self.hm[i]), y, i
        return self.to_tensor(self.cache[i] if self.mode == 'whole' else self.crop(i)), y, i

    def to_tensor(self, img, hm=None):
        """hm (optional): heatmap channel, flipped together with the image but not brightness-augmented."""
        if self.train and self.args.aug == 'strong':
            img = self.affine(img)
        img = img.astype(np.float32) / 255.0
        if hm is not None:
            hm = hm.astype(np.float32) / 255.0
        if self.train:
            if self.rng.random() < 0.5:
                img = img[::-1, :]  # vertical flip (chest wall stays on the left)
                if hm is not None:
                    hm = hm[::-1, :]
            a, b = self.rng.uniform(0.85, 1.15), self.rng.uniform(-0.08, 0.08)
            img = np.clip(img * a + b, 0, 1)
            if self.args.aug == 'strong':
                img = img ** self.rng.uniform(0.8, 1.25)  # gamma
                if self.rng.random() < 0.5:
                    img = np.clip(img + self.rng.normal(0, 0.02, img.shape).astype(np.float32), 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(img))[None]
        if hm is not None:
            x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(hm))[None]], 0)
        return (x - 0.5) / 0.25


# ---------------------------------------------------------------------------------------------- model
def build_model(pretrained=True, in_ch=1):
    """DenseNet121-CBAM, 1-channel input, as in molsub-main/model.py (model_type='densenet121-cbam').
    in_ch=2 adds a heatmap channel to the first convolution with zero weights (starts as the 1-channel model)."""
    w = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.densenet121(weights=w)
    net = convert_three_to_one_channel(net)
    if in_ch == 2:
        c1 = net.features.conv0
        c2 = nn.Conv2d(2, c1.out_channels, c1.kernel_size, c1.stride, c1.padding, bias=False)
        with torch.no_grad():
            c2.weight.zero_()
            c2.weight[:, :1].copy_(c1.weight)
        net.features.conv0 = c2
    net = add_cbam_for_densenet(net)
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier.in_features, 2))
    return net


class FusionNet(nn.Module):
    """Whole-image branch + ROI branch (two DenseNet121-CBAM); pooled 1024-d features concatenated -> linear head."""

    def __init__(self):
        super().__init__()
        self.whole, self.roi = build_model(), build_model()
        n = self.whole.classifier[1].in_features
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * n, 2))

    @staticmethod
    def embed(net, x):  # same as torchvision DenseNet.forward without the classifier
        return torch.flatten(F.adaptive_avg_pool2d(F.relu(net.features(x)), 1), 1)

    def forward(self, x, aux=False):
        fw, fr = self.embed(self.whole, x[0]), self.embed(self.roi, x[1])
        out = self.head(torch.cat([fw, fr], 1))
        if aux:  # per-branch logits for the auxiliary loss
            return out, self.whole.classifier(fw), self.roi.classifier(fr)
        return out

    def load_branches(self, whole_ckpt, roi_ckpt, device):
        """Start from trained single-branch models; the head starts as the average of their logits."""
        self.whole.load_state_dict(torch.load(whole_ckpt, map_location=device))
        self.roi.load_state_dict(torch.load(roi_ckpt, map_location=device))
        lw, lr = self.whole.classifier[1], self.roi.classifier[1]
        with torch.no_grad():
            self.head[1].weight.copy_(torch.cat([lw.weight, lr.weight], 1) / 2)
            self.head[1].bias.copy_((lw.bias + lr.bias) / 2)


def to_dev(x, device):
    return [t.to(device) for t in x] if isinstance(x, (list, tuple)) else x.to(device)


def frozen_modules(net, level):
    if isinstance(net, FusionNet):
        if level == 'branches':  # only the fusion head is trained
            for p in list(net.whole.parameters()) + list(net.roi.parameters()):
                p.requires_grad = False
            return [net.whole, net.roi]
        return frozen_modules(net.whole, level) + frozen_modules(net.roi, level)
    """Pretrained early layers to freeze. The CBAM modules added after each dense block stay trainable."""
    f = net.features
    mods = []
    if level in ('block1', 'block2'):
        mods += [f.conv0, f.norm0, f.denseblock1[0], f.transition1]
    if level == 'block2':
        mods += [f.denseblock2[0], f.transition2]
    for m in mods:
        for p in m.parameters():
            p.requires_grad = False
    return mods


def set_train(net, frozen):
    net.train()
    for m in frozen:  # keep BatchNorm statistics of frozen layers fixed
        m.eval()


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    probs, idxs = [], []
    for x, _, i in loader:
        with torch.autocast('cuda', enabled=device == 'cuda'):
            p = F.softmax(net(to_dev(x, device)).float(), 1)[:, 1]
        probs.append(p.cpu().numpy())
        idxs.append(i.numpy())
    return np.concatenate(probs), np.concatenate(idxs)


def patient_level(df, probs, idxs):
    d = df.iloc[idxs].assign(prob=probs)
    return d.groupby('patient_id').agg(prob=('prob', 'mean'), luminal=('luminal', 'first')).reset_index()


# ---------------------------------------------------------------------------------------------- train
def run_fold(df, k, args, device, out_dir):
    val_k = (k + 1) % 5
    tr, va, te = df[~df.fold.isin([k, val_k])], df[df.fold == val_k], df[df.fold == k]
    mk = lambda d, train: torch.utils.data.DataLoader(  # noqa: E731
        CMMDDataset(d, args.mode, args, train), batch_size=args.batch_size, shuffle=train, num_workers=0)
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)

    torch.manual_seed(args.seed + k)
    net = (FusionNet() if args.mode == 'fusion' else build_model(in_ch=2 if args.mode == 'whole_hm' else 1)).to(device)
    if args.init_from:  # same fold k of the single-branch runs, so they never saw this test fold
        net.load_branches(*[ROOT / 'results' / r / f'fold{k}_best.pth' for r in args.init_from], device)
    frozen = frozen_modules(net, args.freeze)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=args.weight_decay)
    ema = None
    if args.ema > 0:  # exponential moving average of the weights (and BN buffers), used for validation and test
        ema = torch.optim.swa_utils.AveragedModel(
            net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema), use_buffers=True)
    eval_net = ema.module if ema is not None else net
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    n_pos = tr.luminal.sum()
    cls_w = torch.tensor([len(tr) / (2 * (len(tr) - n_pos)), len(tr) / (2 * n_pos)], dtype=torch.float32, device=device)

    best, best_ep, history = -1, -1, []
    ckpt = out_dir / f'fold{k}_best.pth'
    for ep in range(args.epochs):
        set_train(net, frozen)
        t0, losses = time.time(), []
        for x, y, _ in dl_tr:
            x, y = to_dev(x, device), y.to(device)
            ce = lambda o: F.cross_entropy(o, y, weight=cls_w, label_smoothing=args.label_smoothing)  # noqa: E731
            with torch.autocast('cuda', enabled=device == 'cuda'):
                if args.mode == 'fusion':
                    out, out_w, out_r = net(x, aux=True)
                    loss = ce(out) + args.aux_weight * (ce(out_w) + ce(out_r))
                else:
                    loss = ce(net(x))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update_parameters(net)
            losses.append(loss.item())
        sched.step()
        pv, iv = predict(eval_net, dl_va, device)
        pat = patient_level(va, pv, iv)
        val_auc = roc_auc_score(pat.luminal, pat.prob)
        history.append({'epoch': ep, 'train_loss': float(np.mean(losses)), 'val_auc': val_auc})
        if val_auc > best:
            best, best_ep = val_auc, ep
            torch.save(eval_net.state_dict(), ckpt)
        print(f'  fold {k} ep {ep:02d}  loss {np.mean(losses):.4f}  val AUC {val_auc:.3f}  ({time.time() - t0:.0f}s)',
              flush=True)
        if args.patience and ep - best_ep >= args.patience:
            print(f'  early stop at ep {ep} (no val improvement for {args.patience} epochs)', flush=True)
            break

    eval_net.load_state_dict(torch.load(ckpt, map_location=device))
    pt, it = predict(eval_net, dl_te, device)
    pat = patient_level(te, pt, it).assign(fold=k)
    pd.DataFrame(history).to_csv(out_dir / f'fold{k}_history.csv', index=False)
    print(f'fold {k}: best val AUC {best:.3f} @ ep {best_ep}  ->  test AUC {roc_auc_score(pat.luminal, pat.prob):.3f}',
          flush=True)
    return pat.assign(best_val_auc=best, best_epoch=best_ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['whole', 'center', 'random', 'roi', 'fusion', 'whole_hm'], required=True)
    ap.add_argument('--heatmap-npz', default='data/heatmap_channel_max_512x320.npz',
                    help='--mode whole_hm: output of prepare_heatmap_channel.py')
    ap.add_argument('--run', required=True)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=5e-3)
    ap.add_argument('--whole-size', type=int, nargs=2, default=[512, 320], help='H W for --mode whole')
    ap.add_argument('--crop-size', type=int, default=448, help='square crop side (px on the 1520x912 PNG)')
    ap.add_argument('--input-size', type=int, default=224, help='crops are resized to this side before the CNN')
    ap.add_argument('--margin', type=int, default=100, help='px added around a ROI box (Luo et al. use 100)')
    ap.add_argument('--roi-csv', default=None, help='CSV with png, x_min, y_min, x_max, y_max (PNG coordinates)')
    ap.add_argument('--roi-size', choices=['box', 'fixed'], default='box',
                    help='box: crop = box + --margin; fixed: --crop-size square centred on the box (same size as '
                         'the center/random controls)')
    ap.add_argument('--seed', type=int, default=42)
    # regularisation (defaults reproduce the v1 runs)
    ap.add_argument('--aug', choices=['basic', 'strong'], default='basic',
                    help='basic: vertical flip + brightness/contrast; strong: + rotation/scale/shift, gamma, noise')
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--freeze', choices=['none', 'block1', 'block2', 'branches'], default='none',
                    help='freeze the pretrained stem and the first (or first two) dense blocks; '
                         'branches (--mode fusion): freeze both branches, train only the fusion head')
    ap.add_argument('--init-from', nargs=2, metavar=('WHOLE_RUN', 'ROI_RUN'), default=None,
                    help='--mode fusion: initialise the branches from these runs\' fold<k>_best.pth')
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of the weights, e.g. 0.995 (0 = off)')
    ap.add_argument('--patience', type=int, default=0, help='early stopping patience in epochs (0 = off)')
    ap.add_argument('--aux-weight', type=float, default=0.5,
                    help='--mode fusion: weight of the per-branch auxiliary losses')
    args = ap.parse_args()
    if args.mode in ('roi', 'fusion') and not args.roi_csv:
        ap.error(f'--mode {args.mode} needs --roi-csv')
    if (args.init_from or args.freeze == 'branches') and args.mode != 'fusion':
        ap.error('--init-from and --freeze branches need --mode fusion')
    if args.mode == 'whole_hm' and args.aug == 'strong':
        ap.error('--aug strong is not implemented for the 2-channel --mode whole_hm')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = ROOT / 'results' / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'args.json').write_text(json.dumps(vars(args), indent=2))
    df = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    print(f'{args.run}: mode={args.mode}, {len(df)} images, device={device}', flush=True)

    preds = pd.concat([run_fold(df, k, args, device, out_dir) for k in args.folds])
    preds.to_csv(out_dir / 'test_predictions_patient.csv', index=False)
    m = summarize(preds.luminal, preds.prob)
    g = preds.groupby('fold')
    per_fold = {int(k): roc_auc_score(d.luminal, d.prob) for k, d in g}
    val = {int(k): float(d.best_val_auc.iloc[0]) for k, d in g}
    (out_dir / 'metrics.json').write_text(json.dumps(
        {'pooled': m, 'per_fold_auc': per_fold, 'per_fold_best_val_auc': val,
         'mean_best_val_auc': float(np.mean(list(val.values())))}, indent=2))
    print(f'\n{args.run} pooled over folds {args.folds}: {fmt(m)}')
    print('per-fold test AUC:', {k: round(v, 3) for k, v in per_fold.items()})
    print('per-fold best val AUC:', {k: round(v, 3) for k, v in val.items()})


if __name__ == '__main__':
    main()
