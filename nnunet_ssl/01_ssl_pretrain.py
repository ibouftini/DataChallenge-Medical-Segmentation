"""
Step 2 - self-supervised pre-training (masked image modelling) of the *exact* nnU-Net
ResEnc U-Net that will be fine-tuned, on ALL 2500 slices (2000 train + 500 test, no labels).

Why masked reconstruction (MAE/SparK-style) and not MoCo/SimCLR:
  * dense pixel-level objective -> pre-trains the decoder too, which a segmentation net needs;
  * CT slices all look alike, so instance-discrimination negatives are weak/noisy and need huge batches;
  * nnssl (Wald et al. 2025) found MAE-style pre-training of ResEnc U-Nets the most reliable for segmentation.
Plain input masking is used (InstanceNorm U-Net, no BN statistics to leak). Loss = L1+L2 on masked pixels only.

Run AFTER `nnUNetv2_plan_and_preprocess ... -pl nnUNetPlannerResEncM` so that plans.json exists
(architecture and CT intensity statistics are read from it => identical net + identical normalisation).
"""
import argparse, glob, json, math, os, time
import cv2, numpy as np, torch, torch.nn.functional as F
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager


def load_images(pool):
    fs = sorted(glob.glob(os.path.join(pool, "*.png")))
    assert fs, f"no png in {pool}"
    return np.stack([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fs]).astype(np.float32)


def augment(x, g):
    """x: (B,1,H,W) normalised. Mild geometric + intensity aug on GPU. No flips (left/right is anatomy)."""
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device, generator=g) * 2 - 1) * math.radians(15)
    sc = 1 / (0.85 + 0.3 * torch.rand(B, device=x.device, generator=g))
    tx, ty = [(torch.rand(B, device=x.device, generator=g) * 2 - 1) * 0.08 for _ in range(2)]
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1),
                      torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    x = F.grid_sample(x - lo, grid, padding_mode="zeros", align_corners=False) + lo
    x = x * (1 + 0.15 * (torch.rand(B, 1, 1, 1, device=x.device, generator=g) * 2 - 1)) \
        + 0.1 * (torch.rand(B, 1, 1, 1, device=x.device, generator=g) * 2 - 1)
    return x + 0.03 * torch.randn_like(x)


def random_mask(B, H, W, patch, ratio, dev):
    """1 = masked. Independent random patch grid per sample."""
    h, w = H // patch, W // patch
    k = int(h * w * ratio)
    r = torch.rand(B, h * w, device=dev).argsort(1).argsort(1) < k
    m = r.view(B, 1, h, w).float()
    return F.interpolate(m, scale_factor=patch, mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True, help="nnUNetResEncUNetMPlans.json of Dataset501")
    ap.add_argument("--config", default="2d")
    ap.add_argument("--pool", required=True, help="dir with all train+test pngs (from step 0: work_dir/all_images)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=400, help="1 epoch = one pass over the 2500 slices")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--mask_ratio", type=float, default=0.6)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    pm = PlansManager(a.plans)
    cm = pm.get_configuration(a.config)
    fp = pm.plans["foreground_intensity_properties_per_channel"]["0"]
    lo, hi, mean, std = fp["percentile_00_5"], fp["percentile_99_5"], fp["mean"], fp["std"]
    print(f"CT norm from fingerprint: clip[{lo:.1f},{hi:.1f}] mean={mean:.1f} std={std:.1f}")

    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                 cm.network_arch_init_kwargs_req_import, 1, 1,
                                 allow_init=True, deep_supervision=False).to(dev)
    print(f"params: {sum(p.numel() for p in net.parameters())/1e6:.1f}M")

    imgs = torch.from_numpy(load_images(a.pool))[:, None]            # (N,1,256,256) raw 0..255
    imgs = ((imgs.clamp(lo, hi) - mean) / std)
    N, _, H, W = imgs.shape
    print(f"pool: {N} images {H}x{W}")
    imgs = imgs.to(dev)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    steps_per_ep = N // a.bs
    total, warm = a.epochs * steps_per_ep, 5 * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    amp = dev == "cuda"
    bf16 = amp and torch.cuda.is_bf16_supported(including_emulation=False)
    adt = torch.bfloat16 if bf16 else torch.float16          # T4/P100 (Kaggle): fp16 + GradScaler
    scaler = torch.amp.GradScaler(enabled=amp and not bf16)
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(N, device=dev)
        run = 0.0
        for b in range(steps_per_ep):
            x = augment(imgs[perm[b * a.bs:(b + 1) * a.bs]], g)
            m = random_mask(x.shape[0], H, W, a.patch, a.mask_ratio, dev)
            with torch.autocast(dev, dtype=adt, enabled=amp):
                out = net(x * (1 - m))
                if isinstance(out, (list, tuple)):
                    out = out[0]
            d = (out.float() - x)
            loss = ((d.abs() + d ** 2) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            run += loss.item()
        print(f"ep {ep+1}/{a.epochs} loss {run/steps_per_ep:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
        if (ep + 1) % 25 == 0 or ep + 1 == a.epochs:
            torch.save({"network_weights": net.state_dict(), "epoch": ep + 1, "config": a.config}, os.path.join(a.out, "ssl_last.pth"))
            net.eval()
            with torch.no_grad():
                x = imgs[:6]; m = random_mask(6, H, W, a.patch, a.mask_ratio, dev)
                o = net(x * (1 - m)); o = o[0] if isinstance(o, (list, tuple)) else o
                rec = (o.float() * m + x * (1 - m))
                row = lambda t: torch.cat(list(((t.clamp(-3, 3) + 3) / 6 * 255).byte().cpu()[:, 0]), 1).numpy()
                cv2.imwrite(os.path.join(a.out, f"recon_ep{ep+1:04d}.png"), np.concatenate([row(x), row(x * (1 - m)), row(rec)], 0))
    print("saved", os.path.join(a.out, "ssl_last.pth"))


if __name__ == "__main__":
    main()
