"""Shared model loading / inference for scripts 02 and 03 (nnUNetv2_predict cannot load CoordNet)."""
import glob, os
import cv2, numpy as np, torch
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager


def load_model(plans_path, ckpt_path, device="cuda", config="2d"):
    from nnunetv2.training.nnUNetTrainer.variants.partial.nnUNetTrainerV2 import CoordNet, N_COORD
    pm = PlansManager(plans_path); cm = pm.get_configuration(config)
    fp = pm.plans["foreground_intensity_properties_per_channel"]["0"]
    norm = (fp["percentile_00_5"], fp["percentile_99_5"], fp["mean"], fp["std"])
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["network_weights"].items()}
    coord = any(k.startswith("net.") for k in sd)
    n_cls = next(v.shape[0] for k, v in sd.items() if "seg_layers" in k and k.endswith("weight"))
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                 cm.network_arch_init_kwargs_req_import, 1 + (N_COORD if coord else 0), n_cls,
                                 allow_init=False, deep_supervision=False)
    net = CoordNet(net) if coord else net
    net.load_state_dict(sd)
    return net.to(device).eval(), norm, n_cls


def list_images(in_dir, cases=None):
    fs = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    stem = lambda f: os.path.basename(f)[:-4].removesuffix("_0000")
    if cases is not None:
        keep = set(cases); fs = [f for f in fs if stem(f) in keep]
    return fs, [stem(f) for f in fs]


@torch.no_grad()
def probs_batches(net, norm, files, device="cuda", bs=16):
    """yields (batch_files, softmax probs (B,C,H,W) float16 on cpu)"""
    lo, hi, mean, std = norm
    for b in range(0, len(files), bs):
        fb = files[b:b + bs]
        x = np.stack([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fb]).astype(np.float32)
        x = torch.from_numpy((np.clip(x, lo, hi) - mean) / std)[:, None].to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            o = net(x)
        o = o[0] if isinstance(o, (list, tuple)) else o
        yield fb, torch.softmax(o.float(), 1).half().cpu()
