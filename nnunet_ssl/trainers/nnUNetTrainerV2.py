"""
nnU-Net v2 trainer, version 2 for the Raidium partially-labelled CT challenge.

What is new compared with nnUNetTrainerPartial (every item has an env switch, see bottom):
 1. CoordNet: 4 extra input channels computed from the slice itself
      [abs x, abs y, x relative to the body bounding box, y relative to the body bounding box]
    -> explicit absolute position + body-centred position (the sign of the 3rd channel says "left/right of the
       midline", which is what separates paired organs: both lungs / kidneys look alike but sit on opposite sides).
 2. Class-aware sampling + class-weighted CE: slices that contain rare classes are drawn more often.
 3. Positive-only pseudo-labels: label y of a pseudo slice is trusted for classes in pos[k]; everything else is
    treated as "unknown" (marginal loss), so pseudo slices never teach "this is background".
 4. Milder augmentation: no blur / low-resolution simulation, scale 0.9-1.1, rotation +-15 deg, no flips.
 5. Lower LR for the (SSL-initialised) encoder, linear warm-up, poly decay.
 6. Wall-clock budget: after epoch 1 the number of epochs is cut so that training fits NNUNET_TIME_BUDGET_MIN.
 7. SSL / previous-stage initialisation (SSL_CKPT or INIT_CKPT): copies every tensor whose name+shape match; the
    first conv of a 1-channel checkpoint is zero-padded to the extra coordinate channels.
 Final nnU-Net validation is skipped (we validate with 03_predict.py + 04_evaluate.py, which know about CoordNet).
"""
import json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as base_mod
from nnunetv2.paths import nnUNet_raw
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.utilities.helpers import dummy_context
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform

N_COORD = 4


# --------------------------------------------------------------------------------------------------------------
# network wrapper
# --------------------------------------------------------------------------------------------------------------
def make_coords(x: torch.Tensor) -> torch.Tensor:
    """x: (B,1,H,W) CT-normalised slice (air = clipped minimum). Returns (B,4,H,W) float32."""
    x = x.detach().float()
    B, _, H, W = x.shape
    body = ((x > x.amin(dim=(1, 2, 3), keepdim=True) + 0.15) & (x.abs() > 1e-6)).float()   # |x|=0 -> zero padding
    body = (F.avg_pool2d(body, 5, 1, 2) > 0.5).float()

    def extent(has, L):
        has = has.float()
        first = has.argmax(1).float()
        last = (L - 1 - has.flip(1).argmax(1)).float()
        ok = has.sum(1) > 3
        first = torch.where(ok, first, torch.zeros_like(first))
        last = torch.where(ok, last, torch.full_like(last, L - 1))
        return (first + last) / 2, ((last - first) / 2).clamp(min=8)

    cx, sx = extent(body[:, 0].sum(1) > 3, W)     # columns containing body
    cy, sy = extent(body[:, 0].sum(2) > 3, H)     # rows containing body
    X = torch.arange(W, device=x.device).float().view(1, 1, 1, W).expand(B, 1, H, W)
    Y = torch.arange(H, device=x.device).float().view(1, 1, H, 1).expand(B, 1, H, W)
    xr = ((X - cx.view(B, 1, 1, 1)) / sx.view(B, 1, 1, 1)).clamp(-2, 2)
    yr = ((Y - cy.view(B, 1, 1, 1)) / sy.view(B, 1, 1, 1)).clamp(-2, 2)
    return torch.cat([X / (W - 1) * 2 - 1, Y / (H - 1) * 2 - 1, xr, yr], 1)


class CoordNet(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    @property
    def decoder(self):            # nnU-Net toggles deep supervision through network.decoder
        return self.net.decoder

    @property
    def encoder(self):
        return self.net.encoder

    def forward(self, x):
        return self.net(torch.cat([x, make_coords(x).to(x.dtype)], 1))


def load_matching(net: nn.Module, ckpt_path: str, log=print) -> int:
    """Copy every tensor whose name and shape match. 1-channel first convs are zero-padded to 1+N_COORD."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get("network_weights", sd)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    own = net.state_dict()
    ok, padded = {}, 0
    for k, v in own.items():
        cands = [k, k[4:]] if k.startswith("net.") else [k]
        for c in cands:
            if c not in sd:
                continue
            w = sd[c]
            if w.shape == v.shape:
                ok[k] = w
            elif w.ndim == 4 and v.ndim == 4 and w.shape[0] == v.shape[0] and w.shape[2:] == v.shape[2:] \
                    and w.shape[1] == 1 and v.shape[1] == 1 + N_COORD:
                z = torch.zeros_like(v); z[:, :1] = w; ok[k] = z; padded += 1
            break
    net.load_state_dict(ok, strict=False)
    log(f"init from {ckpt_path}: loaded {len(ok)}/{len(own)} tensors ({padded} zero-padded input convs); "
        f"not loaded e.g. {sorted(set(own) - set(ok))[:4]}")
    return len(ok)


# --------------------------------------------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------------------------------------------
class PartialLabelLoss(nn.Module):
    """
    ann[b,c]: class c is FULLY annotated on slice b (mask complete, absent => truly absent)
    pos[b,c]: class c's labelled pixels on slice b are trusted, but the mask may be incomplete (pseudo labels)
    pixel y=0          -> -log(P(bg) + sum_{c not annotated} P(c))
    pixel y in ann|pos -> weighted CE on y
    pixel y not in either -> ignored
    Dice only over fully annotated classes.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        self.ann = None
        self.pos = None
        self.cw = None      # (C,) class weights for the CE of foreground pixels

    def forward(self, logits, target):
        ann, pos = self.ann, self.pos
        B, C = logits.shape[:2]
        y = target[:, 0].long()
        logp = F.log_softmax(logits.float(), 1)
        p = logp.exp()
        yc = y.clamp(min=0)
        y_ok = (ann | pos).gather(1, yc.view(B, -1)).view_as(y)
        valid = ~((y < 0) | ((y > 0) & ~y_ok))

        notann = (~ann).float(); notann[:, 0] = 0
        nll_bg = -torch.log((p[:, 0] + (p * notann[:, :, None, None]).sum(1)).clamp_min(1e-7))
        nll_fg = -logp.gather(1, yc[:, None])[:, 0]
        if self.cw is not None:
            nll_fg = nll_fg * self.cw.to(nll_fg.device)[yc]
        ce = (torch.where(y == 0, nll_bg, nll_fg) * valid).sum() / valid.sum().clamp(min=1)

        v = valid.float()
        flat = yc.view(B, -1)
        p_y = p.gather(1, yc[:, None])[:, 0] * v
        inter = torch.zeros(B, C, device=logits.device).scatter_add_(1, flat, p_y.view(B, -1))
        tcnt = torch.zeros(B, C, device=logits.device).scatter_add_(1, flat, v.view(B, -1))
        pcnt = (p * v[:, None]).sum((2, 3))
        a = ann.float()
        num, den = (a * 2 * inter).sum(0), (a * (pcnt + tcnt)).sum(0)
        use = a.sum(0) > 0
        use[0] = False
        dice = (num + self.smooth) / (den + self.smooth)
        dloss = (1 - dice[use]).mean() if use.any() else logits.sum() * 0
        return ce + dloss


# --------------------------------------------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------------------------------------------
def _f(name, default):
    return type(default)(os.environ.get(name, default))


class nnUNetTrainerV2(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = _f("NNUNET_EPOCHS", 300)
        self.num_iterations_per_epoch = _f("NNUNET_ITERS", 250)
        self.num_val_iterations_per_epoch = _f("NNUNET_VAL_ITERS", 25)
        self.initial_lr = _f("NNUNET_LR", 1e-2)
        self.warmup_epochs = _f("NNUNET_WARMUP", 5)
        self.enc_lr_mult = _f("ENC_LR_MULT", 0.3)
        self.budget_min = _f("NNUNET_TIME_BUDGET_MIN", 0.0)
        self.pseudo_share = _f("PSEUDO_SHARE", 0.4)
        self.cw_power = _f("CLASS_W_POWER", 0.3)
        self.samp_power = _f("SAMPLING_POWER", 0.5)
        self.use_coord = _f("USE_COORD", 1) == 1
        self.configuration_manager.configuration["batch_size"] = _f("NNUNET_BS", 24)
        base = os.path.join(nnUNet_raw, self.plans_manager.dataset_name)
        self.annotated = json.load(open(os.environ.get("NNUNET_ANN_JSON") or os.path.join(base, "annotated_labels.json")))
        pj = os.path.join(base, "pos_labels.json")
        self.pos_labels = json.load(open(pj)) if os.path.isfile(pj) else {}
        self.n_cls = len(self.label_manager.all_labels)
        self._marginal = None

    # ---- network ---------------------------------------------------------------------------------------------
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        use = os.environ.get("USE_COORD", "1") == "1"
        net = nnUNetTrainer.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels + (N_COORD if use else 0),
            num_output_channels, enable_deep_supervision)
        return CoordNet(net) if use else net

    def initialize(self):
        was = self.was_initialized
        super().initialize()
        ck = os.environ.get("INIT_CKPT") or os.environ.get("SSL_CKPT")
        if ck and not was:
            net = self.network
            net = net._orig_mod if hasattr(net, "_orig_mod") else net
            load_matching(net, ck, self.print_to_log_file)

    # ---- loss / batches ---------------------------------------------------------------------------------------
    def _build_loss(self):
        self._marginal = PartialLabelLoss()
        if self.enable_deep_supervision:
            w = np.array([1 / (2 ** i) for i in range(len(self._get_deep_supervision_scales()))])
            w[-1] = 0
            return DeepSupervisionWrapper(self._marginal, w / w.sum())
        return self._marginal

    def _batch_sets(self, batch):
        B = len(batch["keys"])
        ann = torch.zeros(B, self.n_cls, dtype=torch.bool)
        pos = torch.zeros(B, self.n_cls, dtype=torch.bool)
        for b, k in enumerate(batch["keys"]):
            for c in self.annotated.get(k, []):
                ann[b, c] = True
            for c in self.pos_labels.get(k, []):
                pos[b, c] = True
        return ann.to(self.device), pos.to(self.device)

    def train_step(self, batch):
        self._marginal.ann, self._marginal.pos = self._batch_sets(batch)
        return super().train_step(batch)

    def validation_step(self, batch):
        ann, pos = self._batch_sets(batch)
        self._marginal.ann, self._marginal.pos = ann, pos
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            l = self.loss(output, target)
        if self.enable_deep_supervision:
            output, target = output[0], target[0]
        pred, y = output.argmax(1), target[:, 0].long()
        B, C = ann.shape
        valid = ~((y < 0) | ((y > 0) & ~ann.gather(1, y.clamp(min=0).view(B, -1)).view_as(y)))
        tp, fp, fn = [], [], []
        for c in range(1, C):
            m = ann[:, c].view(B, 1, 1) & valid
            pc, tc = (pred == c) & m, (y == c) & m
            tp.append((pc & tc).sum().item()); fp.append((pc & ~tc).sum().item()); fn.append((~pc & tc).sum().item())
        return {"loss": l.detach().cpu().numpy(), "tp_hard": np.array(tp), "fp_hard": np.array(fp),
                "fn_hard": np.array(fn)}

    # ---- split: add pseudo cases to the training keys ----------------------------------------------------------
    def do_split(self):
        tr, val = super().do_split()
        ids = self.dataset_class.get_identifiers(self.preprocessed_dataset_folder)
        extra = [i for i in ids if i.startswith("pseudo") and i not in tr]
        if extra:
            self.print_to_log_file(f"adding {len(extra)} pseudo-labelled cases to the training set")
        return list(tr) + extra, val

    # ---- class-aware sampling ----------------------------------------------------------------------------------
    def get_dataloaders(self):
        orig, calls, me = base_mod.nnUNetDataLoader, [0], self

        def factory(data, *a, **kw):
            calls[0] += 1
            if calls[0] == 1:                                  # first call = training loader
                kw["sampling_probabilities"] = me._sampling_probs(data)
            return orig(data, *a, **kw)

        base_mod.nnUNetDataLoader = factory
        try:
            return super().get_dataloaders()
        finally:
            base_mod.nnUNetDataLoader = orig

    def _sampling_probs(self, ds):
        ids = ds.identifiers                                    # sorted, same order the loader uses
        present = {}
        for k in ids:
            if k.startswith("pseudo"):
                continue
            loc = ds.load_case(k)[3]["class_locations"]
            present[k] = [int(c) for c, v in loc.items() if int(c) > 0 and len(v) > 0]
        n = np.zeros(self.n_cls)
        for cl in present.values():
            for c in cl:
                n[c] += 1
        med = max(1.0, np.median(n[n > 0])) if (n > 0).any() else 1.0
        cw = np.ones(self.n_cls)
        cw[n > 0] = np.clip((med / n[n > 0]) ** self.cw_power, 1.0, 3.0)
        self._marginal.cw = torch.tensor(cw, dtype=torch.float32)
        w = np.array([max([n[c] ** -self.samp_power for c in present[k]] or [0.0]) if k in present else 0.0 for k in ids])
        is_p = np.array([k.startswith("pseudo") for k in ids])
        p = np.zeros(len(ids))
        lab = ~is_p
        if lab.any():
            wl = w[lab] / max(w[lab].sum(), 1e-9)
            p[lab] = 0.5 / lab.sum() + 0.5 * wl                 # half uniform, half class-aware
            p[lab] *= (1 - self.pseudo_share) if is_p.any() else 1.0
        if is_p.any():
            p[is_p] = (self.pseudo_share if lab.any() else 1.0) / is_p.sum()
        p /= p.sum()
        self.print_to_log_file(f"sampling: {int(lab.sum())} labelled + {int(is_p.sum())} pseudo cases; "
                               f"rarest classes (n slices): {sorted([(int(n[c]), c) for c in range(1, self.n_cls) if n[c] > 0])[:6]}; "
                               f"class weights max {cw.max():.2f}")
        return p

    # ---- augmentation ------------------------------------------------------------------------------------------
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        _, dummy, _, _ = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        r = 15.0 / 360 * 2 * np.pi
        ps = get_patch_size(self.configuration_manager.patch_size, (-r, r), (-r, r), (-r, r), (0.9, 1.1))
        self.inference_allowed_mirroring_axes = None
        return (-r, r), dummy, ps, None

    @staticmethod
    def get_training_transforms(*args, **kwargs):
        t = nnUNetTrainer.get_training_transforms(*args, **kwargs)
        keep = []
        for tr in t.transforms:
            inner = getattr(tr, "transform", None)
            if isinstance(inner, (GaussianBlurTransform, SimulateLowResolutionTransform)):
                continue                                         # blur / low-res make edges noisy
            if isinstance(tr, SpatialTransform):
                tr.scaling, tr.p_scaling, tr.p_rotation = (0.9, 1.1), 0.3, 0.3
            keep.append(tr)
        return ComposeTransforms(keep)

    # ---- optimiser: SGD, encoder LR multiplier, warm-up + poly ---------------------------------------------------
    def configure_optimizers(self):
        enc, rest = [], []
        for n, p in self.network.named_parameters():
            (enc if ".encoder." in "." + n or n.startswith("encoder.") else rest).append(p)
        mult = self.enc_lr_mult if (os.environ.get("INIT_CKPT") or os.environ.get("SSL_CKPT")) else 1.0
        groups = [{"params": rest, "mult": 1.0}] + ([{"params": enc, "mult": mult}] if enc else [])
        opt = torch.optim.SGD(groups, self.initial_lr, weight_decay=self.weight_decay, momentum=0.99, nesterov=True)
        trainer = self

        class WarmPoly:
            def step(s, epoch):
                lr = trainer.initial_lr * (1 - epoch / trainer.num_epochs) ** 0.9
                lr *= min(1.0, (epoch + 1) / max(1, trainer.warmup_epochs))
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("mult", 1.0)
        return opt, WarmPoly()

    # ---- run loop with wall-clock budget ------------------------------------------------------------------------
    def run_training(self):
        self.on_train_start()
        t0, first = time.time(), self.current_epoch
        while self.current_epoch < self.num_epochs:
            self.on_epoch_start()
            self.on_train_epoch_start()
            outs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(outs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                vouts = [self.validation_step(next(self.dataloader_val)) for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(vouts)
            self.on_epoch_end()
            if self.budget_min > 0 and self.current_epoch == first + 1:
                ep_s = time.time() - t0
                n = max(first + 5, int(first + self.budget_min * 60 / ep_s))
                if n < self.num_epochs:
                    self.print_to_log_file(f"time budget {self.budget_min:.0f} min, {ep_s:.0f} s/epoch -> num_epochs {self.num_epochs} -> {n}")
                    self.num_epochs = n
        self.on_train_end()

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.print_to_log_file("final nnU-Net validation skipped (use 03_predict.py + 04_evaluate.py)")
