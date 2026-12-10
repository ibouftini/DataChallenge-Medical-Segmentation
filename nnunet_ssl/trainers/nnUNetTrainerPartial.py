"""
nnU-Net v2 trainer for the Raidium partially-labelled CT challenge.

* Marginal CE + Dice loss driven by annotated_labels.json (per-slice set A of fully-annotated classes):
    - pixel with label y in A, y>0 : CE on y
    - pixel with label 0           : -log( P(bg) + sum_{c not in A} P(c) )   (an unannotated organ may hide in "background")
    - pixel with label y>0, y not in A : ignored
    - Dice: only classes in A (an annotated-but-absent class still penalises false positives)
* No flips (left/right organs are different classes), rotation limited to +-15 deg.
* Online "pseudo dice" is computed only over annotated classes of each slice.
* Optional SSL initialisation: env SSL_CKPT=/path/ssl_last.pth (from 01_ssl_pretrain.py); weights are copied
  wherever name+shape match (the segmentation heads are re-initialised).
* Env knobs: NNUNET_EPOCHS (300), NNUNET_ITERS (250), NNUNET_VAL_ITERS (50), NNUNET_LR (0.01), NNUNET_WARMUP (10), NNUNET_ANN_JSON.
"""
import json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnunetv2.paths import nnUNet_raw
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context


class PartialLabelLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        self.ann = None  # (B, C) bool, set by the trainer before every step; column 0 is False

    def forward(self, logits, target):
        ann = self.ann
        B, C = logits.shape[:2]
        y = target[:, 0].long()
        logp = F.log_softmax(logits.float(), 1)
        p = logp.exp()

        yc = y.clamp(min=0)
        y_ann = ann.gather(1, yc.view(B, -1)).view_as(y)            # is the pixel's class annotated?
        ignore = (y < 0) | ((y > 0) & ~y_ann)
        valid = ~ignore

        notann = (~ann).float(); notann[:, 0] = 0
        p_marg = p[:, 0] + (p * notann[:, :, None, None]).sum(1)     # bg OR any non-annotated class
        nll_fg = -logp.gather(1, yc[:, None])[:, 0]
        nll_bg = -torch.log(p_marg.clamp_min(1e-7))
        ce = torch.where(y == 0, nll_bg, nll_fg)
        ce = (ce * valid).sum() / valid.sum().clamp(min=1)

        # soft dice, batch-level per class, restricted to samples where the class is annotated
        v = valid.float()
        p_y = p.gather(1, yc[:, None])[:, 0] * v
        flat = yc.view(B, -1)
        inter = torch.zeros(B, C, device=logits.device).scatter_add_(1, flat, p_y.view(B, -1))
        tcnt = torch.zeros(B, C, device=logits.device).scatter_add_(1, flat, v.view(B, -1))
        pcnt = (p * v[:, None]).sum((2, 3))
        a = ann.float()
        num = (a * 2 * inter).sum(0)
        den = (a * (pcnt + tcnt)).sum(0)
        use = a.sum(0) > 0
        use[0] = False
        dice = (num + self.smooth) / (den + self.smooth)
        dloss = (1 - dice[use]).mean() if use.any() else logits.sum() * 0
        return ce + dloss


class nnUNetTrainerPartial(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("NNUNET_EPOCHS", 300))
        self.num_iterations_per_epoch = int(os.environ.get("NNUNET_ITERS", 250))
        self.initial_lr = float(os.environ.get("NNUNET_LR", 1e-2))
        self.warmup_epochs = int(os.environ.get("NNUNET_WARMUP", 10))
        self.num_val_iterations_per_epoch = int(os.environ.get("NNUNET_VAL_ITERS", 50))
        path = os.environ.get("NNUNET_ANN_JSON") or os.path.join(
            nnUNet_raw, self.plans_manager.dataset_name, "annotated_labels.json")
        with open(path) as f:
            self.annotated = json.load(f)                       # case id -> [class ids]
        self.n_cls = len(self.label_manager.all_labels)
        self._marginal = None

    # ---- augmentation: anatomy-preserving ----------------------------------------------------------
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rot, dummy, init_ps, _ = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        r = 15.0 / 360 * 2 * np.pi
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import get_patch_size
        init_ps = get_patch_size(self.configuration_manager.patch_size, (-r, r), (-r, r), (-r, r), (0.85, 1.25))
        self.inference_allowed_mirroring_axes = None
        return (-r, r), dummy, init_ps, None

    # ---- loss ---------------------------------------------------------------------------------------
    def _build_loss(self):
        self._marginal = PartialLabelLoss()
        if self.enable_deep_supervision:
            scales = self._get_deep_supervision_scales()
            w = np.array([1 / (2 ** i) for i in range(len(scales))])
            w[-1] = 0
            return DeepSupervisionWrapper(self._marginal, w / w.sum())
        return self._marginal

    def _ann_from_batch(self, batch):
        ann = torch.zeros(len(batch["keys"]), self.n_cls, dtype=torch.bool)
        for b, k in enumerate(batch["keys"]):
            for c in self.annotated[k]:
                ann[b, c] = True
        return ann.to(self.device)

    def train_step(self, batch):
        self._marginal.ann = self._ann_from_batch(batch)
        return super().train_step(batch)

    def validation_step(self, batch):
        ann = self._ann_from_batch(batch)
        self._marginal.ann = ann
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            l = self.loss(output, target)
        if self.enable_deep_supervision:
            output, target = output[0], target[0]
        pred = output.argmax(1)
        y = target[:, 0].long()
        B, C = ann.shape
        yc = y.clamp(min=0)
        valid = ~((y < 0) | ((y > 0) & ~ann.gather(1, yc.view(B, -1)).view_as(y)))
        tp, fp, fn = [], [], []
        for c in range(1, C):
            m = ann[:, c].view(B, 1, 1) & valid
            pc, tc = (pred == c) & m, (y == c) & m
            tp.append((pc & tc).sum().item()); fp.append((pc & ~tc).sum().item()); fn.append((~pc & tc).sum().item())
        return {"loss": l.detach().cpu().numpy(), "tp_hard": np.array(tp), "fp_hard": np.array(fp), "fn_hard": np.array(fn)}

    # ---- optimiser: SGD + linear warm-up + poly ------------------------------------------------------
    def configure_optimizers(self):
        opt = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                              momentum=0.99, nesterov=True)
        trainer = self

        class WarmPoly:
            def __init__(s):
                s.opt = opt
            def step(s, epoch):
                lr = trainer.initial_lr * (1 - epoch / trainer.num_epochs) ** 0.9
                lr *= min(1.0, (epoch + 1) / max(1, trainer.warmup_epochs))
                for g in s.opt.param_groups:
                    g["lr"] = lr
        return opt, WarmPoly()

    # ---- SSL weights --------------------------------------------------------------------------------
    def initialize(self):
        was = self.was_initialized
        super().initialize()
        ck = os.environ.get("SSL_CKPT")
        if ck and not was:
            sd = torch.load(ck, map_location="cpu", weights_only=False)["network_weights"]
            sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
            net = self.network
            net = net.module if hasattr(net, "module") else net
            net = net._orig_mod if hasattr(net, "_orig_mod") else net
            own = net.state_dict()
            ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            net.load_state_dict(ok, strict=False)
            self.print_to_log_file(f"SSL init from {ck}: loaded {len(ok)}/{len(own)} tensors "
                                   f"(skipped: {sorted(set(own) - set(ok))[:6]} ...)")
