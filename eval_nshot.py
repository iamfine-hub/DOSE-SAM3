#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""1-shot / 5-shot support adaptation for DOSE-SAM3.

DOSE itself is 0-shot. When a few support pairs are available, a single
per-episode offset is fitted on top of the adapted text embedding while every
model and adapter weight stays frozen:

    Z = A(T) + Δ,        Δ ∈ R^{32×256},   Δ ≡ 0 at initialisation

    L(Δ) = (1/n) Σ_i min_c BCE( mask_c(T + Δ), M_i )

Adam, lr = 0.02, at most --steps (default 50) steps. Every 10 steps the support
mIoU is measured and the best-scoring Δ is kept; step 0 (Δ = 0, i.e. exactly the
0-shot model) is itself a candidate, so the fit is a strict refinement of DOSE.
The query image is forwarded once with the selected Δ. Nothing is written to
disk except the per-episode CSV.

Usage:
    python eval_nshot.py --checkpoint /path/sam3.pt --dataset pascal --fold 0 \
        --episodes 200 --shots 1 --steps 50 --lr 0.02 \
        --lists_dir ./lists --pascal_root /path/VOC2012 \
        --load_adapters ./adapters_A --out nshot_fold0.csv
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from FSS_sam3_seed import (
    best_mask_from_result,
    clean_path,
    get_class_name,
    get_fold_classes,
    load_mask,
    load_sub_class_file_list,
    resolve_path,
)

SEQ_LEN, DIM = 32, 256


# ------------------------------------------------------------------ data

def build_pool(lists_dir, dataset, fold, args):
    """{class_id: [(image_abs, mask_abs), ...]} for the test classes of `fold`."""
    _, test_classes = get_fold_classes(dataset, fold)
    val_list = os.path.join(lists_dir, dataset, "fss_list", "val",
                            f"sub_class_file_list_{fold}.txt")
    if not os.path.exists(val_list):
        raise SystemExit(f"missing list: {val_list}")
    sub = load_sub_class_file_list(val_list)

    pool = {}
    for cid in test_classes:
        pairs = []
        for img_rel, mask_rel in sub.get(cid, []):
            img_rel, mask_rel = clean_path(img_rel), clean_path(mask_rel)
            ip = resolve_path(img_rel, dataset, args)
            mp = resolve_path(mask_rel, dataset, args)
            if os.path.exists(ip) and os.path.exists(mp):
                pairs.append((ip, mp))
        if pairs:
            pool[cid] = pairs
    return pool


# ------------------------------------------------------- model / adapter

def load_model(args):
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.text_adapter_seed import TextAdapterSEED

    model = build_sam3_image_model(
        bpe_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        device=args.device,
        eval_mode=True,
        checkpoint_path=args.checkpoint,
        load_from_HF=False,
    )
    for p in model.parameters():
        p.requires_grad = False

    adapter = TextAdapterSEED().to(args.device)
    if args.no_adapter:
        print("  adapter: identity (zero-init fc2 = vanilla SAM3)")
    else:
        path = os.path.join(args.load_adapters, f"adapter_A_fold{args.fold}.pt")
        if not os.path.exists(path):
            raise SystemExit(f"adapter not found: {path}")
        adapter.block_a.load_state_dict(torch.load(path, map_location=args.device))
        print(f"  adapter: {path}")
    adapter.eval()
    return model, adapter


# ------------------------------------------------------------- inference

def forward(processor, image, class_name, delta=None, grad=False):
    """Text -> A(T) (+ Δ) -> grounding.  `delta` is (32, 256) or None."""
    state = processor.set_image(image)
    processor._encode_text(class_name, state)
    lang = state["backbone_out"]["language_features"]
    adapted = processor.adapter.forward_A(lang)
    if delta is not None:
        adapted = adapted + delta.unsqueeze(1)
    state["backbone_out"]["language_features"] = adapted
    if grad:
        return processor._forward_grounding_grad(state)
    return processor._forward_grounding(state)


def masks_of(state):
    """(C, H, W) sigmoid probabilities of the grounding head's candidates."""
    probs = state.get("masks_logits", None)
    if probs is None or probs.numel() == 0:
        return None
    while probs.dim() > 3:          # (C, 1, 1, H, W) -> (C, H, W)
        probs = probs.squeeze(1)
    return probs


def to_logit_space(p):
    """The processor stores sigmoid probabilities; BCE-with-logits needs logits."""
    if float(p.min()) >= 0.0 and float(p.max()) <= 1.0:
        p = p.clamp(1e-6, 1.0 - 1e-6)
        return torch.logit(p)
    return p


def per_query_loss(lg, gt):
    """[Q,H,W] -> [Q]: per-candidate BCE + soft Dice (Eq. 4 of the paper)."""
    bce = F.binary_cross_entropy_with_logits(
        lg, gt.expand_as(lg), reduction="none").mean(dim=(1, 2))
    p = torch.sigmoid(lg)
    inter = (p * gt).sum(dim=(1, 2))
    dice = 1.0 - (2.0 * inter + 1.0) / (p.sum(dim=(1, 2)) + gt.sum() + 1.0)
    return bce + dice


def best_support_iou(state, gt):
    """Support IoU of the highest-scoring candidate (only used for selection)."""
    masks = state.get("masks", None)
    scores = state.get("scores", None)
    if masks is None or len(masks) == 0:
        return 0.0
    idx = 0
    if scores is not None and scores.numel() > 1:
        idx = int(torch.argmax(scores.reshape(-1)))
    pred = masks[idx].squeeze().bool().cpu().numpy()
    if pred.shape != gt.shape:
        pred = np.array(Image.fromarray(pred).resize(
            (gt.shape[1], gt.shape[0]), Image.NEAREST))
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def support_objective(processor, adapter, supports, class_name, cid, delta):
    """(1/n) Σ_i min_c [BCE + soft Dice](mask_c, GT_i) — Eq. (4), as in the paper."""
    losses = []
    for img, raw in supports:
        gt = torch.from_numpy((raw == cid) & (raw != 255)).to(delta.device).float()
        state = forward(processor, img, class_name, delta=delta, grad=True)
        probs = masks_of(state)
        if probs is None:
            continue
        losses.append(per_query_loss(to_logit_space(probs), gt).min())
    if not losses:
        return None
    return torch.stack(losses).mean()


def support_score(processor, supports, class_name, cid, delta):
    """Mean support IoU of the candidates, with the offset currently set."""
    with torch.no_grad():
        return float(np.mean([
            best_support_iou(forward(processor, img, class_name, delta=delta),
                             (raw == cid))
            for img, raw in supports
        ]))


def fit_delta(processor, adapter, supports, class_name, cid, steps, lr, device):
    """Zero-init Δ, Adam, keep the Δ with the best support IoU (step 0 included)."""
    delta = torch.zeros(SEQ_LEN, DIM, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    best_score = support_score(processor, supports, class_name, cid, None)
    best_delta = torch.zeros_like(delta).detach()
    best_step = 0
    used = 0

    for step in range(1, steps + 1):
        loss = support_objective(processor, adapter, supports, class_name, cid, delta)
        if loss is None or not torch.isfinite(loss):
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        used = step

        if step % 10 == 0 or step == steps:
            score = support_score(processor, supports, class_name, cid,
                                  delta.detach())
            if score > best_score:
                best_score = score
                best_delta = delta.detach().clone()
                best_step = step

    return best_delta, best_score, best_step, used


def predict(processor, adapter, image, class_name, delta):
    """Query inference with a fixed offset (Δ ≡ 0 reuses the plain 0-shot path)."""
    if delta is None or float(delta.abs().max()) == 0.0:
        return processor.predict_query(image, class_name)
    original = adapter.forward_A
    adapter.forward_A = lambda x, d=delta: original(x) + d.unsqueeze(1)
    try:
        return processor.predict_query(image, class_name)
    finally:
        adapter.forward_A = original


def iou(pred, gt, valid):
    if pred is None:
        return 0.0
    p = np.logical_and(pred, valid)
    g = np.logical_and(gt, valid)
    union = np.logical_or(p, g).sum()
    return float(np.logical_and(p, g).sum()) / float(union) if union > 0 else 0.0


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description="DOSE-SAM3 1-shot / 5-shot support adaptation")
    ap.add_argument("--dataset", default="pascal", choices=["pascal", "coco"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--lists_dir", default="./lists")
    ap.add_argument("--pascal_root", default="")
    ap.add_argument("--coco_root", default="")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--load_adapters", default="./adapters_A")
    ap.add_argument("--no_adapter", action="store_true",
                    help="fit the offset on the frozen vanilla embedding instead")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, adapter = load_model(args)
    from sam3.model.sam3_image_processor_seed import Sam3ProcessorSEED
    processor = Sam3ProcessorSEED(model, adapter, device=args.device,
                                  confidence_threshold=0.0)

    pool = build_pool(args.lists_dir, args.dataset, args.fold, args)
    if not pool:
        raise SystemExit("empty pool")
    print(f"fold {args.fold}: {len(pool)} classes, "
          f"{sum(len(v) for v in pool.values())} pairs")

    rng = random.Random(args.seed)
    fields = ["dataset", "fold", "cls", "cls_name", "ep", "seed", "shots",
              "dose", "nshot", "sup_iou", "step", "dnorm", "sec"]
    done, t0 = 0, time.time()

    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for ep in tqdm(range(args.episodes), desc=f"fold{args.fold}"):
            cid = rng.choice(sorted(pool.keys()))
            name = get_class_name(args.dataset, cid)
            pairs = pool[cid]
            if len(pairs) < args.shots + 1:
                continue
            picked = rng.sample(pairs, args.shots + 1)
            support_paths = picked[:args.shots]
            qimg_path, qmask_path = picked[args.shots]

            supports = [(Image.open(sup_img).convert("RGB"),
                         np.array(Image.open(sup_mask)))
                        for sup_img, sup_mask in support_paths]
            qimg = Image.open(qimg_path).convert("RGB")
            gt, valid = load_mask(qmask_path, cid)

            t_ep = time.time()
            res0 = processor.predict_query(qimg, name)
            pred0 = best_mask_from_result(res0, gt.shape)
            iou0 = iou(pred0, gt, valid)

            delta, sup_iou, best_step, _ = fit_delta(
                processor, adapter, supports, name, cid,
                args.steps, args.lr, args.device)

            res1 = predict(processor, adapter, qimg, name, delta)
            pred1 = best_mask_from_result(res1, gt.shape)
            iou1 = iou(pred1, gt, valid)

            writer.writerow(dict(
                dataset=args.dataset, fold=args.fold, cls=cid, cls_name=name,
                ep=ep, seed=args.seed, shots=args.shots,
                dose=f"{iou0:.6f}", nshot=f"{iou1:.6f}",
                sup_iou=f"{sup_iou:.6f}", step=best_step,
                dnorm=f"{float(delta.norm()):.4f}",
                sec=f"{time.time() - t_ep:.1f}",
            ))
            fh.flush()
            done += 1

    print(f"done {done} episodes in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
