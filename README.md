# DOSE-SAM3

**Beyond Support Adaptation: A Light Text Adapter for Few-Shot Segmentation with SAM3**

DOSE (Dual-Offset Semantic Estimation) is a lightweight text-side adapter for Few-Shot Segmentation (FSS) with SAM3. It applies a zero-initialized residual MLP to the text embeddings output by the SAM3 text encoder, enabling segmentation from class-name text prompts **without any support images or online fine-tuning**.

## Method

```
text prompt ──> SAM3 text encoder ──> [32, 1, 256] ──> BlockA ──> SAM3 decoder ──> masks
                                                   (x + α·Δ, Δ = A(x) - x)
```

- **BlockA**: `LN → Linear(256→512) → GELU → Linear(512→256) → +x` (residual), fc2 zero-initialized. ~263K params (0.03% of SAM3).
- **Zero-init**: at training start Δ=0, model behaves identically to vanilla SAM3.
- **Training**: on base-class episodes with grounding BCE loss (support unused).
- **Inference (0-shot)**: only the class-name text prompt is needed — no support images, no online fine-tuning, no new-class annotations.
- **Support adaptation (optional, 1-shot / 5-shot)**: if support pairs are available, a single offset `Δ` is fitted per episode on top of the adapter output; every model and adapter weight stays frozen (see below).

## Optional: 1-shot / 5-shot support adaptation

DOSE needs no support image. When a few support pairs *are* available, the same
text embedding can be refined per episode by one additive offset while nothing
in the network is updated:

```
Z = A(T) + Δ,          Δ ∈ R^{32×256},   Δ ≡ 0 at initialisation
L(Δ) = (1/n) Σ_i min_c [ BCE + soft Dice ]( mask_c(T + Δ), M_i )
```

- `Δ` is fitted on the `n` support pairs (`n = 1` → 1-shot, `n = 5` → 5-shot), starting from `Δ = 0`.
- Optimiser: Adam, `lr = 0.02`, at most 50 steps; the class weights, the adapter and the encoder are frozen, so the only trainable quantity is the `32 × 256` offset.
- Every 10 steps the support mIoU is measured and the best-scoring `Δ` is kept. **Step 0 (`Δ = 0`, i.e. exactly the 0-shot model) is itself a candidate**, so support fitting is a strict refinement of DOSE: it can fall back to the 0-shot prediction but never silently degrade it.
- The query image is forwarded once with the selected `Δ`; the offset is discarded afterwards and never written to disk (32 KiB per episode while it exists).
- `n` support pairs share one objective, so the 5-shot offset is the average constraint over five annotations rather than five independent offsets — the direction barely changes, the variance of the fitted offset drops.

### Run support adaptation

```bash
python eval_nshot.py \
    --checkpoint /path/to/sam3.pt \
    --pascal_root /path/to/VOC2012 \
    --lists_dir ./lists \
    --dataset pascal --fold 0 \
    --episodes 200 --shots 1 --steps 50 --lr 0.02 \
    --load_adapters ./adapters_A \
    --out nshot_pascal_fold0.csv
```

`--shots 5` gives the 5-shot variant. The CSV reports both the 0-shot IoU (`dose`) and
the adapted IoU (`nshot`) for the *same* episode, so the gain is paired; `sup_iou`,
`step` and `dnorm` record how the fit went. Add `--no_adapter` to fit the offset on the
frozen vanilla SAM3 embedding instead, which isolates the offset from the adapter.

## Installation

1. Clone this repo and set up SAM3 dependencies.
2. Follow the [SAM3 official repo](https://github.com/facebookresearch/sam3) for model weights and environment setup.
3. Prepare the FSS data (PASCAL-5i / COCO-20i) and place the split lists under `lists/`.

Dependencies: `torch`, `numpy`, `PIL`, `tqdm`, `iopath` (see `requirements.txt`).

## Usage

### Train + Evaluate DOSE

```bash
python FSS_sam3_seed.py \
    --checkpoint /path/to/sam3.pt \
    --pascal_root /path/to/VOC2012 \
    --coco_root /path/to/MSCOCO2014 \
    --lists_dir ./lists \
    --dataset both \
    --device cuda \
    --epochs 1 --episodes_per_epoch 200 --lr_outer 3e-4 --seed 42 \
    --test_episodes 1000 \
    --save_adapters ./adapters_A
```

### Evaluate with saved adapters

```bash
python FSS_sam3_seed.py \
    --checkpoint /path/to/sam3.pt \
    --pascal_root /path/to/VOC2012 \
    --coco_root /path/to/MSCOCO2014 \
    --lists_dir ./lists \
    --dataset both \
    --device cuda \
    --load_adapters ./adapters_A
```

## Key Files

| File | Description |
|---|---|
| `sam3/model/text_adapter_seed.py` | BlockA adapter definition (core contribution) |
| `sam3/model/sam3_image_processor_seed.py` | Processor with text-adapter injection |
| `FSS_sam3_seed.py` | Main train/evaluate script (0-shot) |
| `eval_nshot.py` | Optional 1-shot / 5-shot support adaptation (`Z = A(T) + Δ`) |

## License

- `sam3/` — from Meta AI's [SAM3](https://github.com/facebookresearch/sam3), under the SAM License (see [`sam3/LICENSE`](sam3/LICENSE)), **except** `sam3/model/text_adapter_seed.py` and `sam3/model/sam3_image_processor_seed.py`, which are DOSE's original contributions released under MIT.
- Everything else (the DOSE adapter and experiment code) — [MIT License](LICENSE).
