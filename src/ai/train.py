"""Train the lesion segmenter.

    # everything that has lesion masks: real BUSI + synthetic phantoms mixed per epoch
    python -m src.ai.train --data all --busi-root path/to/Dataset_BUSI_with_GT

    # synthetic only / BUSI only
    python -m src.ai.train --data synthetic
    python -m src.ai.train --data busi --busi-root path/to/Dataset_BUSI_with_GT

Only BUSI (and the synthetic phantoms) carry lesion masks.  The Zenodo raw-RF
datasets have no segmentation labels, so they are used to test the pipeline, not
to train this model.

-------------------------------------------------------------------------------------------------
In plain words
-------------------------------------------------------------------------------------------------
This teaches the AI network (the U-Net) to mark lumps ("lesions") in ultrasound pictures. It is done
beforehand, not while the scanner runs. It writes a "checkpoint" (the saved weights, by default
models/tinyunet.pt), which the live pipeline then loads.

  * Weights: the many adjustable numbers inside the network.
  * Mask: the answer sheet, white on lump pixels.  Segmentation: marking every pixel of a lump.
  * BUSI: real breast ultrasound pictures.  Synthetic phantoms: fake pictures made by a program.

Training repeats: show the model a few pictures (a "batch"), compare its guesses with the masks, get
one number saying how wrong it was (the "loss"), and nudge the weights to lower it. One pass through
the training pictures is an "epoch".

The pictures are kept in separate groups:
  * training set   - the weights learn from these;
  * validation set - never learned from; used after each epoch to choose the best version;
  * test set       - looked at once, at the very end, for an honest score.
Without this, a model could look good just by memorising its training pictures ("overfitting").
A synthetic-only run has a training and a validation set, but no test set.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src.ai.data import BUSI, SyntheticLesions
from src.ai.model import TinyUNet, n_params


# One half of the loss. Dice score = 2 x overlap / (size of guess + size of truth): 1 = perfect,
# 0 = no overlap. "Soft" means it uses the probabilities directly instead of a yes/no mask, so a tiny
# change in a weight changes the result a tiny bit, which training needs. Loss = 1 - Dice.
#   logits, target: (N, 1, H, W) = (pictures in the batch, 1 channel, rows, columns).
#   "Logits" are the network's raw scores; sigmoid turns them into probabilities 0..1.
def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    # sum((1, 2, 3)) adds up each picture separately, giving N numbers.
    inter = (p * target).sum((1, 2, 3))
    # eps avoids 0 divided by 0 when there is no lump and none is guessed. mean() averages over the batch.
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


# Measures how good the model is without changing it (no_grad: no training bookkeeping).
@torch.no_grad()
def evaluate(model, loader, device):
    """Mean Dice / IoU per image (empty-vs-empty counts as perfect).

    IoU is a stricter cousin of Dice: overlap divided by the total area covered by guess or truth.
    """
    # "eval" mode: the network behaves as in real use, not as in training.
    model.eval()
    d, io = [], []          # one Dice and one IoU per picture
    # x: pictures (N, 1, H, W); y: their true masks, same shape. `loader` hands them out batch by batch.
    for x, y in loader:
        # Probability above 0.5 = "lump". pred: (N, 1, H, W) of True/False.
        pred = (torch.sigmoid(model(x.to(device))) > 0.5).cpu()
        # Score one picture at a time; p (guess) and g (truth) are each (1, H, W).
        for p, g in zip(pred, y):
            p, g = p.bool(), g.bool()
            # No lump there and none marked: that is a perfect answer.
            if g.sum() == 0 and p.sum() == 0:
                d.append(1.0); io.append(1.0); continue
            # inter = number of pixels marked in both. 1e-9 avoids dividing by zero.
            inter = (p & g).sum().item()
            d.append(2 * inter / (p.sum().item() + g.sum().item() + 1e-9))
            io.append(inter / ((p | g).sum().item() + 1e-9))
    return float(np.mean(d)), float(np.mean(io))


# Cuts the BUSI pictures into the three groups. val_frac and test_frac are shares (0.15 = 15%).
# Returns (training set, validation set, test set).
def split_busi(root, val_frac, seed, test_frac=0.15):
    """Deterministic image-level split into train / validation / test.

    Validation picks the best epoch; test is looked at only once, at the end, so its score is
    not flattered by that choice.  NOTE: BUSI has no patient IDs, so images of the same
    patient can land on different sides -> the scores are still somewhat optimistic."""
    full = BUSI(root)                   # only used to count the pictures
    # Shuffle the picture numbers using a fixed seed (starting point for random numbers): the order is
    # random, but the same on every run.
    idx = np.random.default_rng(seed).permutation(len(full))
    # nt = how many go to test, nv = how many go to validation (at least 1 of each).
    nt = max(1, int(test_frac * len(full)))
    nv = max(1, int(val_frac * len(full)))
    # First nt numbers -> test, next nv -> validation, all the rest -> training. Only the training
    # pictures get augmentation (random flips and brightness changes).
    return (BUSI(root, augment=True, indices=idx[nt + nv:]),
            BUSI(root, augment=False, indices=idx[nt:nt + nv]),
            BUSI(root, augment=False, indices=idx[:nt]))


def main(argv=None):
    # ---------- settings that can be typed on the command line ----------
    ap = argparse.ArgumentParser()
    # Which pictures to learn from, and where the BUSI folder is.
    ap.add_argument("--data", choices=["synthetic", "busi", "all"], default="synthetic")
    ap.add_argument("--busi-root", default="data/raw/busi")
    ap.add_argument("--n", type=int, default=1500, help="synthetic samples per epoch pool")
    ap.add_argument("--busi-fraction", type=float, default=0.5,
                    help="with --data all: share of each epoch drawn from BUSI (oversampled)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    # epochs = passes through the pictures; batch = pictures per training step;
    # lr = learning rate, how big each nudge to the weights is.
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from, e.g. models/tinyunet.pt")
    # workers = helper processes that prepare pictures while the model trains.
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="models/tinyunet.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", type=int, default=16,
                    help="network width: 8 = about 120k weights, 16 = about 480k")
    ap.add_argument("--no-amp", action="store_true",
                    help="train with 32-bit maths (GTX 16xx cards give NaN losses with 16-bit)")
    a = ap.parse_args(argv)

    # Fix PyTorch's random choices (starting weights, picture order) so runs are comparable. The random
    # changes to BUSI pictures are not covered by this.
    torch.manual_seed(a.seed)
    # Use the GPU if there is one. amp = "automatic mixed precision": on a GPU, use 16-bit numbers where
    # it is safe, which saves time and memory.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp

    # ---------- choose the training and validation pictures ----------
    # vals collects the validation sets by name ("busi" and/or "synthetic").
    vals = {}                                   # name -> loader
    if a.data == "synthetic":
        train_ds = SyntheticLesions(a.n, seed=1)
        # A different seed gives different pictures from the training ones. No mirroring, and always
        # enhanced (cleaned), like the pictures in the real pipeline.
        vals["synthetic"] = SyntheticLesions(max(100, a.n // 8), seed=2, augment=False, enhance_prob=1.0)
        sampler = None
    else:
        # BUSI is used: split it. The test part (busi_te) is set aside until the very end.
        busi_tr, busi_va, busi_te = split_busi(a.busi_root, a.val_frac, a.seed)
        vals["busi"] = busi_va
        if a.data == "busi":
            train_ds, sampler = busi_tr, None
        else:
            # "all": join real and fake training pictures into one long list.
            syn = SyntheticLesions(a.n, seed=1)
            train_ds = ConcatDataset([busi_tr, syn])
            # A "sampler" decides which pictures are picked in each epoch. Each picture gets a chance of
            # being picked (a "sampling weight", nothing to do with the network's weights), set so
            # that BUSI as a group gets busi_fraction of the picks and synthetic the rest.
            w_b = a.busi_fraction / len(busi_tr)
            w_s = (1 - a.busi_fraction) / len(syn)
            weights = [w_b] * len(busi_tr) + [w_s] * len(syn)
            # num_samples = picks per epoch. replacement=True: a picture can be picked more than once,
            # so in any one epoch some pictures repeat and others are skipped.
            sampler = WeightedRandomSampler(weights, num_samples=int(max(len(busi_tr) / a.busi_fraction, a.n)), replacement=True)
            # Also report a score on synthetic pictures; BUSI still decides which version is best.
            vals["synthetic"] = SyntheticLesions(150, seed=2, augment=False, enhance_prob=1.0)

    # A DataLoader gathers pictures into batches. Training: shuffled (or picked by the sampler), and a
    # last, incomplete batch is dropped. pin_memory speeds up copying to the GPU.
    # One training batch is x: (batch, 1, 256, 128) pictures and y: the masks, same shape.
    nw = a.workers
    kw = dict(num_workers=nw, persistent_workers=nw > 0, pin_memory=amp)
    tl = DataLoader(train_ds, a.batch, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    # One loader per validation set, 16 pictures at a time.
    vls = {k: DataLoader(v, 16, num_workers=nw) for k, v in vals.items()}

    # ---------- the model and the tools that adjust it ----------
    # A new network with random weights, moved to the CPU or GPU.
    model = TinyUNet(base=a.base).to(device)
    # "Fine-tuning": start from previously saved weights instead of random ones.
    if a.init:
        st = torch.load(a.init, map_location=device, weights_only=True)
        model.load_state_dict(st["state"] if "state" in st else st)
        print("initialised from", a.init)
    # A "gradient" says, for each weight, which way to nudge it to lower the loss, and how strongly the
    # loss reacts. The "optimiser" (AdamW) is the rule that turns gradients into weight changes.
    # weight_decay gently pulls weights towards 0, which discourages overfitting.
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    # The "scheduler" changes the learning rate during the run: it starts small, rises to --lr, then
    # falls to nearly zero ("one cycle"). It counts batches: epochs x batches per epoch.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl))
    # With 16-bit numbers, very small gradients can turn into 0. The "scaler" multiplies them up and
    # divides again before the weights change. Without amp it does nothing.
    scaler = torch.amp.GradScaler(enabled=amp)
    sizes = {k: len(v) for k, v in vals.items()}
    print(f"TinyUNet params: {n_params(model):,}  device={device}  amp={amp}  train batches/epoch={len(tl)}  val={sizes}")

    # Which validation score decides what "best" means: real pictures (BUSI) if used, else synthetic.
    key = "busi" if "busi" in vls else "synthetic"      # model selection metric
    # best = best score so far (starts at -1, so the first epoch is always saved);
    # hist = one record of numbers per epoch.
    best, hist = -1.0, []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ========== the training loop ==========
    for ep in range(a.epochs):                  # one turn = one epoch
        model.train()                           # "train" mode (evaluate() had switched to "eval")
        t0, tot = time.time(), 0.0              # stopwatch, and running total of the loss
        for x, y in tl:                         # one turn = one batch
            # 1. Move the pictures x and the true masks y to the CPU/GPU.
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # 2. "Forward pass": the model guesses. lg = logits, same shape as y.
            #    autocast lets the GPU use 16-bit numbers where safe.
            with torch.autocast(device.type, enabled=amp):
                lg = model(x)
            lg = lg.float()                     # back to 32-bit for an accurate loss
            # 3. The loss: how wrong was the guess? Two parts added together:
            #    - binary cross-entropy: judges every pixel on its own and punishes confident wrong
            #      answers hard ("with_logits" applies the sigmoid inside, in a numerically safer way);
            #    - soft Dice (above): judges the overlap of the shape as a whole, so that small lumps
            #      still count among the many background pixels.
            loss = F.binary_cross_entropy_with_logits(lg, y) + soft_dice_loss(lg, y)
            # 4. Throw away the gradients of the previous batch.
            opt.zero_grad(set_to_none=True)
            # 5. "Backward pass": work out the gradient of the loss for every weight.
            scaler.scale(loss).backward()
            # 6. Nudge the weights, then move the learning rate one step along its cycle.
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        # ---------- end of the epoch: check progress ----------
        rec = dict(epoch=ep + 1, loss=tot / len(tl))        # average loss over the batches
        # A loss of NaN ("not a number") means the maths blew up and the weights are ruined. Stop
        # here, before this epoch could be saved over a good model.
        if not np.isfinite(rec["loss"]):
            raise SystemExit(f"training stopped: loss is {rec['loss']} at epoch {ep+1}. "
                             "Try --no-amp (32-bit maths) or a smaller --lr.")
        # Score the model on each validation set (pictures it does not learn from).
        for k, vl in vls.items():
            rec[f"{k}_dice"], rec[f"{k}_iou"] = evaluate(model, vl, device)
        hist.append(rec)
        msg = " ".join(f"{k} dice {rec[k + '_dice']:.3f}" for k in vls)
        flag = ""
        # Save the weights only when this epoch beats all earlier ones. So if later epochs get worse
        # (for example through overfitting), the better, earlier version is the one that is kept.
        if rec[f"{key}_dice"] > best:
            best = rec[f"{key}_dice"]
            torch.save({"state": model.state_dict(), "base": a.base, "data": a.data, "history": hist,
                        "best_epoch": ep + 1}, out)
            # A test score left over from an earlier model must not sit next to this new one.
            out.with_name(out.stem + "_test.json").unlink(missing_ok=True)
            flag = "  *saved (best)"
        print(f"epoch {ep+1}/{a.epochs} loss {rec['loss']:.4f} {msg} ({time.time()-t0:.0f}s){flag}")
    # Write the record of every epoch next to the checkpoint (same name, ending .json).
    out.with_suffix(".json").write_text(json.dumps(hist, indent=1))
    print(f"done. best {key} dice {best:.3f} -> {out}")

    # ========== the final, honest score on the test set ==========
    if a.data != "synthetic":                  # score the best epoch once on the untouched test images
        # Reload the best version (the model in memory holds the last epoch's weights).
        ck = torch.load(out, map_location=device, weights_only=True)
        model.load_state_dict(ck["state"])
        # Score twice: on all test pictures, and only on those with a lump. A "normal" picture scores
        # either 1 (nothing marked) or 0 (anything marked), so it is useful to see the lumps on their own.
        # Each item is (picture file, mask files, folder name), so it[2] is the folder name.
        lesion_only = [i for i, it in enumerate(busi_te.items) if it[2] != "normal"]
        test = {}
        for name, ds in (("all", busi_te), ("with_lesion", torch.utils.data.Subset(busi_te, lesion_only))):
            if len(ds):
                test[f"{name}_dice"], test[f"{name}_iou"] = evaluate(model, DataLoader(ds, 16), device)
                test[f"{name}_images"] = len(ds)
        # Store the test scores inside the checkpoint and also as a separate small text file.
        ck["test"] = test
        torch.save(ck, out)
        out.with_name(out.stem + "_test.json").write_text(json.dumps(test, indent=1))
        print("test set:", json.dumps(test))


if __name__ == "__main__":
    main()
