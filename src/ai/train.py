"""Train the lesion segmenter (and optionally a benign/malignant/normal classifier).

    # everything that has lesion masks: real BUSI + synthetic phantoms mixed per epoch
    python -m src.ai.train --data all --busi-root data/raw/busi

    # + image-level classification head trained on the BUSI class labels
    python -m src.ai.train --data all --busi-root data/raw/busi --classify

    # synthetic only / BUSI only / the transformer instead of the U-Net
    python -m src.ai.train --data synthetic
    python -m src.ai.train --data busi --busi-root data/raw/busi
    python -m src.ai.train --data synthetic --arch transformer --out models/tinysegformer.pt

Only BUSI (and the synthetic phantoms) carry lesion masks.  The Zenodo raw-RF
datasets have no segmentation labels, so they are used to test the pipeline, not
to train this model.

-------------------------------------------------------------------------------------------------
In plain words
-------------------------------------------------------------------------------------------------
This teaches the AI network to mark lumps ("lesions") in ultrasound pictures. It is done beforehand,
not while the scanner runs. It writes a "checkpoint" (the saved weights, by default
models/tinyunet.pt), which the live pipeline then loads.

  * Weights: the many adjustable numbers inside the network.
  * Mask: the answer sheet, white on lump pixels.  Segmentation: marking every pixel of a lump.
  * Classification: one answer per picture: benign, malignant or normal.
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
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src.ai.data import BUSI, SyntheticLesions
from src.ai.model import ARCHS, build_model, n_params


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


# A batch is (pictures, masks), or (pictures, masks, class labels) when classifying.
def _unpack(batch):
    x, y = batch[0], batch[1]
    return x, y, (batch[2] if len(batch) > 2 else None)


# Measures how good the model is without changing it (no_grad: no training bookkeeping).
@torch.no_grad()
def evaluate(model, loader, device, n_classes=0):
    """Mean Dice / IoU per image (empty-vs-empty counts as perfect); with a class
    head also accuracy and a confusion matrix (rows = true, cols = predicted).

    IoU is a stricter cousin of Dice: overlap divided by the total area covered by guess or truth.
    Accuracy = share of pictures classed correctly. Balanced accuracy = that share worked out for each
    class and then averaged, so that the commonest class cannot dominate the score.
    """
    # "eval" mode: the network behaves as in real use, not as in training.
    model.eval()
    d, io = [], []          # one Dice and one IoU per picture
    # conf[t, p] = how many pictures of true class t were called class p.
    conf = np.zeros((n_classes, n_classes), int) if n_classes else None
    # `loader` hands the pictures out batch by batch.
    for batch in loader:
        x, y, lab = _unpack(batch)
        x = x.to(device)
        if n_classes:
            seg, cl = model.forward_both(x)
            for t, p in zip(lab.tolist(), cl.argmax(1).cpu().tolist()):
                if t >= 0:                       # -1 = a synthetic picture, which has no class
                    conf[t, p] += 1
        else:
            seg = model(x)
        # Probability above 0.5 = "lump". pred: (N, 1, H, W) of True/False.
        pred = (torch.sigmoid(seg) > 0.5).cpu()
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
    out = dict(dice=float(np.mean(d)), iou=float(np.mean(io)))
    if conf is not None and conf.sum():
        out["acc"] = float(np.trace(conf) / conf.sum())
        out["balanced_acc"] = float(np.mean([conf[i, i] / conf[i].sum() for i in range(n_classes) if conf[i].sum()]))
        out["confusion"] = conf.tolist()
    return out


# Cuts the BUSI pictures into the three groups. val_frac and test_frac are shares (0.15 = 15%).
# Returns (training set, validation set, test set).
def split_busi(root, val_frac, seed, test_frac=0.15, classify=False):
    """Deterministic image-level split into train / validation / test.

    Validation picks the best epoch; test is looked at only once, at the end, so its score is
    not flattered by that choice.  The test pictures are the same with and without ``classify``, so a
    model fine-tuned from a saved one is never tested on pictures that one learned from.  With
    ``classify`` the validation set is "stratified": it takes the same share of every class.
    NOTE: BUSI has no patient IDs, so images of the same patient can land on different sides ->
    the scores are still somewhat optimistic."""
    full = BUSI(root)                   # only used to count the pictures and read their classes
    # Shuffle the picture numbers using a fixed seed (starting point for random numbers): the order is
    # random, but the same on every run.
    idx = np.random.default_rng(seed).permutation(len(full))
    # nt = how many go to test, nv = how many go to validation (at least 1 of each).
    nt = max(1, int(test_frac * len(full)))
    test, rest = idx[:nt], idx[nt:]
    if classify:
        labels = np.array(full.labels())[rest]
        va = np.concatenate([rest[labels == c][:max(1, int(round(val_frac * (labels == c).sum())))]
                             for c in np.unique(labels)])
    else:
        va = rest[:max(1, int(val_frac * len(full)))]
    tr = rest[~np.isin(rest, va)]       # everything left over -> training
    # Only the training pictures get augmentation (random flips, zoom and brightness changes).
    # When classifying, no cropping: a crop can cut the lump out of a "benign" picture.
    return (BUSI(root, augment=True, indices=tr, return_label=classify, crop_prob=0.0 if classify else 0.7),
            BUSI(root, augment=False, indices=va, return_label=classify),
            BUSI(root, augment=False, indices=test, return_label=classify))


def main(argv=None):
    # ---------- settings that can be typed on the command line ----------
    ap = argparse.ArgumentParser()
    # Which pictures to learn from, and where the BUSI folder is.
    ap.add_argument("--data", choices=["synthetic", "busi", "all"], default="synthetic")
    ap.add_argument("--busi-root", default="data/raw/busi")
    ap.add_argument("--arch", choices=list(ARCHS), default="unet", help="segmentation network")
    ap.add_argument("--classify", action="store_true",
                    help="also train a benign/malignant/normal head (needs BUSI)")
    ap.add_argument("--cls-weight", type=float, default=0.5, help="weight of the classification loss")
    ap.add_argument("--n", type=int, default=1500, help="synthetic samples per epoch pool")
    ap.add_argument("--style", choices=["speckle", "layered", "mix"], default="speckle",
                    help="kind of fake training pictures; layered = more like the real recordings")
    ap.add_argument("--busi-fraction", type=float, default=0.5,
                    help="with --data all: share of each epoch drawn from BUSI (oversampled)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    # epochs = passes through the pictures; batch = pictures per training step;
    # lr = learning rate, how big each nudge to the weights is.
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from, e.g. models/tinyunet_synthetic.pt")
    # workers = helper processes that prepare pictures while the model trains.
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2,
                    help="DataLoader processes (default 0 on Windows: spawn + paging-file limits)")
    ap.add_argument("--amp", action="store_true", help="16-bit maths on the GPU (off by default: the model is tiny, "
                                                       "and it gave NaN losses on some cards)")
    ap.add_argument("--clip", type=float, default=1.0, help="limit on how big one nudge can be (0 = off)")
    ap.add_argument("--out", default="models/tinyunet.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", type=int, default=16,
                    help="U-Net width: 8 = about 120k weights, 16 = about 480k (--init keeps its own width)")
    a = ap.parse_args(argv)
    if a.classify and a.data == "synthetic":
        ap.error("--classify needs BUSI class labels: use --data busi or --data all")
    if a.classify and a.arch != "unet":
        ap.error("--classify is implemented for --arch unet only")

    # Fix PyTorch's random choices (starting weights, picture order) so runs are comparable. The random
    # changes to BUSI pictures are not covered by this.
    torch.manual_seed(a.seed)
    # Use the GPU if there is one. amp = "automatic mixed precision": 16-bit numbers where safe.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and a.amp
    n_classes = len(BUSI.CLASSES) if a.classify else 0

    # ---------- choose the training and validation pictures ----------
    # vals collects the validation sets by name ("busi" and/or "synthetic").
    vals = {}
    class_w = None
    if a.data == "synthetic":
        train_ds = SyntheticLesions(a.n, seed=1, style=a.style)
        # A different seed gives different pictures from the training ones. No mirroring, and always
        # enhanced (cleaned), like the pictures in the real pipeline.
        vals["synthetic"] = SyntheticLesions(max(100, a.n // 8), seed=2, augment=False, enhance_prob=1.0)
        sampler = None
    else:
        # BUSI is used: split it. The test part (busi_te) is set aside until the very end.
        busi_tr, busi_va, busi_te = split_busi(a.busi_root, a.val_frac, a.seed, classify=a.classify)
        vals["busi"] = busi_va
        if a.classify:
            # Benign pictures are far the commonest, so mistakes on the rarer classes count for more.
            counts = np.bincount(np.array(busi_tr.labels()), minlength=n_classes).astype(float)
            class_w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
            print("BUSI train class counts", dict(zip(BUSI.CLASSES, counts.astype(int).tolist())),
                  "-> loss weights", [round(w, 2) for w in class_w.tolist()])
        if a.data == "busi":
            train_ds, sampler = busi_tr, None
        else:
            # "all": join real and fake training pictures into one long list.
            syn = SyntheticLesions(a.n, seed=1, return_label=a.classify, style=a.style)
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
            vals["synthetic"] = SyntheticLesions(150, seed=2, augment=False, enhance_prob=1.0, return_label=a.classify)

    # A DataLoader gathers pictures into batches. Training: shuffled (or picked by the sampler), and a
    # last, incomplete batch is dropped. pin_memory speeds up copying to the GPU.
    # One training batch is x: (batch, 1, 256, 128) pictures and y: the masks, same shape.
    nw = a.workers
    kw = dict(num_workers=nw, persistent_workers=nw > 0, pin_memory=device.type == "cuda")
    tl = DataLoader(train_ds, a.batch, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    # One loader per validation set, 16 pictures at a time. Small, so no helper processes.
    vls = {k: DataLoader(v, 16) for k, v in vals.items()}

    # ---------- the model and the tools that adjust it ----------
    # "Fine-tuning": start from previously saved weights instead of random ones. The saved file also
    # says how wide its network is, and the new one must be the same width.
    st = None
    if a.init:
        st = torch.load(a.init, map_location=device, weights_only=True)
        a.base = st.get("base", 8)
        st = st.get("state", st)
    model = build_model(a.arch, n_classes, a.base).to(device)
    if st is not None:
        missing, unexpected = model.load_state_dict(st, strict=False)
        bad = [k for k in missing if not k.startswith("cls_head")]     # a new class head is fine
        if bad or unexpected:
            raise SystemExit(f"--init checkpoint does not match the model (missing {bad}, unexpected {unexpected})")
        print("initialised from", a.init, "(new classification head)" if missing else "")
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
    print(f"{a.arch} params: {n_params(model):,}  device={device}  amp={amp}  classes={n_classes or 'off'}  "
          f"train batches/epoch={len(tl)}  val={sizes}")

    # A look at one batch before starting: catches broken numbers (NaN = "not a number", inf =
    # infinity) before they can ruin the weights.
    xb, yb, _ = _unpack(next(iter(tl)))
    print(f"batch check: x {tuple(xb.shape)} [{xb.min():.3f}, {xb.max():.3f}] mean {xb.mean():.3f} | "
          f"y {tuple(yb.shape)} lesion-pixel fraction {yb.mean():.3f}")
    if not (torch.isfinite(xb).all() and torch.isfinite(yb).all()):
        raise SystemExit("non-finite values in the training data - check the dataset files")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise SystemExit("initial weights contain NaN/inf - delete the --init checkpoint and retry")

    # Which validation score decides what "best" means: real pictures (BUSI) if used, else synthetic.
    key = "busi" if "busi" in vls else "synthetic"

    def score(r):      # Dice, or the mean of Dice and balanced accuracy when classifying
        return (r[f"{key}_dice"] + r[f"{key}_balanced_acc"]) / 2 if f"{key}_balanced_acc" in r else r[f"{key}_dice"]

    # best = best score so far (starts at -1, so the first epoch is always saved);
    # hist = one record of numbers per epoch.
    best, hist = -1.0, []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ========== the training loop ==========
    for ep in range(a.epochs):                  # one turn = one epoch
        model.train()                           # "train" mode (evaluate() had switched to "eval")
        # stopwatch, running total of the loss, number of broken batches skipped, number used
        t0, tot, nbad, nok = time.time(), 0.0, 0, 0
        for batch in tl:                        # one turn = one batch
            # 1. Move the pictures x and the true masks y to the CPU/GPU.
            x, y, lb = _unpack(batch)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                nbad += 1                       # skip corrupt pictures instead of learning from them
                continue
            # 2. "Forward pass": the model guesses. lg = logits, same shape as y; cl = class scores.
            with torch.autocast(device.type, enabled=amp):
                if n_classes:
                    lg, cl = model.forward_both(x)
                else:
                    lg, cl = model(x), None
            lg = lg.float()                     # back to 32-bit for an accurate loss
            # 3. The loss: how wrong was the guess? Parts added together:
            #    - binary cross-entropy: judges every pixel on its own and punishes confident wrong
            #      answers hard ("with_logits" applies the sigmoid inside, in a numerically safer way);
            #    - soft Dice (above): judges the overlap of the shape as a whole, so that small lumps
            #      still count among the many background pixels;
            #    - when classifying, cross-entropy of the class (synthetic pictures have label -1 and
            #      are left out).
            loss = F.binary_cross_entropy_with_logits(lg, y) + soft_dice_loss(lg, y)
            if cl is not None:
                lb = lb.to(device)
                if (lb >= 0).any():
                    loss = loss + a.cls_weight * F.cross_entropy(cl.float(), lb, weight=class_w, ignore_index=-1)
            if not torch.isfinite(loss):        # the maths blew up: do not learn from this batch
                nbad += 1
                opt.zero_grad(set_to_none=True)
                if nbad > 20:
                    raise SystemExit("loss became NaN/inf repeatedly. Try without --amp, a lower --lr "
                                     "(e.g. 1e-3), or check the data.")
                continue
            # 4. Throw away the gradients of the previous batch.
            opt.zero_grad(set_to_none=True)
            # 5. "Backward pass": work out the gradient of the loss for every weight.
            scaler.scale(loss).backward()
            if a.clip:                          # cap very large gradients, a common cause of blow-ups
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            # 6. Nudge the weights, then move the learning rate one step along its cycle.
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nok += 1
        # ---------- end of the epoch: check progress ----------
        if nbad:
            print(f"  warning: skipped {nbad} bad batches this epoch")
        # Nothing usable: stop before a ruined model could be saved over a good one.
        if nok == 0:
            raise SystemExit("no valid batches in this epoch")
        rec = dict(epoch=ep + 1, loss=tot / nok)            # average loss over the batches
        # Score the model on each validation set (pictures it does not learn from).
        for k, vl in vls.items():
            for m, v in evaluate(model, vl, device, n_classes if k == "busi" else 0).items():
                rec[f"{k}_{m}"] = v
        hist.append(rec)
        msg = " ".join(f"{k} dice {rec[k + '_dice']:.3f}" for k in vls)
        if "busi_acc" in rec:
            msg += f" | busi acc {rec['busi_acc']:.3f} (balanced {rec['busi_balanced_acc']:.3f})"
        flag = ""
        # Save the weights only when this epoch beats all earlier ones. So if later epochs get worse
        # (for example through overfitting), the better, earlier version is the one that is kept.
        if score(rec) > best:
            best = score(rec)
            torch.save({"state": model.state_dict(), "arch": a.arch, "base": a.base, "data": a.data,
                        "history": hist, "best_epoch": ep + 1, "n_classes": n_classes,
                        "classes": list(BUSI.CLASSES) if n_classes else []}, out)
            # A test score left over from an earlier model must not sit next to this new one.
            out.with_name(out.stem + "_test.json").unlink(missing_ok=True)
            flag = "  *saved (best)"
        print(f"epoch {ep+1}/{a.epochs} loss {rec['loss']:.4f} {msg} ({time.time()-t0:.0f}s){flag}")
    # Write the record of every epoch next to the checkpoint (same name, ending .json).
    out.with_suffix(".json").write_text(json.dumps(hist, indent=1))
    best_rec = max(hist, key=score)
    print(f"done. best epoch {best_rec['epoch']}: {key} dice {best_rec[key + '_dice']:.3f}"
          + (f", balanced acc {best_rec['busi_balanced_acc']:.3f}" if "busi_balanced_acc" in best_rec else "")
          + f" -> {out}")

    # ========== the final, honest score on the test set ==========
    if a.data != "synthetic":                  # score the best epoch once on the untouched test images
        # Reload the best version (the model in memory holds the last epoch's weights).
        ck = torch.load(out, map_location=device, weights_only=True)
        model.load_state_dict(ck["state"])
        # Score twice: on all test pictures, and only on those with a lump. A "normal" picture scores
        # either 1 (nothing marked) or 0 (anything marked), so it is useful to see the lumps on their own.
        # The class scores only make sense on all pictures together.
        # Each item is (picture file, mask files, folder name), so it[2] is the folder name.
        lesion_only = [i for i, it in enumerate(busi_te.items) if it[2] != "normal"]
        test = {}
        for name, ds, nc in (("all", busi_te, n_classes),
                             ("with_lesion", torch.utils.data.Subset(busi_te, lesion_only), 0)):
            if len(ds):
                for m, v in evaluate(model, DataLoader(ds, 16), device, nc).items():
                    test[f"{name}_{m}"] = v
                test[f"{name}_images"] = len(ds)
        # Store the test scores inside the checkpoint and also as a separate small text file.
        ck["test"] = test
        torch.save(ck, out)
        out.with_name(out.stem + "_test.json").write_text(json.dumps(test, indent=1))
        print("test set:", json.dumps(test))


if __name__ == "__main__":
    main()
