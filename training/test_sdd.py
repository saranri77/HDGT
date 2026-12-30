#!/usr/bin/env python3
"""
Evaluation of an hdgt_full checkpoint, on the TrajNet split of SDD (sdd/Standard_Trajnet).

Loads a checkpoint, runs inference on the chosen split, and saves a full
metrics report as <checkpoint>_<split>_report.txt next to the checkpoint.

Defaults to the VAL split (sdd/Standard_Trajnet/validation, 13 videos). The test split
(sdd/Standard_Trajnet/test, 17 videos) is the final holdout: run it once, at the end, with
--split test. A checkpoint trained on another split of SDD (hdgt_full's sdd/train) is
flagged: its training videos include these. --split train evaluates the videos the model was
trained on, to check for overfitting (never a result), and adds TRAINING HISTORY: every epoch's
training losses and validation metrics, read from the run's TensorBoard logs.

The number of DDIM steps (--ddim_steps to change it) and of predictions per agent come from the checkpoint.
The model is rebuilt from the settings train.py saves in the checkpoint: its sizes, its
components (prior, goal predictor, diffusion, refiner, ranker, map nodes, map for the paths), the
goal distribution's and the ranker's settings and the bus setting. Options added after the first
hdgt_full checkpoints are off in checkpoints from before them. ADE/FDE are the ranker's first chain
(without a ranker: the most likely goal's chain), minADE/minFDE the best of the K. The report adds
SCENE RESULTS (each scene's errors beside constant velocity's, and which scenes training never
saw), RANKER RESULTS (with a ranker), MAP COMPLIANCE (paths entering shapes their agent may not enter),
PRIOR AND EFFICIENCY (each chain's start and DDIM steps, how far the start is from the truth, the
decoder's own chains before the refiner, and the inference time). Pass --speed_steps to also compare
minADE, minFDE and inference time at other DDIM step counts. The report also adds
GOAL HEAD (the K goals in slot order: usage, collapse, very-off goals) and GOAL DISTRIBUTION (goal
distribution only: how much probability the true goal gets, peaks, spread, best-of-k by rank,
misses, tails).

Evaluation-only overrides of --checkpoint, each with its own report name: --goal_pick and its
settings change how a goal distribution picks its K goals (tune on val without retraining);
--ddim_steps the number of DDIM steps; --bus_as_car True tries buses through the car weights on a
checkpoint trained without it; --biker_top1_mean True gives bikers' ADE/FDE as the first chain
averaged with its 2 nearest (minADE/minFDE keep the K chains). With --baseline_checkpoint (another
hdgt_full checkpoint, e.g. an ablation) both are evaluated on the same trajectories with the same
sampling noise, and a CHECKPOINT vs BASELINE block says, metric by metric and per agent type with
a paired bootstrap, whether the checkpoint is better.

Usage:
    python test_sdd.py --checkpoint logs/Hdgt_full_DATE/snapshot/best_min_fde.pt
    python test_sdd.py --checkpoint logs/Hdgt_full_DATE/snapshot/best_min_fde.pt \
        --baseline_checkpoint logs/Hdgt_full_noranker_DATE/snapshot/best_min_fde.pt
    python test_sdd.py --checkpoint logs/Hdgt_full_DATE/snapshot/best_min_fde.pt --split test
    python test_sdd.py --checkpoint logs/Hdgt_full_DATE/snapshot/best_min_fde.pt --split train
"""

import os
import sys
import time
import random
import argparse
import importlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["DGLBACKEND"] = "pytorch"

from sdd_dataset import (SDDDataset, SDD_collate_fn, SCALE_FACTOR, TRACK_FOLDER, resolve_split_files,
                         split_videos, rank_image_settings)
from sdd_dataset import BalancedBatchSampler


# ---------------------------------------------------------------------------
# Metric helpers (identical to train.py)
# ---------------------------------------------------------------------------

def euclid_np(label, pred):
    return np.sqrt((label[..., 0] - pred[..., 0]) ** 2 + (label[..., 1] - pred[..., 1]) ** 2)


def cal_ade_fde(labels, preds, masks, scale_factor=1.0):
    if labels.shape[0] == 0:
        return None, None
    l2 = euclid_np(labels, preds) * scale_factor
    masks_sum = masks.sum(1)
    ade_idx = masks_sum != 0
    ade = ((l2[ade_idx] * masks[ade_idx]).sum(1) / masks_sum[ade_idx]).mean()
    fde_idx = masks[:, -1] != 0
    fde = l2[fde_idx, -1].mean() if fde_idx.sum() != 0 else 0.0
    return [ade, fde], [ade_idx.sum(), fde_idx.sum()]


def cal_min_ade_fde(preds, labels, masks, scale_factor=1.0):
    if labels.shape[0] == 0:
        return None, None
    l2 = euclid_np(labels[:, np.newaxis, :, :], preds) * scale_factor
    masks_sum = masks.sum(1)
    ade_idx = masks_sum != 0
    ade_per = (l2[ade_idx] * masks[ade_idx, np.newaxis, :]).sum(-1) / masks_sum[ade_idx][:, np.newaxis]
    min_ade = ade_per.min(-1).mean()
    fde_idx = masks[:, -1] != 0
    min_fde = l2[fde_idx, :, -1].min(-1).mean() if fde_idx.sum() != 0 else 0.0
    return [min_ade, min_fde], [ade_idx.sum(), fde_idx.sum()]


def chain_errors(preds, labels, masks, scale_factor=1.0):
    """Every chain's ADE and FDE, (M, K) each, in pixels. ADE over the valid steps; FDE at the
    last step. NaN where a trajectory has no valid step (ADE) or no valid last step (FDE)."""
    l2 = euclid_np(labels[:, np.newaxis, :, :], preds) * scale_factor   # (M, K, T)
    masks_sum = masks.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ade = (l2 * masks[:, np.newaxis, :]).sum(-1) / masks_sum[:, np.newaxis]
    ade[masks_sum == 0] = np.nan
    fde = l2[:, :, -1].copy()
    fde[masks[:, -1] == 0] = np.nan
    return ade, fde


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


def ranker_block(ranker_rows, agent_type_lis, num_prediction, pred_len, ranker_desc):
    """The RANKER RESULTS block of the report: how well the ranker orders the K chains"""
    K = num_prediction
    rows = {at: ranker_rows[at] for at in agent_type_lis if ranker_rows[at]}
    rows = {"ALL": [r for at in rows for r in rows[at]], **rows}

    def cat(rs, key):
        return np.concatenate([r[key] for r in rs], axis=0)

    lines = [
        f"RANKER RESULTS  ({ranker_desc}, {pred_len} steps = {pred_len * 0.4:.1f}s, pixels)",
        "-" * 80,
        "  The ranker sorts the K chains; its first chain gives ADE and FDE above.",
        "  hit@n    : % of trajectories whose best chain is among the ranker's first n",
        "  meanRank : mean position of the best chain in the ranker's order (0 = first)",
        "  picked   : error of the ranker's first chain      random: mean error over the K chains",
        "  goal     : error of the chain whose goal is closest to the true goal",
        "  best     : error of the best chain (minADE / minFDE)",
        "  closed   : share of the random-to-best gap the ranker closes, (random-picked)/(random-best)",
        f"  chance   : hit@1 {100 / K:.1f}%, hit@3 {min(300 / K, 100):.1f}%, hit@5 {min(500 / K, 100):.1f}%, "
        f"meanRank {(K - 1) / 2:.1f}, closed 0%",
    ]
    hdr = (f"  {'Type':<12}{'N':>6}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'meanRank':>10}"
           f"{'picked':>9}{'random':>9}{'goal':>9}{'best':>9}{'closed':>8}")
    for metric, name in (("ade", "ADE"), ("fde", "FDE")):
        lines += ["", f"  Best chain = lowest {name}", hdr, "  " + "-" * (len(hdr) - 2)]
        for at, rs in rows.items():
            err, goal_dist = cat(rs, metric), cat(rs, "goal_dist")
            valid = ~np.isnan(err).any(axis=1)
            if valid.sum() == 0:
                continue
            err = err[valid]
            rank = err.argmin(axis=1)            # chains come in the ranker's order
            picked, random_, best = err[:, 0].mean(), err.mean(axis=1).mean(), err.min(axis=1).mean()
            has_goal = valid & ~np.isnan(goal_dist).any(axis=1)
            goal_text = "--"
            if has_goal.sum() > 0:
                goal_err = cat(rs, metric)[has_goal]
                goal_text = f"{goal_err[np.arange(len(goal_err)), goal_dist[has_goal].argmin(axis=1)].mean():.3f}"
            closed = (random_ - picked) / (random_ - best) * 100 if random_ > best else float("nan")
            lines.append(
                f"  {at:<12}{len(rank):>6}{(rank < 1).mean() * 100:>7.1f}%{(rank < 3).mean() * 100:>7.1f}%"
                f"{(rank < 5).mean() * 100:>7.1f}%{rank.mean():>10.2f}{picked:>9.3f}{random_:>9.3f}"
                f"{goal_text:>9}{best:>9.3f}{closed:>7.1f}%")

    # The ranker's absolute error estimate for its picked chain, over every trajectory
    ade = cat(rows["ALL"], "ade")
    valid = ~np.isnan(ade).any(axis=1)
    pred_err = cat(rows["ALL"], "pred_err")[valid][:, 0]
    actual = ade[valid][:, 0]
    corr = float(np.corrcoef(pred_err, actual)[0, 1]) if len(actual) > 1 else float("nan")
    lines += [
        "",
        "  Ranker error head (its predicted ADE for the picked chain, every trajectory):",
        f"    predicted {pred_err.mean():.3f} px vs actual {actual.mean():.3f} px  "
        f"(bias {pred_err.mean() - actual.mean():+.3f} px, correlation {corr:.3f})",
    ]
    lines += ["=" * 80]
    return lines


# ---------------------------------------------------------------------------
# GOAL HEAD diagnostics and the comparison with a baseline checkpoint
# ---------------------------------------------------------------------------

# The CHECKPOINT vs BASELINE metrics: key, label, the better direction (None: shown, not
# judged), group. The goal-head metrics come from model.goal_head_summary; the chain errors are at
# the full horizon, as in STANDARD METRICS. The top-1 group depends on how the chains are ranked,
# so it is judged only when both checkpoints rank them the same way.
COMPARE_METRICS = (
    ("entropy", "head-usage entropy (1 = balanced)", "higher", "dead heads"),
    ("eff_k", "heads in use (effK)", "higher", "dead heads"),
    ("win_min", "lowest head win rate (%)", "higher", "dead heads"),
    ("win_max", "highest head win rate (%)", "lower", "dead heads"),
    ("slot_worst", "worst head's mean goal error (px)", "lower", "dead heads"),
    ("slot_best", "best head's mean goal error (px)", None, "dead heads"),
    ("min_pair", "smallest head distance / s_n", "higher", "collapse"),
    ("close", "head pairs nearer than r_n (%)", "lower", "collapse"),
    ("off", "off goals (%)", "lower", "off goals"),
    ("mean_k", "mean-of-K goal error (px)", "lower", "off goals"),
    ("all_p95", "every head's goal error, p95 (px)", "lower", "off goals"),
    ("best", "best-of-K goal error (px)", "lower", "goal accuracy"),
    ("best_p95", "best-of-K goal error, p95 (px)", "lower", "goal accuracy"),
    ("min_ade", "minADE (px)", "lower", "coverage"),
    ("min_fde", "minFDE (px)", "lower", "coverage"),
    ("random_ade", "mean ADE over the K chains (px)", "lower", "candidates"),
    ("random_fde", "mean FDE over the K chains (px)", "lower", "candidates"),
    ("ade", "ADE, first chain (px)", "lower", "top-1"),
    ("fde", "FDE, first chain (px)", "lower", "top-1"),
    ("first", "first chain's goal error (px)", "lower", "top-1"),
    ("hit1", "hit@1, lowest-ADE chain first (%)", "higher", "top-1"),
    ("conf", "most likely goal's error (px)", "lower", "top-1"),
)
COMPARE_GROUPS = ("dead heads", "collapse", "off goals", "goal accuracy", "coverage", "candidates", "top-1")
GOAL_GROUPS = ("dead heads", "collapse", "off goals", "goal accuracy")
CHAIN_KEYS = ("min_ade", "min_fde", "random_ade", "random_fde", "ade", "fde", "hit1")
MIN_TRAJ_FOR_VERDICT = 10   # an agent type with fewer trajectories is shown, not judged
OVERALL_TEXT = {
    "BETTER": "the checkpoint is better than the baseline",
    "WORSE": "the checkpoint is worse than the baseline",
    "MIXED": "better in some groups, worse in others (see the groups and the tables below)",
    "NO CLEAR CHANGE": "no group changed beyond its 95% interval",
    "NOT JUDGED": f"fewer than {MIN_TRAJ_FOR_VERDICT} trajectories",
}


def map_block(map_rows, agent_type_lis):
    """MAP COMPLIANCE, a map component diagnostic: how often predicted paths enter a
    shape their agent may not enter (obstacles for everyone, grass for all but
    pedestrians), with the GT's own rate beside it, since annotated paths clip
    outlines and cross parking areas too. Every path is densified (each step's
    midpoint added), so a step cannot jump over a thin shape."""
    lines = [
        "MAP COMPLIANCE  (paths entering a shape their agent may not enter, 12 steps)",
        "-" * 80,
        "  GT     : % of ground-truth paths that enter one",
        "  top-1  : % of the first predicted paths that enter one",
        "  all K  : % of all K predicted paths that enter one",
        "  depth  : mean depth of the deepest point of the first paths that enter one, px",
        "",
        f"  {'Type':<12}{'N':>6}{'GT':>9}{'top-1':>9}{'all K':>9}{'depth':>9}",
        "  " + "-" * 54,
    ]
    rows = {"ALL": [r for at in agent_type_lis for r in map_rows[at]]}
    rows.update({at: map_rows[at] for at in agent_type_lis})
    inside_px = 0.01   # deeper than this counts as inside (ignores rounding on an outline)
    for name in ["ALL"] + agent_type_lis:
        if not rows[name]:
            continue
        chains = np.concatenate([r["chains"] for r in rows[name]], axis=0)   # (M, K) deepest point, px
        gt = np.concatenate([r["gt"] for r in rows[name]], axis=0)           # (M,)
        top1 = np.concatenate([r["top1"] for r in rows[name]], axis=0)       # (M,) the single answer
        entering = top1 > inside_px
        depth = top1[entering].mean() if entering.any() else 0.0
        lines.append(f"  {name:<12}{len(gt):>6}{100 * (gt > inside_px).mean():>8.1f}%"
                     f"{100 * entering.mean():>8.1f}%{100 * (chains > inside_px).mean():>8.1f}%{depth:>9.2f}")
    lines.append("=" * 80)
    return lines


def goal_distribution_rows(model, gt):
    """Per trajectory, from the goal distribution of the last batch (model.last_goal_prob, over
    the grid around model.last_goal_centre): the probability within 0.1 and 0.25 s_n of the true
    goal, and the number of separate peaks (local maxima holding >= 5% of the mass within 0.15 s_n,
    merged when closer than 0.3 s_n)"""
    # last_goal_cv: the centre's name in older model.py files (--model_module)
    centre = getattr(model, "last_goal_centre", None)
    if centre is None:
        centre = model.last_goal_cv
    prob, s = model.last_goal_prob, model.last_goal_s
    grid, cells = model.goal_grid, model.goal_grid_cells
    step = 2.0 * model.goal_grid_range / (cells - 1)
    r = (gt - centre) / s.unsqueeze(-1)                                     # true goal, grid units
    d = (grid.unsqueeze(0) - r.unsqueeze(1)).norm(dim=-1)                   # (N, G*G)
    near01 = (prob * (d <= 0.1)).sum(dim=1)
    near025 = (prob * (d <= 0.25)).sum(dim=1)
    pg = prob.view(-1, 1, cells, cells)
    win = max(1, int(round(0.15 / step)))
    is_max = (torch.nn.functional.max_pool2d(pg, 5, 1, 2) == pg) & (pg > 0)
    mass = torch.nn.functional.avg_pool2d(pg, 2 * win + 1, 1, win) * (2 * win + 1) ** 2
    peaks = []
    for b in range(pg.shape[0]):
        idx = torch.where((is_max[b, 0] & (mass[b, 0] >= 0.05)).flatten())[0]
        pts, m = grid[idx], mass[b, 0].flatten()[idx]
        keep = []
        for j in torch.argsort(m, descending=True).tolist():
            if all(float((pts[j] - pts[k]).norm()) >= 0.3 for k in keep):
                keep.append(j)
        peaks.append(max(len(keep), 1))
    return {"near01": near01.cpu().numpy(), "near025": near025.cpu().numpy(), "peaks": np.array(peaks)}


def distribution_block(goal, dist, agent_type_lis, scale_factor):
    """GOAL DISTRIBUTION (goal-distribution checkpoints): how the predicted distribution and the
    K goals picked from it (slot order = most likely first) cover the true goal"""
    valid = goal["goal_valid"]
    goals, gt, s, cls = goal["goals"][valid], goal["gt"][valid], goal["s"][valid], goal["cls"][valid]
    err = np.linalg.norm(goals - gt[:, np.newaxis], axis=-1) * scale_factor          # (n, K) px
    best = err.min(axis=1)
    spread = (np.linalg.norm(goals - goals.mean(axis=1, keepdims=True), axis=-1) / s[:, np.newaxis]).mean(axis=1)
    miss = best > 0.5 * s * scale_factor
    k_list = [k for k in (1, 5, 10) if k < goals.shape[1]] + [goals.shape[1]]
    near01, near025, peaks = dist["near01"][valid], dist["near025"][valid], dist["peaks"][valid]
    lines = [
        f"GOAL DISTRIBUTION  (the predicted distribution over goals and the {goals.shape[1]} goals picked from it)",
        "-" * 80,
        "  P<0.1s / P<0.25s : probability the distribution puts within 0.1 / 0.25 s_n of the true goal",
        "  peaks            : separate peaks per agent (>= 5% of the mass each, >= 0.3 s_n apart)",
        "  spread           : mean distance of the goals from their centre, s_n units",
        "  best@k           : best of the k most likely goals, px",
        "  miss             : % whose best goal is farther than 0.5 s_n;  p90 / p95 / p99 of the best goal, px",
        "",
        f"  {'Type':<12}{'N':>6}{'P<0.1s':>8}{'P<0.25s':>9}{'peaks':>7}{'spread':>8}"
        + "".join(f"{'best@' + str(k):>9}" for k in k_list) + f"{'miss':>7}{'p90':>7}{'p95':>7}{'p99':>7}",
    ]
    for name in ["ALL"] + list(agent_type_lis):
        idx = np.ones(len(cls), bool) if name == "ALL" else (cls == agent_type_lis.index(name))
        if not idx.any():
            continue
        q = np.percentile(best[idx], [90, 95, 99])
        lines.append(f"  {name:<12}{idx.sum():>6}{near01[idx].mean():>8.3f}{near025[idx].mean():>9.3f}"
                     f"{peaks[idx].mean():>7.2f}{spread[idx].mean():>8.2f}"
                     + "".join(f"{err[idx, :k].min(axis=1).mean():>9.2f}" for k in k_list)
                     + f"{100 * miss[idx].mean():>6.2f}%{q[0]:>7.1f}{q[1]:>7.1f}{q[2]:>7.1f}")
    lines.append("=" * 80)
    return lines


PICK_FLAGS = ("goal_pick", "goal_pick_iters", "goal_pick_alpha", "goal_pick_reserve", "goal_pick_reserve_alpha",
              "goal_pick_floor")
# Options added to hdgt_full after its first checkpoints, and their value in a checkpoint from
# before them
LATER_OPTIONS = {"decoder_map": False, "refiner_map": False, "path_map_cells": 64,
                 "use_prior": False, "prior_damping": "speed", "decoder_target": "noise",
                 "prior_noise": "same start", "prior_noise_ratio": 3.0,
                 "original_hdgt": False}     # ORIGINAL HDGT (v0), --original_hdgt


def flag_on(value):
    """A flag that may arrive as a bool or as argparse's "True"/"False" string"""
    return value in (True, "True", "true", "1")


def trained_settings(checkpoint):
    """Every setting a checkpoint was trained with: train.py saves its args in it. An option added
    after the first hdgt_full checkpoints is off in a checkpoint from before it (LATER_OPTIONS), and
    a checkpoint from before --use_prior sampled with 20 DDIM steps, whatever its --ddim_steps said
    (the model did not read the flag then); one from before --decoder_target output the noise"""
    settings = dict(checkpoint["args"])
    if "use_prior" not in settings:
        settings["ddim_steps"] = 20
    for key, value in LATER_OPTIONS.items():
        settings.setdefault(key, value)
    return settings


def components_of(settings):
    """The model's components and the settings the loader and the report need (trained_settings)"""
    a = settings
    use_goals = flag_on(a["use_goal_predictor"])
    return {"goal_predictor": a["goal_predictor"] if use_goals else None,
            "use_prior": flag_on(a["use_prior"]), "prior_damping": a["prior_damping"],
            "use_diffusion": flag_on(a["use_diffusion"]), "use_refiner": flag_on(a["use_refiner"]),
            "use_ranker": flag_on(a["use_ranker"]), "use_map_nodes": flag_on(a["use_map_nodes"]),
            "original_hdgt": flag_on(a["original_hdgt"]),
            "bus_as_car": flag_on(a["bus_as_car"]),
            "decoder_map": flag_on(a["decoder_map"]) and flag_on(a["use_diffusion"]),
            "refiner_map": flag_on(a["refiner_map"]) and flag_on(a["use_refiner"]),
            "path_map_cells": int(a["path_map_cells"]),
            "ranker_map": flag_on(a["ranker_map"]), "ranker_image": flag_on(a["ranker_image"]),
            "ranker_image_size": int(a["ranker_image_size"]), "ranker_image_px": float(a["ranker_image_px"]),
            "ranker_models": int(a["ranker_models"]), "ddim_steps": int(a["ddim_steps"]),
            "diffusion_steps": int(a.get("diffusion_steps", 100)),
            "decoder_target": a["decoder_target"],
            # where the chains start (model.prior_noise_of): "chain" with the prior, a goal predictor and
            # the decoder, "none" (pure noise) otherwise; "same start" for a prior that started every
            # chain at the same timestep, a version this code no longer has
            "prior_noise": (("chain" if a["prior_noise"] == "chain" else "same start")
                            if (flag_on(a["use_prior"]) and use_goals and flag_on(a["use_diffusion"])) else "none"),
            "prior_noise_ratio": float(a["prior_noise_ratio"]),
            "obs_len": int(a["obs_len"]), "pred_len": int(a["pred_len"]),
            "num_prediction": int(a["num_prediction"])}


def path_map_desc_of(comp):
    """The map for the paths, for the report"""
    dec = ((f"ON (map tokens of a {comp['path_map_cells']}x{comp['path_map_cells']} crop + point distances)"
            if comp["decoder_map"] else "OFF") if comp["use_diffusion"] else "n/a (no decoder)")
    ref = ("ON (point distances)" if comp["refiner_map"] else "OFF") if comp["use_refiner"] else "n/a (no refiner)"
    return f"decoder {dec}; refiner {ref}"


def ranker_desc_of(comp):
    """The ranker, for the report"""
    if comp["original_hdgt"]:
        return "none (ORIGINAL HDGT: its classification head orders the K modes, most confident first)"
    if not comp["use_ranker"]:
        return "none (the chains keep the goal order, most likely goal first)"
    clues = [name for name, on in (("map", comp["ranker_map"]), ("image", comp["ranker_image"])) if on]
    return ((f"{comp['ranker_models']} TrajRankNNs, scores averaged" if comp["ranker_models"] > 1
             else "TrajRankNN") + (f", with {' and '.join(clues)}" if clues else "") + ", trained with the model")


def prior_desc_of(comp):
    """The minimum-jerk prior, for the report"""
    if not comp["use_prior"]:
        return "OFF"
    to = "each chain's goal" if comp["goal_predictor"] else "the constant-velocity endpoint (no goals)"
    use = ("the decoder denoises each chain's deviation from it" if comp["use_diffusion"]
           else "the K chains start as it")
    return f"minimum jerk from the observed velocity to {to}, damping {comp['prior_damping']}; {use}"


def diffusion_desc_of(comp, ddim_steps, step_reference=30):
    """The diffusion decoder, for the report; ddim_steps: those evaluated with; step_reference:
    model.PRIOR_STEP_REFERENCE"""
    if comp["original_hdgt"]:
        return "OFF (ORIGINAL HDGT decoder: its regression head outputs the K trajectories)"
    if comp["use_diffusion"]:
        text = f"ON, {ddim_steps} DDIM steps"
        if comp["prior_noise"] == "chain":
            text += (f" for a chain starting at t={step_reference - 1} or higher, fewer in proportion for one starting "
                     f"lower; each chain starts from the prior plus noise {comp['prior_noise_ratio']:g}x the prior's "
                     f"expected mistake for it (by its speed and the turn its goal asks for)")
        else:
            text += "; starts from pure noise" + (" around the prior" if comp["use_prior"] else "")
        if ddim_steps != comp["ddim_steps"]:
            text += f" (checkpoint step setting: {comp['ddim_steps']})"
        return text + f"; the network outputs the {comp['decoder_target']}"
    if comp["use_prior"]:
        return "OFF (the K chains start as the prior)"
    return "OFF (the K chains start as straight lines to the goals; constant velocity without goals)"


def build_model(model_module, checkpoint, settings, device, overrides=None):
    """The model rebuilt as the checkpoint was trained (settings: trained_settings), in eval mode.
    overrides {flag: value} replace settings for the evaluation (how a goal distribution picks
    its K goals, --ddim_steps). The class statistics behind the s_n floors are loaded into the
    model (s_n scales the goal grid and the map crops)"""
    model_args = argparse.Namespace(**{**settings, **(overrides or {})})
    model_args.scale_factor = SCALE_FACTOR
    model = model_module.HDGT_model(input_dim=8, args=model_args)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "goal_class_scale" not in checkpoint:
        raise RuntimeError("the checkpoint has no class statistics (goal_class_scale): its s_n floors cannot "
                           "be rebuilt")
    model.goal_class_scale.load(checkpoint["goal_class_scale"], checkpoint.get("goal_class_count"))
    model.to(device)
    model.eval()
    return model


def goal_settings(settings, pick_override=None):
    """The goal predictor a checkpoint was trained with (trained_settings), for the report"""
    a = {**settings, **(pick_override or {})}
    if not flag_on(a["use_goal_predictor"]):
        return "none (--use_goal_predictor False: the chains are not goal-conditioned)"
    if a["goal_predictor"] == "heatmap":
        pick = a["goal_pick"] + {"flat": f" (p^{a['goal_pick_alpha']})",
                                 "reserve": f" ({a['goal_pick_reserve']} for rare futures)",
                                 "sinkhorn": f" (floor {a['goal_pick_floor']})"}.get(a["goal_pick"], "")
        text = (f"goal distribution, {a['goal_grid_cells']}x{a['goal_grid_cells']} cells over +-{a['goal_grid_range']} s_n "
                f"around the constant-velocity endpoint (sigma {a['goal_heatmap_sigma']}), map crop {a['goal_map_crop']}, reachability "
                f"prior {a['goal_reach_prior']}; K goals picked by {pick}"
                + (" [picking set on the command line]" if pick_override else ""))
    else:
        text = "K WTA heads (top-3 -> top-1)"
    if not flag_on(a.get("goal_detach_encoder", True)):
        text += ", goal loss also trains the encoder"
    if float(a.get("goal_cond_noise", 0.0) or 0.0) > 0:
        text += f", decoder trained on noisy goals (RMS {a['goal_cond_noise']} s_n)"
    return text


def goal_scale(model, model_module, agent_types, pred_len):
    """s_n of every target of the last batch, as the model computed it (model.last_goal_s). A
    model.py that stashed it only for the goal distribution (an older run's, through
    --model_module) gets it rebuilt from the observed track and the model's class floors"""
    s = getattr(model, "last_goal_s", None)
    if s is None:
        s = model_module.motion_scale(model.last_target_obs, model.goal_class_floors()[agent_types], pred_len)
    return s.cpu().numpy()


SPEED_WITHIN = 0.01        # PRIOR AND EFFICIENCY: "within 1% of its own minFDE at the evaluated steps"


def ddim_steps_ok(model, steps):
    """Whether the model's decoder can run `steps` DDIM steps (model.py's rule for --ddim_steps):
    at least 1, and from pure noise a divisor of the schedule's length"""
    if steps < 1:
        return False
    if getattr(model, "prior_noise", "none") == "chain":
        return True
    total = model.diffusion_decoder.num_timesteps
    return steps <= total and total % steps == 0


def speed_pass(model, loader, args, device, steps):
    """One pass over the split with `steps` DDIM steps (the same weights; the model's own count is
    restored after), reseeded like evaluate: the inference time of the whole model and of the
    decoder alone (wall clock, CUDA-synchronised, data loading excluded) and, per trajectory, the
    best of the K chains' ADE and FDE, final and the decoder's own before the refiner (px).
    steps None: a model without a decoder"""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    use_cuda = device.type == "cuda"

    def sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    timing = {"model": 0.0, "decoder": 0.0}
    decoder = getattr(model, "diffusion_decoder", None)
    own_steps = getattr(model, "ddim_steps", None)
    if decoder is not None:
        model.ddim_steps = steps
        sample = decoder.ddim_sample

        def timed_sample(*inputs, **options):
            sync()
            started = time.perf_counter()
            out = sample(*inputs, **options)
            sync()
            timing["decoder"] += time.perf_counter() - started
            return out
        decoder.ddim_sample = timed_sample
    errors = {"min_ade": [], "min_fde": [], "diff_min_ade": [], "diff_min_fde": []}
    n_traj, chain_steps = 0, []
    try:
        with torch.no_grad():
            for data in loader:
                if data is None:
                    continue
                data["is_train"] = False
                data["gpu"] = max(args.gpu, 0)
                for key in data["cuda_tensor_lis"]:
                    data[key] = data[key].to(device, non_blocking=True)
                sync()
                started = time.perf_counter()
                trajectories, _, _ = model(data)
                sync()
                timing["model"] += time.perf_counter() - started
                n_traj += trajectories.shape[0]
                if getattr(decoder, "last_chain_steps", None) is not None:
                    chain_steps.append(decoder.last_chain_steps.reshape(-1).cpu().numpy())
                if not getattr(model, "output_is_positions", False):
                    trajectories = torch.cumsum(trajectories, dim=2)
                labels, masks = data["label_pos_lis"].cpu().numpy(), data["label_mask_lis"].cpu().numpy()
                ade, fde = chain_errors(trajectories.cpu().numpy(), labels, masks, scale_factor=SCALE_FACTOR)
                errors["min_ade"].append(ade.min(axis=1))
                errors["min_fde"].append(fde.min(axis=1))
                diffused = getattr(model, "last_diffusion_positions", None)
                if diffused is not None:
                    ade, fde = chain_errors(diffused.cpu().numpy(), labels, masks, scale_factor=SCALE_FACTOR)
                    errors["diff_min_ade"].append(ade.min(axis=1))
                    errors["diff_min_fde"].append(fde.min(axis=1))
    finally:
        if decoder is not None:
            del decoder.ddim_sample     # the class's method again
            model.ddim_steps = own_steps
    result = {key: (float(np.nanmean(np.concatenate(values))) if values else None) for key, values in errors.items()}
    result.update(steps=steps, n_traj=n_traj, model_seconds=timing["model"],
                  steps_per_chain=float(np.concatenate(chain_steps).mean()) if chain_steps else None,
                  decoder_seconds=timing["decoder"] if decoder is not None else None)
    return result


def inference_time_text(result):
    if result["n_traj"] == 0:
        return "n/a (no trajectories)"
    seconds = result["model_seconds"]
    return f"{seconds:.3f}s model forward time ({1000 * seconds / result['n_traj']:.3f} ms per trajectory)"


def speed_sweep(models, loader, args, device, extra_steps):
    """speed_pass of each (name, model) at its evaluated DDIM step count and at extra_steps (those
    its decoder can run; a model without a decoder: one pass). The models alternate at each step
    count, first one first and then the other first, so a change in the GPU's load from other jobs
    falls on both alike. Returns, per model, {steps: speed_pass result}"""
    has_decoder = [getattr(model, "diffusion_decoder", None) is not None for _, model in models]
    extra_steps = set(extra_steps)
    counts = sorted(extra_steps | {model.ddim_steps for (_, model), dec in zip(models, has_decoder) if dec})
    results = [{} for _ in models]
    print("\nMeasuring inference time over the split ...")
    for i, steps in enumerate(counts or [None]):
        order = list(range(len(models)))
        for j in (order if i % 2 == 0 else order[::-1]):
            name, model = models[j]
            if has_decoder[j]:
                if steps != model.ddim_steps and (steps not in extra_steps or not ddim_steps_ok(model, steps)):
                    continue
                key = steps
            elif not results[j]:
                key = None
            else:
                continue
            result = results[j][key] = speed_pass(model, loader, args, device, key)
            step_label = "diffusion off" if key is None else f"DDIM step setting {key}"
            print(f"  {name}, {step_label}: {inference_time_text(result)}")
    return results


def prior_efficiency_block(runs, agent_type_lis, n_bootstrap, seed):
    """PRIOR AND EFFICIENCY over runs, [(name, evaluate result, speed_sweep result)] (the checkpoint,
    then the baseline when there is one): where the diffusion starts and how far that is from the
    truth, the decoder's own chains before the refiner and how far it moved them, the inference
    time, and the accuracy and time with fewer DDIM steps; with a baseline, a paired bootstrap on
    the decoder's minADE and minFDE"""
    sep, dash = "=" * 80, "-" * 80
    lines = [sep, "PRIOR AND EFFICIENCY  (where the diffusion starts, its own chains, inference time)", dash,
             "  start     : the chains the diffusion starts from: the prior (minimum jerk to each chain's goal),",
             "              or without a prior the mean of pure noise (no motion)",
             "  diffusion : the decoder's chains before the refiner;  moved: how far the diffusion moved each",
             "              chain from its start (mean over its steps and the K chains)",
             "  inference : Forward time for the decoder and the whole model, synchronized on CUDA.",
             "              Excludes data loading, input transfers and metric calculation.", ""]

    def num(value, fmt="{:.3f}"):
        return "--" if value is None or (isinstance(value, float) and np.isnan(value)) else fmt.format(value)

    def steps_text(steps):
        return f"{steps} step" + ("" if steps == 1 else "s")

    def steps_label(result):
        """The step count set, with the mean per chain when the chains' own starts make it differ"""
        per_chain = result.get("steps_per_chain")
        return steps_text(result["steps"]) + ("" if per_chain is None or abs(per_chain - result["steps"]) < 1e-6
                                              else f" ({per_chain:.1f} per chain)")

    def chain_stats(run, e):
        """How the chains start, each one's first timestep (median [range]) and DDIM steps (mean)"""
        if not e["decoder"]:
            return "--", "--", "--"
        d = run["denoise"]
        how = (f"own ({e['prior_noise_ratio']:g}x its mistake)" if e["prior_noise"] == "chain" else "pure noise")
        if d is None or "t0" not in d:          # a model.py that does not stash them
            return how, "--", num(e["ddim_steps"], "{}")
        t0, n = d["t0"], d["steps"]
        first = (f"{int(np.median(t0))} [{int(t0.min())}-{int(t0.max())}]" if t0.min() != t0.max()
                 else f"{int(t0.min())}") + f" of {e['timesteps']}"
        return how, first, (f"{n.mean():.1f}" if n.min() != n.max() else f"{int(n.min())}")

    def ms(result, key):
        return None if result is None or result[key] is None else 1000 * result[key] / max(result["n_traj"], 1)

    def denoise_stat(run, key, reduce):
        d = run["denoise"]
        if d is None:
            return None
        values = d[key]
        return float(np.nanmean(np.nanmin(values, axis=1) if reduce == "min" else np.nanmean(values, axis=1)))

    rows = []
    eff = [run["efficiency"] for _, run, _ in runs]
    # Each model's own pass at its evaluated step count (no decoder: its single pass)
    own = [speed.get(e["ddim_steps"] if e["decoder"] else None) for e, (_, _, speed) in zip(eff, runs)]
    stats = [chain_stats(run, e) for (_, run, _), e in zip(runs, eff)]
    rows.append(("Diffusion  DDIM step setting", [num(e["ddim_steps"], "{}") for e in eff]))
    rows.append(("Diffusion  each chain's start", [stat[0] for stat in stats]))
    rows.append(("           first step t, median [range]", [stat[1] for stat in stats]))
    rows.append(("           DDIM steps per chain (mean)", [stat[2] for stat in stats]))
    rows.append(("           the network outputs", [e["target"] or "--" for e in eff]))
    for label, key in (("Start      minADE / minFDE, px", "start"), ("Diffusion  minADE / minFDE, px", "diff")):
        rows.append((label, [num(denoise_stat(run, key + "_ade", "min"), "{:.2f}") + " / "
                             + num(denoise_stat(run, key + "_fde", "min"), "{:.2f}") for _, run, _ in runs]))
        rows.append(("           mean ADE over the K, px",
                     [num(denoise_stat(run, key + "_ade", "mean"), "{:.2f}") for _, run, _ in runs]))
    rows.append(("           moved from the start, px", [num(denoise_stat(run, "moved", "mean"), "{:.2f}")
                                                         for _, run, _ in runs]))
    rows.append(("Inference  decoder, ms per trajectory", [num(ms(r, "decoder_seconds")) for r in own]))
    rows.append(("           whole model, ms per trajectory", [num(ms(r, "model_seconds")) for r in own]))
    rows.append(("           whole model, s for the split",
                 [num(r["model_seconds"] if r else None, "{:.1f}") for r in own]))
    width = max(len(label) for label, _ in rows) + 2
    lines.append(" " * width + "".join(f"{name:>22}" for name, _, _ in runs))
    lines += [f"  {label:<{width - 2}}" + "".join(f"{value:>22}" for value in values) for label, values in rows]

    sweep_runs = [(name, speed, e, own_r) for (name, _, speed), e, own_r in zip(runs, eff, own) if len(speed) > 1]
    if sweep_runs:
        lines += ["", "  DDIM step sweep with the same weights and noise. minADE and minFDE are in pixels.",
                  "  Decoder and whole-model time are in milliseconds per trajectory."]
    for name, speed, e, _ in sweep_runs:
        where = (f"each chain its own start, steps set for a chain starting at t={e['step_reference'] - 1}"
                 if e["prior_noise"] == "chain" else "from pure noise")
        lines += ["", f"    {name} ({where}; {e['ddim_steps']} steps in the rest of this report)",
                  f"    {'steps':>7}{'per chain':>11}{'minADE':>10}{'minFDE':>10}{'diff minADE':>14}{'diff minFDE':>14}"
                  f"{'decoder':>10}{'model':>10}"]
        for steps in sorted(speed):
            r = speed[steps]
            lines.append(f"    {steps:>7}{num(r['steps_per_chain'], '{:.1f}'):>11}{num(r['min_ade']):>10}"
                         f"{num(r['min_fde']):>10}{num(r['diff_min_ade']):>14}"
                         f"{num(r['diff_min_fde']):>14}{num(ms(r, 'decoder_seconds')):>10}"
                         f"{num(ms(r, 'model_seconds')):>10}")
    if sweep_runs:
        lines += ["", f"  Fewest steps with a final minFDE at most {100 * SPEED_WITHIN:.0f}% above the model's own "
                      f"in the table above:"]
        for name, speed, _, own_r in sweep_runs:
            fit = [s for s in sorted(speed) if speed[s]["min_fde"] <= own_r["min_fde"] * (1 + SPEED_WITHIN)]
            if not fit:
                lines.append(f"    {name:<12}--")
                continue
            r = speed[fit[0]]
            lines.append(f"    {name:<12}{steps_label(r)}: decoder {num(ms(r, 'decoder_seconds'))} ms, whole model "
                         f"{num(ms(r, 'model_seconds'))} ms per trajectory (at {steps_text(own_r['steps'])}: "
                         f"{num(ms(own_r, 'decoder_seconds'))}, {num(ms(own_r, 'model_seconds'))})")
    if len(runs) == 2 and len(runs[0][2]) > 1 and eff[1]["decoder"]:
        speed, base_r = runs[0][2], own[1]
        target = base_r["min_fde"]
        fit = [s for s in sorted(speed) if speed[s]["min_fde"] <= target]
        lines.append(f"  Fewest steps at which the checkpoint's final minFDE is at most the baseline's at "
                     f"{steps_text(base_r['steps'])} ({target:.3f} px):")
        if fit:
            r = speed[fit[0]]
            ratio = lambda key: (f"{base_r[key] / base_r['n_traj'] / (r[key] / r['n_traj']):.2f}x"
                                 if r[key] else "--")
            lines.append(f"    {steps_label(r)} ({r['min_fde']:.3f} px): decoder {num(ms(r, 'decoder_seconds'))} vs "
                         f"{num(ms(base_r, 'decoder_seconds'))} ms per trajectory ({ratio('decoder_seconds')} "
                         f"faster), whole model {num(ms(r, 'model_seconds'))} vs {num(ms(base_r, 'model_seconds'))}"
                         f" ms ({ratio('model_seconds')} faster)")
        else:
            lines.append("    none of the step counts tried")

    # Per agent type: the decoder's own chains
    new = runs[0][1]
    lines += ["", "  Diffusion before the refiner, per agent type: minADE / minFDE, px"]
    lines.append(f"  {'Type':<12}{'N':>6}" + "".join(f"{name:>22}" for name, _, _ in runs))
    if new["denoise"] is not None:
        for k, at in enumerate(agent_type_lis):
            sel = new["denoise"]["cls"] == k
            if not sel.any():
                continue
            cells = []
            for _, run, _ in runs:
                d = run["denoise"]
                if d is None:
                    cells.append("--")
                    continue
                cells.append(f"{np.nanmean(np.nanmin(d['diff_ade'][sel], axis=1)):.2f} / "
                             f"{np.nanmean(np.nanmin(d['diff_fde'][sel], axis=1)):.2f}")
            lines.append(f"  {at:<12}{int(sel.sum()):>6}" + "".join(f"{c:>22}" for c in cells))

    # Paired bootstrap on the decoder's own minADE and minFDE (the same trajectories, the same noise)
    base = runs[1][1] if len(runs) > 1 else None
    if base is not None and new["denoise"] is not None and base["denoise"] is not None and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        lines += ["", f"  Diffusion before the refiner, checkpoint - baseline (95% interval, paired bootstrap, "
                      f"{n_bootstrap} resamples)"]
        for label, key in (("minADE", "diff_ade"), ("minFDE", "diff_fde"), ("start minADE", "start_ade"),
                           ("start minFDE", "start_fde")):
            a = np.nanmin(new["denoise"][key], axis=1)
            b = np.nanmin(base["denoise"][key], axis=1)
            ok = ~(np.isnan(a) | np.isnan(b))
            diff = a[ok] - b[ok]
            boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_bootstrap)])
            low, high = np.percentile(boots, [2.5, 97.5])
            verdict = "better" if high < 0 else ("worse" if low > 0 else "same")
            lines.append(f"    {label:<14}{diff.mean():+9.3f} px  ({100 * diff.mean() / b[ok].mean():+6.1f}%)  "
                         f"[{low:+.3f}, {high:+.3f}]  {verdict}")
    lines.append(sep)
    return lines


def scene_of(video):
    """bookstore_video4 -> bookstore"""
    return video.rsplit("_video", 1)[0]


def constant_velocity(model_module, data, pred_len):
    """Every target's constant-velocity path (N, 1, pred_len, 2), one chain, in its own frame
    (scaled): the mean velocity of its last 3 observed steps kept up (model.cv_endpoint). Nothing
    in it is trained, so it measures how hard the trajectories are"""
    first = np.cumsum([0] + list(data["neighbor_size_lis"]))[:-1]       # targets come first in a window
    ids = np.concatenate([np.arange(i, i + n) for i, n in zip(first, data["pred_num_lis"])])
    obs = data["graph_lis"].nodes["agent"].data["a_n_fea"][torch.as_tensor(ids)][..., :2]
    end = model_module.cv_endpoint(obs.float(), pred_len).cpu().numpy()
    return end[:, None, None, :] * (np.arange(1, pred_len + 1) / pred_len)[None, None, :, None]


def scene_block(goal, train_scenes):
    """SCENE RESULTS: the errors of each scene of the split at the full horizon, beside constant
    velocity's on the same trajectories. train_scenes: the scenes the checkpoint was trained on,
    or None if unknown"""
    first = goal["ade"][:, 0], goal["fde"][:, 0]
    columns = [first[0], first[1], goal["ade"].min(axis=1), goal["fde"].min(axis=1), goal["cv_ade"], goal["cv_fde"]]

    def row(label, sel, note=""):
        values = [np.nanmean(column[sel]) for column in columns]
        ratios = [values[0] / values[4], values[1] / values[5]]
        return (f"  {label:<18}{int(sel.sum()):>6}" + "".join(f"{value:>9.2f}" for value in values)
                + "".join(f"{ratio:>8.2f}" for ratio in ratios) + (f"  {note}" if note else ""))

    scenes = goal["scene"]
    lines = [
        "SCENE RESULTS  (full horizon, pixels, every trajectory counts once)",
        "-" * 100,
        "  ADE, FDE: the first chain. CV: constant velocity from the last 3 observed steps, nothing trained,",
        "  so it shows how hard each scene is. ADE/CV, FDE/CV: the model's error over it, below 1 = better.",
        "  Compare these ratios between splits: raw errors also differ because the splits differ in difficulty.",
        f"  {'Scene':<18}{'N':>6}" + "".join(f"{name:>9}" for name in
                                             ("ADE", "FDE", "minADE", "minFDE", "CV ADE", "CV FDE"))
        + f"{'ADE/CV':>8}{'FDE/CV':>8}",
        "  " + "-" * 96,
        row("ALL", np.ones(len(scenes), dtype=bool)),
    ]
    if train_scenes is not None:
        seen = np.isin(scenes, sorted(train_scenes))
        if not seen.all():
            if seen.any():
                lines.append(row("in training", seen))
            lines.append(row("not in training", ~seen))
    lines.append("")
    for scene in np.unique(scenes):
        unseen = train_scenes is not None and scene not in train_scenes
        lines.append(row(scene, scenes == scene, "not in training" if unseen else ""))
    lines.append("=" * 80)
    return lines


HISTORY_TAGS = (("total", "Train_Epoch/loss"), ("diffusion", "Train_Epoch/diffusion_loss"),
                ("refiner", "Train_Epoch/refiner_loss"), ("goal", "Train_Epoch/goal_loss"),
                ("ranker", "Train_Epoch/ranker_loss"),
                ("ADE", "Val/ade_selection_pixels"), ("FDE", "Val/fde_selection_pixels"),
                ("minADE", "Val/min_ade_selection_pixels"), ("minFDE", "Val/min_fde_selection_pixels"))


def training_history_block(checkpoint_path, saved_epoch, curriculum_epochs):
    """TRAINING HISTORY: each epoch's mean training losses and the validation metrics checkpoints
    are selected on, from the TensorBoard logs train.py writes beside the snapshot folder
    (logs/<run>/tensorboard). A resumed run logs to a new folder, so its earlier epochs are in the
    folder it was resumed from"""
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path))), "tensorboard")
    lines = ["TRAINING HISTORY  (one row per epoch)", "-" * 100]
    history = {}
    if os.path.isdir(folder):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(folder, size_guidance={"scalars": 0})
        events.Reload()
        logged = set(events.Tags()["scalars"])
        for name, tag in HISTORY_TAGS:
            for event in (events.Scalars(tag) if tag in logged else ()):
                history.setdefault(event.step, {})[name] = event.value
    if not history:
        return lines + [f"  No training losses found: {folder} is missing or has none.", "=" * 80]

    names = [name for name, _ in HISTORY_TAGS]
    lines += [
        f"  From {folder}",
        "  Train: mean loss over the epoch's batches, with dropout on, as optimised (scaled units; the refiner",
        f"  loss x {SCALE_FACTOR:g} is pixels). Val: pixels, every trajectory counts once.",
        "  Overfitting: the training losses keep falling while the val columns stop improving and rise.",
        f"  Up to epoch {curriculum_epochs} the goals are blended with the true endpoint and the ranker's loss is not in the",
        "  total, so compare losses only after it.",
        "",
        f"  {'':>6}{'------------------ train ------------------':>45}{'-------------- val --------------':>38}",
        f"  {'epoch':>6}" + "".join(f"{name:>9}" for name in names[:5]) + "  " + "".join(f"{name:>9}" for name in names[5:]),
    ]
    for epoch in sorted(history):
        cells = [f"{history[epoch][name]:>9.{4 if i < 5 else 2}f}" if name in history[epoch] else f"{'--':>9}"
                 for i, name in enumerate(names)]
        lines.append(f"  {epoch:>6}" + "".join(cells[:5]) + "  " + "".join(cells[5:])
                     + ("  <- this checkpoint" if epoch == saved_epoch else ""))
    lines.append("")
    after = [epoch for epoch in sorted(history) if epoch > curriculum_epochs]
    for name in names:
        values = [(history[epoch][name], epoch) for epoch in after if name in history[epoch]]
        if values:
            low, last = min(values), values[-1]
            lines.append(f"  {('train ' if name in names[:5] else 'val ') + name:<16} lowest {low[0]:.4f} at epoch {low[1]}, "
                         f"last {last[0]:.4f} at epoch {last[1]}")
    lines.append("=" * 80)
    return lines


def evaluate(model, model_module, loader, args, device, agent_type_lis, length_lis, metric_type_lis):
    """One pass over the split. It reseeds first, so every pass draws the same sampling noise (a
    baseline's chains get the new checkpoint's noise). Returns the standard-metric meters, the
    ranker rows (with a ranker) and, in batch order, the per-trajectory inputs of the GOAL HEAD
    diagnostics and of the comparison"""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    recorder = {
        f"{at}_{ln}_{mt}": AverageMeter()
        for at in agent_type_lis
        for ln in length_lis
        for mt in metric_type_lis
    }

    # Ranker results (with a ranker): every chain's error at the full horizon, in the ranker's
    # order, with the ranker's outputs for it. Per type, every trajectory counts once.
    use_ranker = getattr(model, "use_ranker", False)
    ranker_rows = {at: [] for at in agent_type_lis}
    # GOAL HEAD rows: every target of every batch; GOAL DISTRIBUTION rows (goal distribution only)
    goal_rows = []
    dist_rows = []
    # Map compliance: each chain's and the GT's deepest point inside a forbidden shape, px
    map_rows = {at: [] for at in agent_type_lis}

    # PRIOR AND EFFICIENCY rows: per chain, where the diffusion started and where it ended before
    # the refiner (the inference time comes from speed_pass)
    denoise_rows = []

    print("\nRunning evaluation ...")
    t0 = time.perf_counter()

    with torch.no_grad():
        for batch_idx, data in enumerate(loader):
            if data is None:
                continue

            data["is_train"] = False
            data["gpu"] = max(args.gpu, 0)
            for key in data["cuda_tensor_lis"]:
                data[key] = data[key].to(device, non_blocking=True)

            trajectories, pred_bool_type_lis, agent_types = model(data)

            # trajectories: (N_agents, K, pred_len, 2)
            # refiner output is positions; raw diffusion output is velocities
            output_is_positions = getattr(model, "output_is_positions", False)
            if output_is_positions:
                pred_positions = trajectories.cpu().numpy()
            else:
                pred_positions = torch.cumsum(trajectories, dim=2).cpu().numpy()

            label_pos  = data["label_pos_lis"]
            label_mask = data["label_mask_lis"]

            pos_t = trajectories if output_is_positions else torch.cumsum(trajectories, dim=2)
            geom, forbid = data["map_geom_lis"], data["map_forbid_mask_lis"]
            depth_k = (model_module.map_depth(model_module.densify_path(pos_t), geom, forbid)
                       .amax(dim=-1) * SCALE_FACTOR).cpu().numpy()                  # (N, K)
            depth_gt = (model_module.map_depth(model_module.densify_path(label_pos), geom, forbid)
                        .amax(dim=-1) * SCALE_FACTOR).cpu().numpy()                 # (N,)
            if getattr(model, "last_goal_prob", None) is not None:
                dist_rows.append(goal_distribution_rows(model, label_pos[:, -1]))

            # The single answer: chain 0, or for bikers with --biker_top1_mean its mean with the 2
            # nearest chains
            top1_t, depth_top1 = pos_t[:, 0], None
            if args.biker_top1_mean:
                is_biker = pred_bool_type_lis[agent_type_lis.index("BIKER")]
                top1_t = torch.where(is_biker[:, None, None], model_module.mean_with_nearest(pos_t), top1_t)
                depth_top1 = (model_module.map_depth(model_module.densify_path(top1_t), geom, forbid)
                              .amax(dim=-1) * SCALE_FACTOR).cpu().numpy()           # (N,)
            top1_np = top1_t.cpu().numpy()

            if use_ranker:
                # Both come in the same order as the returned chains
                goals_np = model.last_predicted_goals.cpu().numpy()                      # (N, K, 2)
                perr_np = model.last_pred_error.cpu().numpy()   # (N, K), already pixels: no SCALE_FACTOR

            # The goal heads in head order and every chain's error, for the GOAL HEAD block and the
            # comparison; s_n as the model computed it
            labels_np, masks_np = label_pos.cpu().numpy(), label_mask.cpu().numpy()
            ade_all, fde_all = chain_errors(pred_positions, labels_np, masks_np, scale_factor=SCALE_FACTOR)
            cv_ade, cv_fde = chain_errors(constant_velocity(model_module, data, args.pred_len), labels_np,
                                          masks_np, scale_factor=SCALE_FACTOR)
            chain_start = getattr(model, "last_chain_start", None)
            if chain_start is not None:
                start_np = chain_start.cpu().numpy()
                diffused_np = model.last_diffusion_positions.cpu().numpy()
                start_ade, start_fde = chain_errors(start_np, labels_np, masks_np, scale_factor=SCALE_FACTOR)
                diff_ade, diff_fde = chain_errors(diffused_np, labels_np, masks_np, scale_factor=SCALE_FACTOR)
                row = {"start_ade": start_ade, "start_fde": start_fde, "diff_ade": diff_ade, "diff_fde": diff_fde,
                       "moved": np.linalg.norm(diffused_np - start_np, axis=-1).mean(axis=-1) * SCALE_FACTOR,
                       "cls": agent_types.cpu().numpy()}
                # each chain's first timestep and number of DDIM steps (model.py's decoder stashes them)
                if getattr(model.diffusion_decoder, "last_chain_t0", None) is not None:
                    row["t0"] = model.diffusion_decoder.last_chain_t0.cpu().numpy()
                    row["steps"] = model.diffusion_decoder.last_chain_steps.cpu().numpy()
                denoise_rows.append(row)
            goal_logits = model.last_goal_logits
            goal_rows.append({
                "goals": model.last_goals_head_order.cpu().numpy(),                 # (N, K, 2)
                "first": model.last_predicted_goals[:, 0].cpu().numpy(),            # (N, 2)
                "conf": goal_logits.cpu().numpy() if goal_logits is not None else None,
                "gt": labels_np[:, -1],
                "goal_valid": masks_np[:, -1] != 0,    # no true goal without the last step
                "s": goal_scale(model, model_module, agent_types, args.pred_len),
                "cls": agent_types.cpu().numpy(),
                "ade": ade_all,                                                      # (N, K) px
                "fde": fde_all,
                "cv_ade": cv_ade[:, 0],                                              # (N,) px
                "cv_fde": cv_fde[:, 0],
                "scene": np.repeat([scene_of(video) for video in data["case_id_lis"]], data["pred_num_lis"]),
            })

            for type_idx, at in enumerate(agent_type_lis):
                mask = pred_bool_type_lis[type_idx].cpu().numpy()
                if mask.sum() == 0:
                    continue

                preds  = pred_positions[mask]          # (M, K, pred_len, 2)
                labels = label_pos[mask].cpu().numpy()  # (M, pred_len, 2)
                masks  = label_mask[mask].cpu().numpy() # (M, pred_len)

                # The ranker's pick (chain 0; without a ranker the most likely goal's chain), or the
                # bikers' mean of it and its 2 nearest
                best_pred = top1_np[mask]
                map_rows[at].append({"chains": depth_k[mask], "gt": depth_gt[mask],
                                     "top1": depth_k[mask][:, 0] if depth_top1 is None else depth_top1[mask]})

                if use_ranker:
                    ade_k, fde_k = chain_errors(preds, labels, masks, scale_factor=SCALE_FACTOR)
                    goal_dist = np.linalg.norm(goals_np[mask] - labels[:, -1][:, np.newaxis], axis=-1)
                    goal_dist[masks[:, -1] == 0] = np.nan    # no true goal without the last step
                    if not getattr(model, "use_goal_predictor", True):
                        goal_dist[:] = np.nan                # no goals: the goal column is not shown
                    ranker_rows[at].append({"ade": ade_k, "fde": fde_k, "goal_dist": goal_dist,
                                            "pred_err": perr_np[mask]})

                for ln in length_lis:
                    res, cnt = cal_ade_fde(
                        best_pred[:, :ln, :], labels[:, :ln, :], masks[:, :ln],
                        scale_factor=SCALE_FACTOR
                    )
                    if res is not None:
                        recorder[f"{at}_{ln}_ade"].update(res[0], cnt[0])
                        recorder[f"{at}_{ln}_fde"].update(res[1], cnt[1])

                    res, cnt = cal_min_ade_fde(
                        preds[:, :, :ln, :], labels[:, :ln, :], masks[:, :ln],
                        scale_factor=SCALE_FACTOR
                    )
                    if res is not None:
                        recorder[f"{at}_{ln}_min_ade"].update(res[0], cnt[0])
                        recorder[f"{at}_{ln}_min_fde"].update(res[1], cnt[1])

            if (batch_idx + 1) % 20 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  [{batch_idx + 1}/{len(loader)}]  {elapsed:.1f}s")

    elapsed_total = time.perf_counter() - t0
    print(f"Evaluation and scoring done in {elapsed_total:.1f}s")
    decoder = getattr(model, "diffusion_decoder", None)
    efficiency = {
        "decoder": decoder is not None,
        "ddim_steps": None if decoder is None else model.ddim_steps,
        "prior_noise": getattr(model, "prior_noise", "none"),
        "prior_noise_ratio": getattr(model, "prior_noise_ratio", None),
        "step_reference": getattr(decoder, "step_reference", None),
        "timesteps": None if decoder is None else decoder.num_timesteps,
        "target": None if decoder is None else getattr(decoder, "target", "noise"),
    }
    denoise = ({key: np.concatenate([row[key] for row in denoise_rows], axis=0) for key in denoise_rows[0]}
               if denoise_rows else None)
    goal = {key: (np.concatenate([row[key] for row in goal_rows], axis=0) if goal_rows[0][key] is not None
                  else None) for key in goal_rows[0]}
    dist = ({key: np.concatenate([row[key] for row in dist_rows], axis=0) for key in dist_rows[0]}
            if dist_rows else None)
    return {"recorder": recorder, "ranker_rows": ranker_rows, "goal": goal, "elapsed": elapsed_total,
            "use_ranker": use_ranker, "use_goal_predictor": getattr(model, "use_goal_predictor", True),
            "dist": dist, "map_rows": map_rows, "efficiency": efficiency, "denoise": denoise,
            "use_prior": getattr(model, "use_prior", False)}


def comparison_arrays(model_module, goal, valid, use_ranker, rho):
    """One pass's per-trajectory arrays for the comparison, over the trajectories `valid`: the
    goal-head ones (model.goal_head_agent_arrays) and the chain errors at the full horizon"""
    arrays = model_module.goal_head_agent_arrays(
        goal["goals"][valid], goal["gt"][valid], goal["s"][valid], SCALE_FACTOR,
        first_goal=goal["first"][valid],
        conf_logits=goal["conf"][valid] if goal["conf"] is not None else None, rho=rho)
    ade, fde = goal["ade"][valid], goal["fde"][valid]
    arrays.update({
        "min_ade": ade.min(axis=1), "min_fde": fde.min(axis=1),
        "random_ade": ade.mean(axis=1), "random_fde": fde.mean(axis=1),
        "ade": ade[:, 0], "fde": fde[:, 0],
        # a ranking measure, so only with a ranker (without one, chain 0 is the most likely goal's)
        "hit1": (ade.argmin(axis=1) == 0) * 100.0 if use_ranker else None,
    })
    return arrays


def comparison_summary(model_module, arrays, idx=None):
    """Every COMPARE_METRICS value of the trajectories idx (default: all)"""
    summary = model_module.goal_head_summary(arrays, idx)
    for key in CHAIN_KEYS:
        values = arrays[key]
        summary[key] = None if values is None else (values if idx is None else values[idx]).mean()
    return summary


def metric_verdict(interval, better):
    """better / worse when the 95% interval of new - baseline excludes 0, read in the metric's
    better direction; same when it contains 0; -- when the metric is not judged"""
    if interval is None or better is None or np.isnan(interval).any():
        return "--"
    if interval[0] > 0:
        return "better" if better == "higher" else "worse"
    if interval[1] < 0:
        return "better" if better == "lower" else "worse"
    return "same"


def group_verdict(verdicts):
    """better if a metric is better and none worse, worse the reverse, mixed if both, same if
    neither; -- without a judged metric"""
    verdicts = [v for v in verdicts if v != "--"]
    better, worse = "better" in verdicts, "worse" in verdicts
    if better and worse:
        return "mixed"
    return "better" if better else "worse" if worse else "same" if verdicts else "--"


def overall_verdict(group_verdicts):
    """BETTER if a group is better and none worse or mixed, WORSE the reverse, NO CLEAR CHANGE if
    every judged group is the same, MIXED otherwise"""
    judged = [v for v in group_verdicts if v != "--"]
    if not judged:
        return "NOT JUDGED"
    if "better" in judged and not any(v in ("worse", "mixed") for v in judged):
        return "BETTER"
    if "worse" in judged and not any(v in ("better", "mixed") for v in judged):
        return "WORSE"
    if all(v == "same" for v in judged):
        return "NO CLEAR CHANGE"
    return "MIXED"


def compare_lines(arrays_new, arrays_base, cls, model_module, agent_type_lis, split, pred_len,
                  n_bootstrap, seed, new_info, base_info, same_ranking, goals_ok=True):
    """The CHECKPOINT vs BASELINE block. arrays_new / arrays_base: comparison_arrays of the two
    passes over the same trajectories, cls (n,) their agent types; new_info / base_info: (path,
    description lines); same_ranking: both rank their chains the same way (the top-1 group);
    goals_ok False (a model without a goal predictor): the goal metrics are not judged"""
    rng = np.random.default_rng(seed)
    tables = []
    for name, members in [("ALL", np.arange(len(cls)))] + [
            (at, np.flatnonzero(cls == c)) for c, at in enumerate(agent_type_lis)]:
        if len(members) == 0:
            continue
        s_new = comparison_summary(model_module, arrays_new, members)
        s_base = comparison_summary(model_module, arrays_base, members)
        goal_metric = lambda key, group: group in GOAL_GROUPS or key in ("first", "conf")
        judged = [key for key, _, better, group in COMPARE_METRICS
                  if better is not None and (group != "top-1" or same_ranking)
                  and (goals_ok or not goal_metric(key, group))
                  and s_new[key] is not None and s_base[key] is not None]
        # Paired bootstrap: the same resample of the trajectories for both checkpoints
        intervals = {}
        if len(members) >= MIN_TRAJ_FOR_VERDICT and judged and n_bootstrap > 0:
            diffs = {key: np.empty(n_bootstrap) for key in judged}
            for b in range(n_bootstrap):
                idx = members[rng.integers(0, len(members), len(members))]
                b_new = comparison_summary(model_module, arrays_new, idx)
                b_base = comparison_summary(model_module, arrays_base, idx)
                for key in judged:
                    diffs[key][b] = b_new[key] - b_base[key]
            intervals = {key: np.percentile(diffs[key], [2.5, 97.5]) for key in judged}
        rows = [(key, label, better, group, s_base[key], s_new[key], intervals.get(key),
                 metric_verdict(intervals.get(key), better))
                for key, label, better, group in COMPARE_METRICS]
        verdicts = {group: group_verdict([row[7] for row in rows if row[3] == group]) for group in COMPARE_GROUPS}
        tables.append((name, len(members), rows, verdicts, s_new, s_base))

    def text(value, signed=False):
        """3 decimals, or scientific notation for a value too small for them"""
        if value == 0 or abs(value) >= 0.01:
            return f"{value:+.3f}" if signed else f"{value:.3f}"
        return f"{value:+.2e}" if signed else f"{value:.2e}"

    def num(value, signed=False):
        return f"{'--':>10}" if value is None else f"{text(value, signed):>10}"

    def rel(change, v_base):
        return f"{'--':>8}" if change is None or not v_base else f"{100 * change / abs(v_base):>+7.1f}%"

    def interval_text(interval):
        return "--" if interval is None else f"[{text(interval[0], True)}, {text(interval[1], True)}]"

    lines = [
        f"CHECKPOINT vs BASELINE  ({split.upper()} split, {pred_len} steps = {pred_len * 0.4:.1f}s, pixels)",
        "-" * 80,
    ]
    for tag, (path, desc) in (("new", new_info), ("baseline", base_info)):
        lines.append(f"  {tag:<9}: {path}")
        lines += [f"  {'':<9}  {line}" for line in desc]
    lines += [
        "  Both are run here on the same trajectories with the same code, seed and sampling noise;",
        "  s_n, r_n and the floors are the new checkpoint's, for both.",
        "  change   : new - baseline (rel: % of the baseline); 95% interval: paired bootstrap over the",
        f"             trajectories, {n_bootstrap} resamples (seed {seed})",
        "  verdict  : better / worse when the interval excludes 0, read in the metric's better direction;",
        f"             same when it contains 0; -- not judged (no better direction, or fewer than "
        f"{MIN_TRAJ_FOR_VERDICT} trajectories)",
        "  group    : better if a metric is better and none worse, worse the reverse, mixed if both,",
        "             same if neither",
        "  overall  : BETTER if a group is better and none worse or mixed, WORSE the reverse,",
        "             NO CLEAR CHANGE if every group is the same, MIXED otherwise",
    ]
    if not same_ranking:
        lines += ["  top-1    : not judged -- one has a ranker and the other not, so their first chains",
                  "             differ by construction, whatever the goals"]
    if not goals_ok:
        lines += ["  goals    : not judged -- a model without a goal predictor has no goals to compare"]

    widths = [max(len(group), 6) + 2 for group in COMPARE_GROUPS]
    lines += ["", "  Diagnosis (group verdicts; each group's metrics are in the tables below)",
              (f"  {'Type':<12}{'N':>6}  " + "".join(f"{group:<{w}}" for group, w in zip(COMPARE_GROUPS, widths))).rstrip()]
    for name, n, _, verdicts, _, _ in tables:
        lines.append((f"  {name:<12}{n:>6}  " + "".join(f"{verdicts[group]:<{w}}"
                                                      for group, w in zip(COMPARE_GROUPS, widths))).rstrip())
    overall = overall_verdict(tables[0][3].values())
    lines += ["", f"  OVERALL, every trajectory: {overall} -- {OVERALL_TEXT[overall]}"]

    for name, n, rows, verdicts, s_new, s_base in tables:
        note = "" if n >= MIN_TRAJ_FOR_VERDICT else f"; fewer than {MIN_TRAJ_FOR_VERDICT}, not judged"
        lines += ["", f"  {name}  ({n} trajectories{note})",
                  f"    {'metric':<36}{'better':>7}{'baseline':>10}{'new':>10}{'change':>10}{'rel':>8}  "
                  f"{'95% interval':<24}verdict"]
        for group in COMPARE_GROUPS:
            shown = [row for row in rows if row[3] == group and not (row[4] is None and row[5] is None)]
            if not shown:
                continue
            lines.append(f"    {group}: {verdicts[group]}")
            for _, label, better, _, v_base, v_new, interval, verdict in shown:
                change = None if v_base is None or v_new is None else v_new - v_base
                lines.append(f"      {label:<34}{better or '--':>7}{num(v_base)}{num(v_new)}{num(change, True)}"
                             f"{rel(change, v_base)}  {interval_text(interval):<24}{verdict}")
        if name == "ALL":
            K = len(s_new["win_rates"])
            lines.append(f"    win % per head (chance {100 / K:.1f}%):")
            for start in range(0, K, 10):
                heads = range(start, min(start + 10, K))
                lines += ["      head    " + "".join(f"{k:>6d}" for k in heads),
                          "      baseline" + "".join(f"{s_base['win_rates'][k]:>6.1f}" for k in heads),
                          "      new     " + "".join(f"{s_new['win_rates'][k]:>6.1f}" for k in heads)]
    lines.append("=" * 80)
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def comparison_block(recorder, agent_type_lis, length_lis, metric_keys, num_prediction, split):
    """The trajectory metrics of the report

    recorder holds one AverageMeter per (agent type, horizon, metric), keyed
    "<TYPE>_<steps>_<metric>"; metric_keys maps ADE, FDE, minADE and minFDE to the recorder's
    metric names. All numbers are in pixels.

    STANDARD METRICS are the ones published SDD results report: at the full horizon (the last of
    length_lis), ADE averages the error over every predicted step and FDE takes the last step.
    ADE/FDE: the model's first trajectory (the ranker's pick, or its first chain without a
    ranker); minADE/minFDE: the best of the K, each chosen on its own. Sample-weighted: every
    trajectory counts once, whatever its agent type (on val, its minADE / minFDE are what
    best_min_ade.pt / best_min_fde.pt were chosen on). Type-averaged: every agent type with
    trajectories weighs the same. INTERMEDIATE HORIZONS: the same metrics at the shorter
    horizons, kept apart because they are not the standard metric.
    """
    names = ["ADE", "FDE", "minADE", "minFDE"]
    full = length_lis[-1]

    def meter(agent_type, length, name):
        return recorder[f"{agent_type}_{length}_{metric_keys[name]}"]

    counts = {agent_type: int(meter(agent_type, full, "ADE").count) for agent_type in agent_type_lis}
    total = sum(counts.values())
    present = [agent_type for agent_type in agent_type_lis if counts[agent_type] > 0]

    def sample_weighted(length):
        values = []
        for name in names:
            meters = [meter(agent_type, length, name) for agent_type in agent_type_lis]
            count = sum(m.count for m in meters)
            values.append(sum(m.sum for m in meters) / count if count > 0 else float('nan'))
        return values

    def type_averaged(length):
        return [sum(meter(agent_type, length, name).avg for agent_type in present) / len(present)
                if present else float('nan') for name in names]

    def per_type(length, agent_type):
        return [meter(agent_type, length, name).avg if counts[agent_type] > 0 else float('nan')
                for name in names]

    def row(label, n, values):
        return f"    {label:<22}{n:>6}" + "".join(f"{value:>10.4f}" for value in values)

    header = f"    {'':<22}{'N':>6}" + "".join(f"{name:>10}" for name in names)
    lines = [
        "STANDARD METRICS  (as in published SDD results)",
        "-" * 80,
        f"  {split.upper()} split, {total} trajectories, K = {num_prediction} (--num_prediction), "
        "errors in pixels",
        f"  Horizon: all {full} predicted steps ({full * 0.4:.1f} s). ADE: mean error over the "
        f"{full} steps;",
        f"  FDE: error at step {full}.",
        "  ADE, FDE      : the model's first trajectory (the ranker's pick, or its first",
        "                  chain without a ranker)",
        f"  minADE, minFDE: the best of the {num_prediction} trajectories, picked separately for each",
        "",
        "  Sample-weighted (every trajectory counts once):",
        header,
        row("ALL", total, sample_weighted(full)),
        "",
        f"  Type-averaged (each of the {len(present)} agent types weighs 1/{len(present)}):",
        header,
        row("ALL", total, type_averaged(full)),
        "",
        "  Per agent type:",
        header,
    ]
    lines += [row(agent_type, counts[agent_type], per_type(full, agent_type)) for agent_type in agent_type_lis]
    lines += [
        "=" * 80,
        "INTERMEDIATE HORIZONS  (the same metrics at shorter horizons; not standard)",
        "-" * 80,
        header,
    ]
    for length in length_lis[:-1]:
        lines.append(f"  {length} steps ({length * 0.4:.1f} s):")
        lines.append(row("ALL, sample-weighted", total, sample_weighted(length)))
        lines.append(row("ALL, type-averaged", total, type_averaged(length)))
        lines += [row(agent_type, counts[agent_type], per_type(length, agent_type)) for agent_type in agent_type_lis]
    lines.append("=" * 80)
    return lines


def main():
    parser = argparse.ArgumentParser("hdgt_full evaluation")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the checkpoint, e.g. best_min_fde.pt or best_min_ade.pt")
    parser.add_argument("--data_folder", type=str, default="../sdd/",
                        help="Root SDD folder (contains train/ and test/)")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"],
                        help="'val' (default) = the TrajNet validation videos, safe to "
                             "run as often as you like. 'test' = the final holdout; "
                             "run it once, at the end. 'train' = the videos the model was "
                             "trained on: a check for overfitting, not a result; adds the "
                             "training losses to the report.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_worker", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    parser.add_argument("--model_module", type=str, default="model",
                        help="the model file to load (model = model.py); another one, e.g. the model.py "
                             "train.py copied into an older run's log folder, must take the same settings")
    # Everything about the model is read from the checkpoint. The options below change how
    # --checkpoint is evaluated (not the baseline), each with its own report name.
    parser.add_argument("--ddim_steps", type=int, default=None,
                        help="DDIM sampling step setting for evaluation (default: the checkpoint's own)")
    # Buses through the car weights: the checkpoint's setting by default; True on a checkpoint
    # trained without it tries that on the trained weights
    parser.add_argument("--bus_as_car", type=str, default=None)
    # Bikers' single answer (ADE/FDE): the first chain averaged with its 2 nearest chains.
    # Evaluation only; the K chains (minADE/minFDE) stay as returned
    parser.add_argument("--biker_top1_mean", type=str, default="False")
    # How a goal-distribution checkpoint picks its K goals: the checkpoint's own unless given
    parser.add_argument("--goal_pick", type=str, default=None, choices=["kmeans", "flat", "reserve", "sinkhorn"])
    parser.add_argument("--goal_pick_iters", type=int, default=None)
    parser.add_argument("--goal_pick_alpha", type=float, default=None)
    parser.add_argument("--goal_pick_reserve", type=int, default=None)
    parser.add_argument("--goal_pick_reserve_alpha", type=float, default=None)
    parser.add_argument("--goal_pick_floor", type=float, default=None)
    parser.add_argument("--baseline_checkpoint", type=str, default=None,
                        help="another hdgt_full checkpoint (e.g. an ablation), evaluated on the same trajectories "
                             "with the same noise and compared with --checkpoint (CHECKPOINT vs BASELINE)")
    parser.add_argument("--baseline_ddim_steps", type=int, default=None,
                        help="DDIM sampling step setting for the baseline (default: its checkpoint's own)")
    parser.add_argument("--n_bootstrap", type=int, default=1000,
                        help="paired bootstrap resamples behind the comparison's 95%% intervals")
    parser.add_argument("--speed_steps", type=str, default="none",
                        help="additional DDIM settings to benchmark (comma-separated, e.g. 1,5). "
                             "Defaults to timing each model at its evaluation setting only")

    args = parser.parse_args()
    if args.baseline_ddim_steps is not None and args.baseline_checkpoint is None:
        parser.error("--baseline_ddim_steps needs --baseline_checkpoint")
    try:
        extra_steps = [] if args.speed_steps == "none" else [int(item) for item in args.speed_steps.split(",")
                                                               if item.strip()]
    except ValueError:
        parser.error(f"--speed_steps {args.speed_steps}: comma-separated step counts, or none")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------------------
    for path in (args.checkpoint, args.baseline_checkpoint):
        if path is not None and not os.path.isfile(path):
            print(f"ERROR: checkpoint not found: {path}")
            sys.exit(1)

    print("=" * 80)
    print("hdgt_full — evaluation")
    print("=" * 80)
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Device     : {device}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved_epoch = checkpoint.get("epoch", "?")
    saved_val   = checkpoint.get("val_loss", float("nan"))
    saved_metric = checkpoint.get("select_metric", "min_fde")
    # A checkpoint without the stamp counts as selected on the test set, the worse of the two,
    # so it cannot pass itself off as clean
    select_split = checkpoint.get("select_split", "test")
    print(f"Saved epoch: {saved_epoch}   |   selected on {saved_metric} = "
          f"{saved_val:.4f} px  (on the {select_split.upper()} split)")
    if select_split == "test":
        print("WARNING: this checkpoint was selected on the TEST set. Test numbers "
              "from it are\n         optimistic. Retrain with --use_val_split True "
              "for a clean final result.")
    trained_split = checkpoint.get("track_split", "sdd/train (hdgt_full)")
    if trained_split != TRACK_FOLDER:
        print(f"WARNING: this checkpoint was trained on another split of SDD ({trained_split}): its "
              f"training videos\n         include {TRACK_FOLDER}'s validation and test videos, so these "
              f"numbers are optimistic.")

    # The model as trained, with the evaluation overrides
    model_module = importlib.import_module(args.model_module)
    settings = trained_settings(checkpoint)
    comp = components_of(settings)
    pick_override = {key: getattr(args, key) for key in PICK_FLAGS if getattr(args, key) is not None}
    ddim_steps = comp["ddim_steps"] if args.ddim_steps is None else args.ddim_steps
    overrides = {**pick_override, "ddim_steps": ddim_steps}
    if comp["prior_noise"] == "same start":
        print("ERROR: this checkpoint's prior started every chain at the same timestep, a version this code no "
              "longer has; evaluate it with the code it was trained with")
        sys.exit(1)
    model = build_model(model_module, checkpoint, settings, device, overrides)
    floors = model.goal_class_floors().cpu()
    ranker_desc = ranker_desc_of(comp)
    # The loader and the metrics: the checkpoint's horizon and K
    args.obs_len, args.pred_len, args.num_prediction = comp["obs_len"], comp["pred_len"], comp["num_prediction"]
    base_comp = None
    if args.baseline_checkpoint is not None:
        base_comp = components_of(trained_settings(torch.load(args.baseline_checkpoint, map_location="cpu")))
        if base_comp["prior_noise"] == "same start":
            print("ERROR: the baseline's prior started every chain at the same timestep, a version this code no "
                  "longer has")
            sys.exit(1)
        for key in ("obs_len", "pred_len", "num_prediction"):
            if base_comp[key] != comp[key]:
                print(f"ERROR: the baseline was trained with --{key} {base_comp[key]}, the checkpoint with "
                      f"{comp[key]}: they cannot be compared on the same trajectories")
                sys.exit(1)
    # The loader: map nodes when either model has them (a model without them reads the agent
    # nodes and edges only); the image patches when either ranker reads them; the bus setting the
    # checkpoint was trained with unless --bus_as_car is given, and the baseline must agree
    readers = [c for c in (comp, base_comp) if c is not None and c["use_ranker"] and c["ranker_image"]]
    if len({(c["ranker_image_size"], c["ranker_image_px"]) for c in readers}) > 1:
        print("ERROR: the two checkpoints' rankers read image patches of different sizes")
        sys.exit(1)
    args.use_map_nodes = comp["use_map_nodes"] or bool(base_comp and base_comp["use_map_nodes"])
    args.ranker_image = bool(readers)
    if readers:
        args.ranker_image_size, args.ranker_image_px = readers[0]["ranker_image_size"], readers[0]["ranker_image_px"]
    trained_bus_as_car = comp["bus_as_car"]
    args.bus_as_car = trained_bus_as_car if args.bus_as_car is None else flag_on(args.bus_as_car)
    if base_comp is not None and base_comp["bus_as_car"] != args.bus_as_car:
        print(f"ERROR: the baseline was trained with --bus_as_car {base_comp['bus_as_car']}, the loader uses "
              f"{args.bus_as_car}: pass --bus_as_car {base_comp['bus_as_car']} or compare checkpoints trained alike")
        sys.exit(1)
    args.biker_top1_mean = flag_on(args.biker_top1_mean)
    on = lambda v: "ON" if v else "OFF"
    step_label = f", DDIM step setting={ddim_steps}" if comp["use_diffusion"] else ""
    if comp["original_hdgt"]:
        print("ORIGINAL HDGT (v0): regression + classification heads")
    print(f"Model loaded — prior={on(comp['use_prior'])}, goal predictor={comp['goal_predictor'] or 'OFF'}, "
          f"diffusion={on(comp['use_diffusion'])}{step_label}, refiner={on(comp['use_refiner'])}, ranker={ranker_desc}, "
          f"map nodes={on(comp['use_map_nodes'])}, map for the paths: {path_map_desc_of(comp)}, "
          f"K={args.num_prediction} predictions per agent")

    # The goal predictor it was trained with
    goal_desc = goal_settings(settings, pick_override)
    rho = model_module.GOAL_CLOSE_RHO
    print(f"Goal predictor: {goal_desc}")
    del checkpoint

    # ------------------------------------------------------------------
    # Load evaluation dataset (--split: val, test or train)
    # ------------------------------------------------------------------
    test_files = resolve_split_files(args.data_folder, args.split)
    if len(test_files) == 0:
        print(f"ERROR: no .pickle files found for split '{args.split}' "
              f"under {args.data_folder}")
        sys.exit(1)

    if args.split == "test":
        print("\n" + "!" * 80)
        print("Evaluating on the TEST set — the final holdout. Every look at it "
              "costs a little\nof its value as an unbiased estimate. Use --split val "
              "while iterating.")
        print("!" * 80)
    elif args.split == "train":
        print("\nEvaluating on the TRAINING videos: a check for overfitting, not a result.")

    print(f"\n{args.split.capitalize()} files ({len(test_files)}):")
    for f in test_files:
        print(f"  {os.path.basename(f)}")

    test_dataset = SDDDataset(test_files, obs_len=args.obs_len, pred_len=args.pred_len,
                              rank_image=rank_image_settings(args))
    # Balanced batches as in the original HDGT: no shuffling, and the left-over samples as a last
    # batch, so every trajectory is evaluated
    test_sizes = np.array([sample['agent_feature'].shape[0] for sample in test_dataset.samples])
    test_sampler = BalancedBatchSampler(test_sizes, seed_num=args.seed, gpu=0, gpu_cnt=1,
                                        batch_size=args.batch_size, is_train=False, keep_remainder=True)
    test_loader = DataLoader(
        test_dataset,
        batch_sampler=test_sampler,
        pin_memory=(device.type == "cuda"),
        collate_fn=partial(SDD_collate_fn, args=args, is_train=False),
        num_workers=args.num_worker,
    )
    print(f"Samples: {len(test_dataset)}   |   Batches: {len(test_loader)}")

    # ------------------------------------------------------------------
    # Evaluation: the checkpoint, then the baseline on the same batches and noise
    # ------------------------------------------------------------------
    length_lis     = [int(args.pred_len * 0.4), int(args.pred_len * 0.65), args.pred_len]
    agent_type_lis = ["PEDESTRIAN", "BIKER", "CAR", "BUS", "CART", "SKATER"]
    metric_type_lis = ["ade", "fde", "min_ade", "min_fde"]

    new = evaluate(model, model_module, test_loader, args, device, agent_type_lis, length_lis,
                   metric_type_lis)

    base, base_model = None, None
    if args.baseline_checkpoint is not None:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"\nBaseline   : {args.baseline_checkpoint}")
        base_checkpoint = torch.load(args.baseline_checkpoint, map_location="cpu")
        if base_checkpoint.get("track_split") != TRACK_FOLDER:
            print(f"WARNING: the baseline was trained on another split of SDD "
                  f"({base_checkpoint.get('track_split', 'sdd/train (hdgt_full)')}): its training videos include "
                  f"{TRACK_FOLDER}'s validation and test videos")
        base_epoch = base_checkpoint.get("epoch", "?")
        # Everything about it from itself
        base_settings = trained_settings(base_checkpoint)
        base_goal_desc = goal_settings(base_settings)
        base_steps = base_comp["ddim_steps"] if args.baseline_ddim_steps is None else args.baseline_ddim_steps
        base_model = build_model(model_module, base_checkpoint, base_settings, device, {"ddim_steps": base_steps})
        base_steps_desc = f", DDIM step setting={base_steps}" if base_comp["use_diffusion"] else ""
        base_ranker_desc = ranker_desc_of(base_comp)
        del base_checkpoint
        print(f"Baseline loaded — prior={on(base_comp['use_prior'])}, ranker={base_ranker_desc}{base_steps_desc}; "
              f"goal predictor: {base_goal_desc}")
        base = evaluate(base_model, model_module, test_loader, args, device, agent_type_lis, length_lis,
                        metric_type_lis)

    # Time each model at its evaluation setting. Additional settings are opt-in.
    models = [("checkpoint", model)] + ([("baseline", base_model)] if base_model is not None else [])
    speed = speed_sweep(models, test_loader, args, device, extra_steps)
    runs = [("checkpoint", new, speed[0])] + ([("baseline", base, speed[1])] if base is not None else [])
    del model, base_model, models

    # ------------------------------------------------------------------
    # Build report string
    # ------------------------------------------------------------------
    lines = []
    sep  = "=" * 80
    if args.split == "train":
        leakage = "YES — these are the videos the model was trained on; a check for overfitting, not a result"
    elif select_split == "val":
        leakage = f"NONE — selected on val, evaluated on {args.split.upper()}"
    else:
        leakage = "YES — checkpoint was selected on TEST; these numbers are optimistic"

    lines += [
        sep,
        f"hdgt_full — Evaluation Report ({args.split.upper()} split)",
        sep,
        f"Checkpoint  : {os.path.abspath(args.checkpoint)}",
        f"Saved epoch : {saved_epoch}",
        f"Selected on : {saved_metric} = {saved_val:.4f} px  "
        f"(on the {select_split.upper()} split)",
        f"Leakage     : {leakage}",
        f"Split       : SDD {TRACK_FOLDER}" + ("" if trained_split == TRACK_FOLDER else
                                              f" — WARNING: the checkpoint was trained on {trained_split}, "
                                              f"whose videos include these; the numbers are optimistic"),
        f"Eval split  : {args.split}  ({len(test_files)} videos)",
        f"Eval samples: {len(test_dataset)}",
        f"Scale factor: {SCALE_FACTOR}  (metrics in original pixel coordinates)",
        f"K predictions: {args.num_prediction} per agent",
        f"Prior       : {prior_desc_of(comp)}",
        f"Goal pred.  : {goal_desc}",
        f"Diffusion   : {diffusion_desc_of(comp, ddim_steps, getattr(model_module, 'PRIOR_STEP_REFERENCE', 30))}",
        "Refiner     : " + ("the ORIGINAL HDGT decoder's own refinement steps" if comp["original_hdgt"]
                            else "ON" if comp["use_refiner"] else "OFF"),
        f"Ranker      : {ranker_desc}",
        f"Map nodes   : {'ON (shapes in the encoder graph)' if comp['use_map_nodes'] else 'OFF'}",
        f"Map, paths  : {path_map_desc_of(comp)}",
        f"Buses       : {'through the car weights' if args.bus_as_car else 'their own weights'}"
        + ("" if args.bus_as_car == trained_bus_as_car else
           f" (trained with {'the car' if trained_bus_as_car else 'their own'} weights)"),
        "s_n floors  : the checkpoint's class floors",
    ]
    if base is not None:
        lines.append(f"Baseline    : {os.path.abspath(args.baseline_checkpoint)}{base_steps_desc}  "
                     f"(see CHECKPOINT vs BASELINE)")
    if args.biker_top1_mean:
        lines += ["Top-1       : bikers: the first chain averaged with its 2 nearest",
                  "              (ADE/FDE and map top-1; the ranker table keeps its first chain)"]
    lines += [
        f"Random seed : {args.seed}  (evaluation noise)",
        f"Train seed  : {settings.get('seed', 'not recorded (trained before --seed)')}",
        f"Eval time   : {new['elapsed']:.1f}s including data loading and metrics",
        f"Inference   : {inference_time_text(speed[0][new['efficiency']['ddim_steps']])}",
        sep,
    ]

    lines += comparison_block(new["recorder"], agent_type_lis, length_lis,
                              {"ADE": "ade", "FDE": "fde", "minADE": "min_ade", "minFDE": "min_fde"},
                              args.num_prediction, args.split)
    # The scenes it was trained on: the train folder's, and without a val split the val folder's too
    train_scenes = None
    if trained_split == TRACK_FOLDER:
        folders = ["train"] + (["val"] if select_split == "test" else [])
        train_scenes = {scene_of(video) for name in folders for video in split_videos(args.data_folder, name)}
    lines += scene_block(new["goal"], train_scenes)

    if new["use_ranker"]:
        lines += ranker_block(new["ranker_rows"], agent_type_lis, args.num_prediction, args.pred_len, ranker_desc)
    lines += map_block(new["map_rows"], agent_type_lis)
    lines += prior_efficiency_block(runs, agent_type_lis, args.n_bootstrap, args.seed)

    # GOAL HEAD: the checkpoint's K goal heads (every trajectory with a true goal)
    goal = new["goal"]
    valid = goal["goal_valid"]
    first_desc = ("the ranker's pick" if new["use_ranker"]
                  else "slot 0: without a ranker the chains keep the goal order")
    if valid.any() and new["use_goal_predictor"]:
        diagnostics = model_module.goal_head_diagnostics(
            goal["goals"][valid], goal["gt"][valid], goal["s"][valid], goal["cls"][valid], agent_type_lis,
            SCALE_FACTOR, first_goal=goal["first"][valid],
            conf_logits=goal["conf"][valid] if goal["conf"] is not None else None, rho=rho)
        lines += model_module.goal_head_lines(diagnostics, agent_type_lis, (floors * SCALE_FACTOR).tolist(),
                                              rho, args.pred_len, first_desc)
    if new["dist"] is not None:
        lines += distribution_block(goal, new["dist"], agent_type_lis, SCALE_FACTOR)

    if base is not None:
        print(f"\nComparing with the baseline (paired bootstrap, {args.n_bootstrap} resamples) ...")
        base_goal = base["goal"]
        # Both passes must have seen the same trajectories in the same order
        for key in ("gt", "cls", "goal_valid"):
            if not np.array_equal(goal[key], base_goal[key]):
                raise RuntimeError(f"The checkpoint and the baseline passes saw different trajectories "
                                   f"('{key}' differs); the comparison would be meaningless.")
        # s_n (and so r_n) is the checkpoint's for both, so a goal metric scaled by it compares alike
        base_goal = dict(base_goal, s=goal["s"])
        valid = (goal["goal_valid"] & ~np.isnan(goal["ade"]).any(axis=1) & ~np.isnan(goal["fde"]).any(axis=1)
                 & ~np.isnan(base_goal["ade"]).any(axis=1) & ~np.isnan(base_goal["fde"]).any(axis=1))
        same_ranking = new["use_ranker"] == base["use_ranker"]
        lines += compare_lines(
            comparison_arrays(model_module, goal, valid, new["use_ranker"], rho),
            comparison_arrays(model_module, base_goal, valid, base["use_ranker"], rho),
            goal["cls"][valid], model_module, agent_type_lis, args.split, args.pred_len,
            args.n_bootstrap, args.seed,
            (os.path.abspath(args.checkpoint), [f"epoch {saved_epoch}; ranker: {ranker_desc}",
                                                f"goal predictor: {goal_desc}"]),
            (os.path.abspath(args.baseline_checkpoint), [f"epoch {base_epoch}; ranker: {base_ranker_desc}",
                                                         f"goal predictor: {base_goal_desc}",
                                                         f"eval time {base['elapsed']:.1f}s{base_steps_desc}"]),
            same_ranking, goals_ok=new["use_goal_predictor"] and base["use_goal_predictor"])

    if args.split == "train":
        lines += training_history_block(args.checkpoint, saved_epoch, settings.get("goal_curriculum_epochs", 10))

    report = "\n".join(lines)

    # ------------------------------------------------------------------
    # Print and save
    # ------------------------------------------------------------------
    print("\n" + report)

    save_dir  = os.path.dirname(os.path.abspath(args.checkpoint))
    # One file per split, and per evaluation variant (another bus setting, the bikers' averaged
    # top-1, picking set on the command line, DDIM steps, seed, baseline), so a val run never overwrites
    # another report
    variant = (("" if args.bus_as_car == trained_bus_as_car else ("_bus_as_car" if args.bus_as_car else "_bus_own"))
               + ("_biker_mean" if args.biker_top1_mean else "")
               + (f"_pick_{pick_override.get('goal_pick', 'set')}" if pick_override else "")
               + ("" if ddim_steps == comp["ddim_steps"] else f"_ddim{ddim_steps}")
               + ("" if args.seed == 42 else f"_seed{args.seed}"))
    if args.baseline_checkpoint is not None:
        # against which baseline: its run folder (logs/<run>/snapshot/<file>.pt), and its steps if set
        base_path = os.path.abspath(args.baseline_checkpoint)
        run = (os.path.basename(os.path.dirname(os.path.dirname(base_path)))
               if os.path.basename(os.path.dirname(base_path)) == "snapshot"
               else os.path.splitext(os.path.basename(base_path))[0])
        variant += f"_vs_{run}" + ("" if base_steps == base_comp["ddim_steps"] else f"_ddim{base_steps}")
    save_path = os.path.join(save_dir, f"{os.path.splitext(os.path.basename(args.checkpoint))[0]}"
                                       f"_{args.split}{variant}_report.txt")
    with open(save_path, "w") as f:
        f.write(report + "\n")

    print(f"\nReport saved to: {save_path}")


if __name__ == "__main__":
    main()
