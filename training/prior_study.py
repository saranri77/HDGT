#!/usr/bin/env python3
"""
prior_study.py -- how close the minimum-jerk prior (model.py, --use_prior) comes to the real
future when its goal is the true endpoint, and the fit of its damping.

train.py calls fit_prior on the training split before training and writes the fitted values
into the model (HDGT_model.prior_speed_damping, prior_type_damping, and with --prior_noise chain
prior_noise_table): nothing to copy by hand. Run this script alone only for the full report.

No training and no GPU. Every target agent's paths are built as the model builds them
(model.prior_velocity, model.min_jerk_prior), to its TRUE endpoint, and compared with its true
future. Positions relative to the last observation, in the agent's frame:

  cv 3-step   constant velocity along the mean of the last 3 observed steps, no goal
              (model.cv_endpoint, as a path): what the goal is worth
  straight    a straight line at constant speed to the true endpoint: the prior with lambda = 0
  undamped    the minimum-jerk path to the true endpoint: lambda = 1 (--prior_damping none)
  speed rule  the prior with --prior_damping speed
  type table  the prior with --prior_damping type

Every path but "cv 3-step" ends at the true endpoint, so FDE is 0 for them and the report gives:
  * ADE per agent type, in pixels, and its change against "straight";
  * the error at each future step;
  * the RMS of what the decoder learns to denoise, in scaled units: the per-step velocity itself
    without the prior, and its deviation from the prior's with --use_prior.
Agents whose last future step is missing have no true endpoint and are left out.

With --fit_damping the damping is first fitted on the split given (use train). lambda is swept
over [0, 1] in steps of 0.05, keeping the lowest mean ADE:
  * the type table takes one lambda per agent type with at least 20 agents;
    a rarer type gets the lambda of all agents together;
  * the speed rule is a line through the best lambda of each tenth of the agents by speed |v0|.
The rows "speed rule" and "type table" then use the fitted values; without --fit_damping, model.py's
starting values (PRIOR_SPEED_DAMPING, PRIOR_TYPE_DAMPING).

The report ends with the expected-mistake table of --prior_noise chain (fit_noise_table), with the
speed rule's damping: the RMS of the deviation from the prior per coordinate, in scaled units, by
speed |v0| and by the turn the true endpoint asks for (model.prior_noise_cells). A cell with fewer
than NOISE_MIN_AGENTS agents takes its speed row's value, a row with fewer the value of all agents;
the first row (nearly standing still: no heading) is one value for every turn.

Usage:
    python prior_study.py --split train --fit_damping
    python prior_study.py --split val
"""

import os
import sys
import time
import argparse
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["DGLBACKEND"] = "pytorch"

from sdd_dataset import SDDDataset, SDD_collate_fn, SCALE_FACTOR, resolve_split_files
import model as model_module

AGENT_TYPES = ["PEDESTRIAN", "BIKER", "CAR", "BUS", "CART", "SKATER"]
LAMBDAS = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2)
MIN_AGENTS = 20          # fewest agents a type or a speed tenth needs for its own lambda
NOISE_MIN_AGENTS = 30    # fewest agents a cell of the expected-mistake table needs for its own value
PATHS = ["cv 3-step", "straight", "undamped", "speed rule", "type table"]


def batch_targets(data):
    """The target agents of a collated batch, as HDGT_model.forward picks them: observed
    positions (N, obs_len, 2), true future positions (N, T, 2), masks (N, T) and true agent
    types (N,), 0-based"""
    start = np.concatenate([[0], np.cumsum(data["neighbor_size_lis"])[:-1]])
    idx = np.concatenate([np.arange(s, s + n) for s, n in zip(start, data["pred_num_lis"])])
    obs = data["graph_lis"].nodes["agent"].data["a_n_fea"][torch.as_tensor(idx)][..., :2].float()
    return (obs, data["label_pos_lis"].float(), data["label_mask_lis"].numpy(),
            data["target_type_lis"].numpy())


def ade(pred, gt, mask):
    """Per agent ADE over its valid steps, pixels. pred, gt (N, T, 2) or pred (N, L, T, 2) for
    L paths per agent; mask (N, T)"""
    if pred.ndim == 4:
        gt, mask = gt[:, None], mask[:, None]
    err = np.linalg.norm(pred - gt, axis=-1) * SCALE_FACTOR
    with np.errstate(invalid="ignore", divide="ignore"):
        return (err * mask).sum(-1) / mask.sum(-1)


def fit_damping(ade_sweep, types, speed):
    """The damping fit (see the module docstring). ade_sweep (N, len(LAMBDAS)): each agent's ADE
    for every lambda. Returns the type table (6,), the speed rule (slope, intercept) and the
    report lines"""
    lines = [f"  {'type':<12}{'n':>7}{'lambda*':>9}{'ADE at lambda*':>16}{'straight':>10}{'change':>9}"]
    overall = LAMBDAS[int(np.nanmean(ade_sweep, axis=0).argmin())]
    table = []
    for k, name in enumerate(AGENT_TYPES):
        sel = types == k
        if sel.sum() < MIN_AGENTS:
            table.append(float(overall))
            lines.append(f"  {name:<12}{int(sel.sum()):>7}{overall:>9.2f}   (fewer than {MIN_AGENTS} agents: "
                         f"the lambda of all agents)")
            continue
        mean = np.nanmean(ade_sweep[sel], axis=0)
        best = int(mean.argmin())
        table.append(float(LAMBDAS[best]))
        lines.append(f"  {name:<12}{int(sel.sum()):>7}{LAMBDAS[best]:>9.2f}{mean[best]:>16.3f}{mean[0]:>10.3f}"
                     f"{100 * (mean[best] - mean[0]) / mean[0]:>+8.1f}%")
    centres, best_lams = [], []
    lines += ["", "  speed tenths (mean |v0| in px per step: lambda*)"]
    for sel in np.array_split(np.argsort(speed, kind="stable"), 10):   # ten equal groups by speed
        if len(sel) < MIN_AGENTS:
            continue
        centres.append(speed[sel].mean())
        best_lams.append(LAMBDAS[int(np.nanmean(ade_sweep[sel], axis=0).argmin())])
        lines.append(f"    {speed[sel].mean() * SCALE_FACTOR:>8.2f}: {best_lams[-1]:.2f}")
    if len(centres) < 2:      # too few agents for a line: model.py's starting speed rule
        slope, intercept = model_module.PRIOR_SPEED_DAMPING
        lines.append(f"    fewer than 2 tenths with {MIN_AGENTS} agents: model.py's starting speed rule")
    else:
        slope, intercept = np.polyfit(np.array(centres), np.array(best_lams), 1)
    return np.array(table), (float(slope), float(intercept)), lines


def collect_targets(dataset, pred_len, batch_size=64, num_worker=0, verbose=False):
    """Every target agent of an SDDDataset with a true endpoint, through the model's own batches
    (no map nodes, no augmentation): its true future, masks, true type, speed |v0|, the prior to
    its true endpoint as straight + lambda * q, the 3-step constant-velocity path, and what the
    decoder denoises (the velocity v, and its deviation from the prior as dev0 - lambda * devq).
    Returns (dict of float64 arrays, types int64, number of agents left out without an endpoint)"""
    collate_args = SimpleNamespace(pred_len=pred_len, agent_drop=0.0, use_map_nodes=False, bus_as_car=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_worker,
                        collate_fn=partial(SDD_collate_fn, args=collate_args, is_train=False))
    T = pred_len
    steps = np.arange(1, T + 1, dtype=np.float64)[None, :, None]
    keep = {key: [] for key in ("gt", "mask", "types", "speed", "straight", "q", "cv3", "v", "dev0", "devq")}
    n_dropped, t0 = 0, time.time()
    with torch.no_grad():
        for bi, data in enumerate(loader):
            if data is None:
                continue
            obs, gt, mask, types = batch_targets(data)
            has_end = mask[:, -1] > 0                        # agents with a true endpoint
            n_dropped += int((~has_end).sum())
            sel = torch.as_tensor(has_end)
            obs, gt, mask, types = obs[sel], gt[sel], mask[has_end], types[has_end]
            if len(types) == 0:
                continue
            v0 = model_module.prior_velocity(obs)
            n = len(types)
            # The prior is linear in lambda: straight + lambda * q, q = undamped - straight
            straight = model_module.min_jerk_prior(v0, gt[:, -1], T, torch.zeros(n))
            q = model_module.min_jerk_prior(v0, gt[:, -1], T, torch.ones(n)) - straight
            v = model_module.path_steps(gt)
            keep["gt"].append(gt.numpy())
            keep["mask"].append(mask)
            keep["types"].append(types)
            keep["speed"].append(v0.norm(dim=-1).numpy())
            keep["straight"].append(straight.numpy())
            keep["q"].append(q.numpy())
            keep["cv3"].append((model_module.cv_endpoint(obs, T) / T).numpy()[:, None, :] * steps)
            keep["v"].append(v.numpy())
            keep["dev0"].append((v - model_module.path_steps(straight)).numpy())
            keep["devq"].append(model_module.path_steps(q).numpy())
            if verbose and (bi + 1) % 50 == 0:
                print(f"  batch {bi + 1}/{len(loader)}  ({time.time() - t0:.0f}s)")
    data = {key: np.concatenate(value, axis=0).astype(np.float64) for key, value in keep.items()}
    data["types"] = data["types"].astype(np.int64)
    return data, n_dropped


def sweep_ade(data):
    """Every agent's ADE (pixels) for every lambda of LAMBDAS, (N, len(LAMBDAS))"""
    return ade(data["straight"][:, None] + LAMBDAS[None, :, None, None] * data["q"][:, None],
               data["gt"], data["mask"])


def damping_of(data, mode, speed_rule, type_table):
    """Each agent's lambda (N,) as model.prior_damping computes it for --prior_damping mode"""
    if mode == "speed":
        return np.clip(speed_rule[0] * data["speed"] + speed_rule[1], 0.0, 1.0)
    if mode == "type":
        return np.asarray(type_table, dtype=np.float64)[data["types"]]
    return np.ones(len(data["types"]))


def fit_noise_table(data, lam):
    """The expected-mistake table of --prior_noise chain (see the module docstring), with each
    agent's damping lam (N,): returns the table (rows, columns) and the report lines"""
    dev = data["dev0"] - lam[:, None, None] * data["devq"]           # (N, T, 2)
    mask = data["mask"] > 0
    valid = mask.copy()
    valid[:, 1:] &= mask[:, :-1]          # a step needs both its ends (the first starts at the observation)
    sq = (dev ** 2).sum(-1) * valid      # (N, T)
    turn = model_module.prior_turn(torch.as_tensor(data["cv3"][:, -1]), torch.as_tensor(data["gt"][:, -1]))
    row, col = model_module.prior_noise_cells(torch.as_tensor(data["speed"]), turn.double())
    row, col = row.numpy(), col.numpy()
    rows, cols = len(model_module.PRIOR_NOISE_SPEED_EDGES) + 1, len(model_module.PRIOR_NOISE_TURN_EDGES) + 1

    def rms(sel):
        return float(np.sqrt(sq[sel].sum() / max(2 * valid[sel].sum(), 1)))

    everyone = rms(np.ones(len(row), bool))
    table, counts = np.zeros((rows, cols)), np.zeros((rows, cols), int)
    for r in range(rows):
        in_row = row == r
        row_value = rms(in_row) if in_row.sum() >= NOISE_MIN_AGENTS else everyone
        for c in range(cols):
            cell = in_row & (col == c)
            counts[r, c] = cell.sum()
            # the first row (nearly standing still, no heading) is one value for every turn
            table[r, c] = rms(cell) if (r > 0 and cell.sum() >= NOISE_MIN_AGENTS) else row_value
    speed_edges = [0.0] + list(model_module.PRIOR_NOISE_SPEED_EDGES)
    turn_edges = [0.0] + list(model_module.PRIOR_NOISE_TURN_EDGES)
    lines = ["  sigma, scaled units per coordinate (agents); columns: the turn the goal asks for, degrees",
             f"  {'|v0| px/step':<16}" + "".join(
                 f"{f'{a:g}-{b:g}' if b is not None else f'>= {a:g}':>16}"
                 for a, b in zip(turn_edges, turn_edges[1:] + [None]))]
    for r in range(rows):
        low = speed_edges[r] * SCALE_FACTOR
        name = (f"< {speed_edges[1] * SCALE_FACTOR:g}" if r == 0 else
                f"{low:g}-{speed_edges[r + 1] * SCALE_FACTOR:g}" if r + 1 < len(speed_edges) else f">= {low:g}")
        lines.append(f"  {name:<16}" + "".join(f"{f'{table[r, c]:.4f} ({counts[r, c]})':>16}" for c in range(cols)))
    lines.append(f"  all agents: {everyone:.4f}; a cell with fewer than {NOISE_MIN_AGENTS} agents takes its row's value")
    return table, lines


def fit_prior(dataset, pred_len, damping="speed", noise=False, batch_size=64, num_worker=0):
    """The prior's fits on a dataset (train.py: the training split, before training), one pass over
    it: the damping (unless damping is "none") and, with noise, the expected-mistake table with that
    damping. Returns a dict: speed_rule (slope, intercept), type_table (6,), noise_table
    (rows, columns) or None, lines (the report)"""
    data, n_dropped = collect_targets(dataset, pred_len, batch_size, num_worker)
    lines = [f"  {len(data['types'])} agents with a true endpoint ({n_dropped} without, left out)"]
    speed_rule = tuple(float(x) for x in model_module.PRIOR_SPEED_DAMPING)
    type_table = np.array(model_module.PRIOR_TYPE_DAMPING, dtype=np.float64)
    if damping != "none":
        ade_sweep = sweep_ade(data)
        type_table, speed_rule, fit_lines = fit_damping(ade_sweep, data["types"], data["speed"])
        lam = np.clip(speed_rule[0] * data["speed"] + speed_rule[1], 0.0, 1.0)
        straight = np.nanmean(ade_sweep[:, 0])
        fitted = np.nanmean(ade(data["straight"] + lam[:, None, None] * data["q"], data["gt"], data["mask"]))
        lines += ["Damping:"] + fit_lines + [
            "", f"  ADE to the true endpoint, all agents: straight line {straight:.3f} px, speed rule {fitted:.3f} px "
                f"({100 * (fitted - straight) / straight:+.1f}%)"]
    noise_table = None
    if noise:
        noise_table, noise_lines = fit_noise_table(data, damping_of(data, damping, speed_rule, type_table))
        lines += ["", f"Expected mistake (--prior_noise chain, damping {damping}):"] + noise_lines
    return {"speed_rule": speed_rule, "type_table": type_table, "noise_table": noise_table, "lines": lines}


def main():
    ap = argparse.ArgumentParser("prior_study.py: the minimum-jerk prior to the true endpoint")
    ap.add_argument("--data_folder", type=str, default="../sdd/")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    ap.add_argument("--obs_len", type=int, default=8)
    ap.add_argument("--pred_len", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_worker", type=int, default=4)
    ap.add_argument("--fit_damping", action="store_true",
                    help="fit the damping on this split first (use --split train) and report with it")
    ap.add_argument("--out", type=str, default=None, help="report file (default prior_study_<split>.txt)")
    args = ap.parse_args()
    if args.split == "test":
        print("WARNING: this is the TEST split. Use train and val for design decisions.\n")

    files = resolve_split_files(args.data_folder, args.split)
    t0 = time.time()
    dataset = SDDDataset(files, obs_len=args.obs_len, pred_len=args.pred_len)

    data, n_dropped = collect_targets(dataset, args.pred_len, args.batch_size, args.num_worker, verbose=True)
    gt, mask, speed, types = data["gt"], data["mask"], data["speed"], data["types"]
    straight, q = data["straight"], data["q"]
    n_agents = len(types)
    T = args.pred_len
    ade_sweep = sweep_ade(data)

    if args.fit_damping:
        type_table, speed_rule, fit_lines = fit_damping(ade_sweep, types, speed)
        source = f"fitted here on the {args.split} split"
    else:
        type_table = np.array(model_module.PRIOR_TYPE_DAMPING, dtype=np.float64)
        speed_rule = tuple(float(x) for x in model_module.PRIOR_SPEED_DAMPING)
        fit_lines = []
        source = "model.py's starting values (PRIOR_SPEED_DAMPING, PRIOR_TYPE_DAMPING)"
    lam = {"straight": np.zeros(n_agents), "undamped": np.ones(n_agents),
           "speed rule": np.clip(speed_rule[0] * speed + speed_rule[1], 0.0, 1.0),
           "type table": type_table[types]}
    paths = {"cv 3-step": data["cv3"]}
    paths.update({name: straight + lam[name][:, None, None] * q for name in lam})
    errors = {name: ade(path, gt, mask) for name, path in paths.items()}
    # RMS per coordinate of the decoder's clean target: the velocity, or its deviation from the prior
    rms = {"no prior": data["v"]}
    rms.update({name: data["dev0"] - lam[name][:, None, None] * data["devq"]
                for name in ("straight", "undamped", "speed rule", "type table")})

    # ---------------- report ----------------
    sep, dash = "=" * 96, "-" * 96
    groups = [(name, types == k) for k, name in enumerate(AGENT_TYPES)] + [("ALL", np.ones(n_agents, bool))]
    hdr = f"  {'path':<12}" + "".join(f"{name[:9]:>10}" for name, _ in groups)

    def table(title, value, fmt="{:>10.3f}"):
        rows = [title, dash, hdr]
        for name in PATHS:
            rows.append(f"  {name:<12}" + "".join(
                fmt.format(value(name, sel)) if sel.any() else f"{'--':>10}" for _, sel in groups))
        return rows + [""]

    lines = [sep, f"THE MINIMUM-JERK PRIOR TO THE TRUE ENDPOINT   (split: {args.split})", sep,
             f"Videos        : {len(files)}",
             f"Target agents : {n_agents}  " + "  ".join(f"{name}:{int(sel.sum())}" for name, sel in groups[:-1]),
             f"Left out      : {n_dropped} agents without a true endpoint (last future step missing)",
             f"Damping       : {source}",
             f"  speed rule  : lambda = clamp({speed_rule[0]:.4f} x |v0| + {speed_rule[1]:.4f}, 0, 1), "
             f"|v0| scaled units per step",
             "  type table  : " + ", ".join(f"{name.lower()} {value:.2f}" for name, value in zip(AGENT_TYPES, type_table)),
             "Every path but 'cv 3-step' ends at the true endpoint (FDE 0): see the module docstring.", sep]
    if fit_lines:
        lines += ["DAMPING FIT  (lambda by the lowest mean ADE; change: ADE at lambda* against the straight line)", dash]
        lines += fit_lines
        lines += ["", "  Fitted (train.py fits the same way on its training split before training):",
                  f"  speed rule ({speed_rule[0]:.4f}, {speed_rule[1]:.4f}); type table ("
                  + ", ".join(f"{value:.2f}" for value in type_table) + ")", sep]
    lines += table("ADE (pixels, lower is better)", lambda name, sel: np.nanmean(errors[name][sel]))
    base = errors["straight"]
    lines += table("ADE CHANGE AGAINST 'straight'  (%, negative is better)",
                   lambda name, sel: 100 * (np.nanmean(errors[name][sel]) - np.nanmean(base[sel]))
                   / np.nanmean(base[sel]), fmt="{:>+10.1f}")
    lines += ["DECODER TARGET RMS  (per coordinate, scaled units; the noise it is denoised from has RMS 1)", dash, hdr]
    for name, value in rms.items():
        lines.append(f"  {name:<12}" + "".join(
            f"{np.sqrt(np.mean(value[sel] ** 2)):>10.4f}" if sel.any() else f"{'--':>10}" for _, sel in groups))
    lines += ["  no prior: the per-step velocity; the other rows: its deviation from that prior's", ""]
    _, noise_lines = fit_noise_table(data, lam["speed rule"])
    lines += ["EXPECTED MISTAKE BY SPEED AND TURN  (--prior_noise chain, speed rule; see the module docstring)",
              dash] + noise_lines + [""]
    lines += ["ERROR AT EACH FUTURE STEP  (mean pixels over every agent)", dash,
              f"  {'path':<12}" + "".join(f"{i + 1:>6}" for i in range(T))]
    for name, path in paths.items():
        err = np.linalg.norm(path - gt, axis=-1) * SCALE_FACTOR
        lines.append(f"  {name:<12}" + "".join(f"{value:>6.1f}" for value in np.nanmean(
            np.where(mask > 0, err, np.nan), axis=0)))
    lines.append(sep)

    report = "\n".join(lines)
    print("\n" + report)
    out = args.out or f"prior_study_{args.split}.txt"
    with open(out, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved to: {out}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
