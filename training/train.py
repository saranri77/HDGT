import os
os.environ["NCCL_P2P_DISABLE"] = "1"
import random
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import argparse
import time
import sys
import shutil
import importlib
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from sdd_dataset import *
from sdd_dataset import SCALE_FACTOR, TRACK_FOLDER, split_videos
import prior_study
from torch.utils.tensorboard import SummaryWriter

# Checkpoint selection: best_min_ade.pt and
# best_min_fde.pt are chosen on minADE / minFDE over every validation trajectory (each counts once,
# whatever its agent type) at the full prediction horizon, in pixels. VAL_SEED fixes the noise of
# every validation pass, so two epochs are compared on the same draw; the training random stream
# is restored afterwards.
VAL_SEED = 42


def full_horizon_sample_weighted(recorder, agent_type_lis, pred_len, metric_type_lis):
    """{metric: its mean over every trajectory at the full horizon, whatever its agent type}"""
    selection = {}
    for metric_type in metric_type_lis:
        meters = [recorder[f"{agent_type}_{pred_len}_{metric_type}"] for agent_type in agent_type_lis]
        count = sum(meter.count for meter in meters)
        selection[metric_type] = sum(meter.sum for meter in meters) / count if count > 0 else float('inf')
    return selection


# Checkpoints: best_min_ade.pt and
# best_min_fde.pt, chosen as described above, and last.pt, the resume point, written after every
# validation. Each file is overwritten in place, so a run keeps exactly these three files. To
# resume a stopped run, pass its last.pt to --checkpoint: weights, optimizer, scheduler, AMP
# scaler, best-so-far scores and the batch order go on from the next epoch.
def save_checkpoint(path, model, optimizer, scheduler, scaler, args, epoch, epoch_complete,
                    best_val_loss, val_metrics, select_metric, val_videos, extra=None):
    """Write one checkpoint atomically: a crash while writing cannot destroy the previous file"""
    module = model.module if hasattr(model, "module") else model
    checkpoint = {
        "model_state_dict": module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "epoch_complete": epoch_complete,
        "best_val_loss": dict(best_val_loss),
        "select_metric": select_metric,
        "val_loss": val_metrics.get(select_metric, float("nan")),
        "val_metrics": dict(val_metrics),
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (bool, int, float, str, type(None)))},
        # Which split chose this checkpoint, so a report can never claim a clean holdout for
        # weights that were selected on the test set
        "select_split": "val" if flag_on(getattr(args, "use_val_split", True)) else "test",
        "val_videos": list(val_videos),
        # The split of SDD it was trained on (sdd_dataset.TRACK_FOLDER): test_sdd.py warns about a
        # checkpoint trained on another one, whose training videos may be these test videos
        "track_split": TRACK_FOLDER,
    }
    checkpoint.update(extra or {})
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)


def restore_training_state(checkpoint, args, optimizer, scheduler, scaler, best_val_loss, train_sampler):
    """Resume from a checkpoint written by save_checkpoint (normally last.pt): optimizer,
    scheduler, AMP scaler and best-so-far scores. Returns the epoch to start at: --start_epoch if
    given, else the one after the checkpoint's, or 1 without a checkpoint"""
    start_epoch = args.start_epoch
    if checkpoint is not None:
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        # Without the best-so-far scores the saver would start from inf and overwrite good
        # checkpoints with worse ones
        if isinstance(checkpoint.get("best_val_loss"), dict):
            best_val_loss.update(checkpoint["best_val_loss"])
        if start_epoch is None and checkpoint.get("epoch") is not None:
            start_epoch = checkpoint["epoch"] + (1 if checkpoint.get("epoch_complete", True) else 0)
    if start_epoch is None:
        start_epoch = 1
    if checkpoint is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    elif start_epoch > 1:
        scheduler.warmup_steps = 0      # no saved scheduler state: restart without the warm-up
    # The balanced sampler reshuffles its groups in place every epoch: replay the epochs already
    # done, so a resumed run gets the same batches as one that never stopped
    for _ in range(start_epoch - 1):
        next(iter(train_sampler), None)
    return start_epoch


parser = argparse.ArgumentParser('hdgt_full training (TrajNet split)')
##### Optimizer - Scheduler
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=1e-6, help='weight decay')
parser.add_argument('--batch_size', type=int, default=16, help='batch size')
parser.add_argument('--val_batch_size', type=int, default=64, help='validation batch size')
parser.add_argument('--n_epoch', type=int, default=50, help='number of epochs')
parser.add_argument('--warmup', type=float, default=2.0, help='warmup epochs')
parser.add_argument('--lr_decay_epoch', type=str, default="30-42-48", help='LR decay schedule')
parser.add_argument('--num_prediction', type=int, default=20, help='number of trajectory samples (K)')

#### Diffusion Parameters
parser.add_argument('--diffusion_steps', type=int, default=100, help='diffusion timesteps')
parser.add_argument('--diffusion_layers', type=int, default=6, help='transformer layers')
parser.add_argument('--decoder_target', type=str, default=None, choices=["deviation", "noise"], help="what the diffusion decoder's network outputs: deviation = the clean deviation from the prior (the velocity itself without the prior), trained with Min-SNR weighting; noise = the noise mixed into it. Default: deviation with --use_prior, noise without it (the decoder as it was before the prior)")
parser.add_argument('--ddim_steps', type=int, default=2, help='DDIM steps of the K chains, in training (the chains the refiner and the ranker learn from) and at inference. With the prior (and a goal predictor): the steps of a chain starting at t = 29 or higher, fewer in proportion for one starting lower, at least 1. From pure noise (no prior, or no goal predictor): evenly spaced over --diffusion_steps, which it must divide')

#### The minimum-jerk prior (model.min_jerk_prior): each chain's path from the observed velocity to its goal
parser.add_argument('--use_prior', type=str, default="True", help="the diffusion decoder denoises each chain's deviation from the minimum-jerk path to that chain's goal (in training the conditioning goal, which the goal curriculum moves from the true endpoint to the closest predicted goal), so the chains start at that path plus noise instead of pure noise; without the decoder (--use_diffusion False) these paths are the starting chains; without a goal predictor (no goal conditioning) the prior's goal is the true endpoint early in the goal curriculum and the observation's own endpoint (constant velocity) after it, and the chains start from pure noise around it; False = a standard diffusion, as before the prior: pure-noise start, noise output (True/False)")
parser.add_argument('--prior_noise_ratio', type=float, default=3.0, help="with the prior and a goal predictor: each chain's start noise std as a multiple of the prior's expected mistake for it, from a table by its agent's speed and the turn its goal asks for (fitted on the training split before training, prior_study.py); training draws its t up to its own start")
parser.add_argument('--prior_damping', type=str, default="speed", choices=["speed", "type", "none"], help="how much the prior trusts the observed velocity, between the straight line to the goal (0) and the undamped minimum-jerk path (1): speed = by the agent's speed, type = by its agent type (both fitted on the training split before training, prior_study.py), none = undamped")

#### Refiner Settings
parser.add_argument('--use_refiner', type=str, default="True", help='refine the K chains (DiffusionRefiner) (True/False)')
#### Components (every one can be switched off; GOAL ... RANKER below hold their settings)
parser.add_argument('--use_goal_predictor', type=str, default="True", help='predict K goals that condition the K chains (--goal_predictor); False = no goals anywhere: the decoder, the refiner and the ranker see zero goals (True/False)')
parser.add_argument('--use_diffusion', type=str, default="True", help='draw the K chains with the goal-conditioned diffusion decoder (DDIM); False = the K chains start as the prior (--use_prior), or else as straight lines to the K goals (constant velocity without goals), which the refiner refines (True/False)')
parser.add_argument('--use_ranker', type=str, default="True", help='order the K chains with the RankNN ranker (its pick gives ADE/FDE); False = the chains keep the goal order, most likely goal first (True/False)')

#### ORIGINAL HDGT (ablation v0)
parser.add_argument('--original_hdgt', type=str, default="False", help="ORIGINAL HDGT (v0): after the encoder, the original HDGT's own decoder (K mode queries, a regression head for the trajectories, a classification head for their confidences, 5 refinement steps), its loss (SmoothL1 of the closest mode + cross-entropy) and its order (most confident mode first). Switches every other component and all map information off, whatever their flags say. Also on by itself when the diffusion, the ranker, the goal predictor, the prior and the map are all switched off (True/False)")
parser.add_argument('--original_cls_weight', type=float, default=0.1, help="ORIGINAL HDGT (v0) only: weight of its classification loss (the original's --cls_weight)")
parser.add_argument('--original_reg_weight', type=float, default=50.0, help="ORIGINAL HDGT (v0) only: weight of its regression loss (the original's --reg_weight)")

#### Model Architecture
parser.add_argument('--num_of_gnn_layer', type=int, default=6, help='HDGT encoder layers')
parser.add_argument('--hidden_dim', type=int, default=256, help='hidden dimension')
parser.add_argument('--head_dim', type=int, default=32, help='attention head dimension')
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--num_worker', type=int, default=8, help='dataloader workers')

#### Dataset Settings
parser.add_argument('--agent_drop', type=float, default=0.0, help='agent dropout ratio')
parser.add_argument('--data_folder', type=str, default="../sdd/", help='dataset folder')
parser.add_argument('--obs_len', type=int, default=8, help='observation length')
parser.add_argument('--pred_len', type=int, default=12, help='prediction length')

#### Initialize
parser.add_argument('--checkpoint', type=str, default="none", help='checkpoint path')
parser.add_argument('--start_epoch', type=int, default=None, help='epoch to start at (default: 1, or the epoch after the one in --checkpoint, to resume)')
parser.add_argument('--dev_mode', type=str, default="False", help='development mode')
parser.add_argument('--ddp_mode', type=str, default="False", help='DDP mode')
parser.add_argument('--port', type=str, default="31243", help='DDP port')
parser.add_argument('--seed', type=int, default=0, help="the run's random seed: weight initialisation, dropout, diffusion noise and the batch order all come from it, and it is saved in the checkpoint. Train several seeds (e.g. 0 1 2 3 4) and report mean +- std; on a GPU two runs with one seed can still differ slightly (atomic scatter adds)")
parser.add_argument('--amp', type=str, default="none", help='mixed precision: none, fp16, bf16')

#### Goal predictor
parser.add_argument('--goal_loss_weight', type=float, default=0.5, help='weight on the goal loss (the goal distribution\'s cross-entropy; mtp: the WTA regression)')
parser.add_argument('--goal_detach_encoder', type=str, default="True", help='True = the goal predictor reads detached encoder features, so the goal loss trains only the goal predictor; False = the goal loss also trains the encoder, beside the diffusion and refiner losses')
parser.add_argument('--goal_curriculum_epochs', type=int, default=10, help='epochs to ramp oracle→predicted goal')
parser.add_argument('--goal_predictor', type=str, default="heatmap", choices=["heatmap", "mtp"], help='heatmap = a goal distribution over a grid around each agent (map crop + reachability prior), the K goals picked from it; mtp = K winner-takes-all goal heads (top-3 -> top-1 once the curriculum is done)')
parser.add_argument('--goal_map_crop', type=str, default="True", help='heatmap: give the goal predictor a crop of the drawn shapes around the agent (grass, obstacle, forbidden for it, inside the image) (True/False)')
parser.add_argument('--goal_reach_prior', type=str, default="True", help='heatmap: add a learned prior from each goal cell\'s travel distance around forbidden shapes (True/False)')
parser.add_argument('--goal_grid_cells', type=int, default=61, help='heatmap: cells per side of the goal grid')
parser.add_argument('--goal_grid_range', type=float, default=1.5, help='heatmap: the goal grid spans +- this x s_n around its centre, the constant-velocity endpoint')
parser.add_argument('--goal_heatmap_sigma', type=float, default=0.075, help='heatmap: std of the Gaussian training target around the true goal, s_n units')
parser.add_argument('--goal_crop_cells', type=int, default=32, help='heatmap: cells per side of the map crop')
parser.add_argument('--goal_hidden', type=int, default=128, help='heatmap: width of the goal predictor')
parser.add_argument('--goal_pick', type=str, default="kmeans", choices=["kmeans", "flat", "reserve", "sinkhorn"], help='heatmap: how the K goals are picked from the distribution: kmeans (best mean), flat (k-means on p^alpha: more spread, fewer misses), reserve (K - n by k-means + n for rare futures), sinkhorn (balanced optimal transport)')
parser.add_argument('--goal_pick_iters', type=int, default=25, help='heatmap: k-means refinement steps')
parser.add_argument('--goal_pick_alpha', type=float, default=0.5, help='heatmap, --goal_pick flat: the exponent alpha in (0, 1]')
parser.add_argument('--goal_pick_reserve', type=int, default=4, help='heatmap, --goal_pick reserve: goals kept for rare futures')
parser.add_argument('--goal_pick_reserve_alpha', type=float, default=0.25, help='heatmap, --goal_pick reserve: they maximise p^this x squared distance to the goals so far')
parser.add_argument('--goal_pick_floor', type=float, default=0.5, help='heatmap, --goal_pick sinkhorn: each goal carries at least this / K of the probability')
parser.add_argument('--goal_scale_min', type=float, default=0.2, help='global floor of the motion scale s_n (it scales the goal grid and the map crop), scaled units (0.2 = 10 px); a class\'s floor until the class has seen 50 agents')
parser.add_argument('--goal_scale_class_frac', type=float, default=0.5, help='class floor of s_n = max(--goal_scale_min, this x the class\'s running mean GT displacement); 0 = no class floors')
parser.add_argument('--goal_cond_noise', type=float, default=0.0, help='> 0: in training only, the goals the denoiser and the refiner are conditioned on get Gaussian noise of RMS this x s_n (against over-trusting the goals); the denoiser endpoint penalty keeps the clean goal; inference unchanged; 0 = off')

#### Map nodes in the encoder graph
parser.add_argument('--use_map_nodes', type=str, default="True", help='add the grass/obstacle shapes to the encoder graph as map nodes: agents attend to them in every GNN layer (True/False)')

#### The map for the paths: the drawn shapes as inputs the decoder and the refiner learn from, as the
#### goal predictor learns from its crop. Inputs only: no loss, no rule
parser.add_argument('--decoder_map', type=str, default="True", help="the diffusion decoder sees the drawn shapes: it cross-attends to map tokens from a crop of the shapes around the agent (the goal predictor's crop, --path_map_cells cells per side), and each step gets its position and its exact distance and direction to the nearest shape the agent may not enter (shapes its observed track is inside count as allowed) (True/False)")
parser.add_argument('--refiner_map', type=str, default="True", help="the refiner sees the drawn shapes: at every refinement step, each observed and refined point gets its exact distance and direction to the nearest shape the agent may not enter (True/False)")
parser.add_argument('--path_map_cells', type=int, default=64, help="cells per side of the decoder's map crop: 8, 16, 32, 64 or 128 (the goal predictor's is --goal_crop_cells 32; paths clip shapes by a few pixels, so finer)")

#### Ranker: orders the K chains (index 0 = the single-trajectory prediction)
parser.add_argument('--ranker_loss_weight', type=float, default=0.5, help='weight on the ranker loss, applied once the goal curriculum is done (isolated: cannot affect the generator)')
parser.add_argument('--clip_ranker_separately', type=str, default="True", help='clip each ranker\'s gradients on its own, max norm 1.0 / --ranker_models (True), or leave them unclipped (False); the rest of the model is always clipped on its own, never in one global clip')
parser.add_argument('--ranker_lr', type=float, default=3e-4, help='ranker learning rate, its own parameter group (same warm-up and decay schedule as --lr)')
parser.add_argument('--ranker_weight_decay', type=float, default=1e-2, help='ranker AdamW weight decay, its own parameter group')
parser.add_argument('--ranker_map', type=str, default="True", help='the ranker reads each chain against the shapes its agent may not enter (True/False)')
parser.add_argument('--ranker_image', type=str, default="True", help="the ranker reads the video's reference image around each agent along every chain (True/False); needs sdd/images/<scene>/reference_video<N>.jpg")
parser.add_argument('--ranker_image_size', type=int, default=64, help='cells per side of the ranker\'s image patch')
parser.add_argument('--ranker_image_px', type=float, default=16.0, help='image pixels per cell of the ranker\'s image patch (64 cells of 16 px see 1,024 px around the agent)')
parser.add_argument('--ranker_models', type=int, default=5, help='rankers trained side by side on the same chains, each on its own loss, their scores averaged')

#### Rare agent types
parser.add_argument('--bus_as_car', type=str, default="True", help="buses go through the car's weights wherever the model has a set per agent type (encoder, goal predictor, denoiser, ranker): the train split has 32 buses against 207 cars (True/False); the metrics keep them apart")

#### Log
parser.add_argument('--use_val_split', type=str, default="True", help='select checkpoints on the TrajNet validation videos (sdd/Standard_Trajnet/validation, True) instead of the test videos (False, leaks; the validation videos then join training)')
parser.add_argument('--val_every_train_step', type=int, default=-1, help='validation frequency')
parser.add_argument('--name', type=str, default="Hdgt_full", help='experiment name')

os.environ["DGLBACKEND"] = "pytorch"


class Logger():
    def __init__(self, lognames):
        self.terminal = sys.stdout
        self.logs = []
        for log_name in lognames:
            self.logs.append(open(log_name, 'w'))
    def write(self, message):
        self.terminal.write(message)
        for log in self.logs:
            log.write(message)
            log.flush()
    def flush(self):
        pass


def euclid_np(label, pred):
    return np.sqrt((label[..., 0] - pred[..., 0])**2 + (label[..., 1] - pred[..., 1])**2)


def cal_ade_fde(labels, preds, masks, scale_factor=1.0):
    """Calculate ADE and FDE in original pixel coordinates"""
    if labels.shape[0] == 0:
        return None, None
    
    l2_norm = euclid_np(labels, preds) * scale_factor
    
    masks_sum = masks.sum(1)
    ade_indices = masks_sum != 0
    ade_cnt = ade_indices.sum()
    ade = ((l2_norm[ade_indices] * masks[ade_indices]).sum(1) / masks_sum[ade_indices]).mean()

    fde_indices = masks[:, -1] != 0
    fde_cnt = fde_indices.sum()
    fde = 0.0
    if fde_cnt != 0:
        fde = l2_norm[fde_indices, -1].mean()
    return [ade, fde], [ade_cnt, fde_cnt]


def flag_on(value):
    """A flag that may arrive as a bool or as argparse's "True"/"False" string"""
    return value in (True, 'True', 'true', '1')


def ranker_and_rest(model):
    """(ranker parameters, every other parameter): optimised and clipped apart"""
    m = model.module if hasattr(model, "module") else model
    ranker, rest = [], []
    for name, p in m.named_parameters():
        (ranker if name.startswith("ranker.") else rest).append(p)
    return ranker, rest


def clip_grads(model, max_norm=1.0, clip_ranker=True):
    """Clip the rest of the model, the goal distribution on its own, and each ranker on its own
    (--clip_ranker_separately). There is never one global clip.

    A single clip_grad_norm_ over all parameters couples modules that share nothing: a large
    ranker (or goal cross-entropy) gradient would scale DOWN the encoder / decoder / refiner
    updates. With --ranker_models > 1 each ranker is clipped alone too, so one cannot shrink
    another's step; the ranker loss is the rankers' mean, so each one's gradient is 1/M of its
    own loss's, and clipping at max_norm / M clips that at max_norm, as for a single ranker.
    The mtp goal heads stay in the rest. clip_ranker=False leaves the rankers' gradients
    unclipped.
    """
    m = model.module if hasattr(model, "module") else model
    own_goal = getattr(m, "goal_predictor_type", "mtp") == "heatmap" and getattr(m, "goal_predictor", None) is not None
    goal, rest = [], []
    for name, p in m.named_parameters():
        if name.startswith("ranker."):
            continue
        (goal if own_goal and name.startswith("goal_predictor.") else rest).append(p)
    torch.nn.utils.clip_grad_norm_(rest, max_norm)
    if goal:
        torch.nn.utils.clip_grad_norm_(goal, max_norm)
    if clip_ranker and getattr(m, "ranker", None) is not None:
        rankers = importlib.import_module("model").rankers_of(m.ranker)
        for r in rankers:
            torch.nn.utils.clip_grad_norm_(r.parameters(), max_norm / len(rankers))


def cal_min_ade_fde(preds, labels, masks, scale_factor=1.0):
    """Calculate minADE and minFDE over K samples in original pixel coordinates"""
    if labels.shape[0] == 0:
        return None, None
    
    l2_norm = euclid_np(labels[:, np.newaxis, :, :], preds) * scale_factor
    
    masks_sum = masks.sum(1)
    ade_indices = masks_sum != 0
    ade_cnt = ade_indices.sum()
    ade_per_sample = (l2_norm[ade_indices] * masks[ade_indices, np.newaxis, :]).sum(-1) / masks_sum[ade_indices][:, np.newaxis]
    min_ade = ade_per_sample.min(-1).mean()
    
    fde_indices = masks[:, -1] != 0
    fde_cnt = fde_indices.sum()
    min_fde = 0.0
    if fde_cnt != 0:
        min_fde = l2_norm[fde_indices, :, -1].min(-1).mean()
    
    return [min_ade, min_fde], [ade_cnt, fde_cnt]


class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


# The goal statistics the model stashes at every training step (HDGT_model.forward, LOSS 3): the
# goal loss itself (the distribution's cross-entropy, or mtp's WTA regression)
GOAL_LOG_KEYS = ("assign",)


def make_recorder(agent_type_lis, length_lis, metric_type_lis):
    """Fresh meters, for an epoch or for the training batches since the last validation"""
    recorder = {f"{agent_type}_{length}_{metric_type}": AverageMeter()
                for agent_type in agent_type_lis for length in length_lis for metric_type in metric_type_lis}
    for name in (("loss", "diffusion_loss", "refiner_loss", "goal_loss", "goal_recon_loss",
                  "ranker_loss", "original_reg", "original_cls",    # original_*: ORIGINAL HDGT (v0) only
                  "hit1", "meanrank", "rank_top1_ade", "rank_rand_ade", "rank_orac_ade")
                 + tuple("goal_" + key for key in GOAL_LOG_KEYS)):
        recorder[name] = AverageMeter()
    return recorder


def goal_log_text(recorder, model, agent_type_lis):
    """The goal line of the training log: the goal loss's running average, the predictor and how
    its goals are picked, and the class floors of s_n as they are now"""
    meter = recorder["goal_assign"]
    loss = format(meter.avg, ".4f") if meter.count > 0 else "--"
    floors = ", ".join(f"{name} {floor * SCALE_FACTOR:.1f}"
                       for name, floor in zip(agent_type_lis, model.goal_class_floors().tolist()))
    if not model.use_goal_predictor:
        return f"Goals: none (--use_goal_predictor False), floors(px) {floors}"
    if model.goal_predictor_type == "heatmap":
        return f"GoalDist[pick {model.goal_pick}]: cross-entropy {loss}, floors(px) {floors}"
    return f"GoalHeads[mtp]: wta {loss}, floors(px) {floors}"


def goal_scale_extra(model):
    """The running statistics behind the class floors of s_n (non-persistent buffers), saved beside
    the weights: test_sdd.py computes s_n with them, and a resumed run goes on from them"""
    m = model.module if hasattr(model, "module") else model
    return {"goal_class_scale": m.goal_class_scale.scale.tolist(),
            "goal_class_count": m.goal_class_scale.count.tolist()}


def resolve_original_hdgt(args):
    """Whether this run is the ORIGINAL HDGT (v0): with --original_hdgt True, or with the diffusion, the
    ranker, the goal predictor, the prior and the map all switched off. Its own decoder (regression and
    classification heads, 5 refinement steps) then replaces every other component, --use_refiner
    included, so they are all switched off in args"""
    if not flag_on(args.original_hdgt):
        if any(flag_on(getattr(args, flag)) for flag in ("use_diffusion", "use_ranker", "use_goal_predictor", "use_prior")):
            return False
        # The map inputs something would still read; the others belong to components that are off
        map_on = [flag for flag in ("use_map_nodes",) + (("refiner_map",) if flag_on(args.use_refiner) else ())
                  if flag_on(getattr(args, flag))]
        if map_on:
            raise ValueError("the diffusion, the ranker, the goal predictor and the prior are all off, but the map is "
                             "still on. For the original HDGT add " + " ".join(f"--{flag} False" for flag in map_on))
        args.original_hdgt = "True"
    for flag in importlib.import_module("model").ORIGINAL_HDGT_OFF:
        setattr(args, flag, "False")
    return True


def main():
    args = parser.parse_args()
    gpu_count = torch.cuda.device_count()
    global_seed = args.seed

    original_hdgt = resolve_original_hdgt(args)

    print("=" * 80)
    print("HDGT FULL MODEL (hdgt_full, TrajNet split of SDD): goal distribution + minimum-jerk prior + diffusion + refiner + RankNN ranker")
    print("=" * 80)
    print(f"GPU Count: {gpu_count}, Seed: {global_seed}")
    print(f"Coordinate Scale: {SCALE_FACTOR} (metrics in original pixels)")
    print(f"Trajectory predictions per agent: K={args.num_prediction}")
    print("-" * 80)
    on = lambda v: "ON" if flag_on(v) else "OFF"
    if not flag_on(args.use_goal_predictor):
        goal_desc = "OFF (no goals: the chains are not goal-conditioned)"
    elif args.goal_predictor == "heatmap":
        goal_desc = (f"goal distribution, {args.goal_grid_cells}x{args.goal_grid_cells} cells over +-{args.goal_grid_range} s_n, "
                     f"cross-entropy (sigma {args.goal_heatmap_sigma} s_n); map crop {on(args.goal_map_crop)}, "
                     f"reachability prior {on(args.goal_reach_prior)}; K goals picked by {args.goal_pick}")
    else:
        goal_desc = "K WTA heads (top-3 -> top-1)"
    goal_grid = flag_on(args.use_goal_predictor) and args.goal_predictor == "heatmap"
    if goal_grid:
        goal_desc += "; grid centred on the constant-velocity endpoint"
    prior_on = flag_on(args.use_prior)
    if prior_on:
        to = ("each chain's goal" if flag_on(args.use_goal_predictor)
              else "the true endpoint, then the constant-velocity endpoint (goal curriculum)")
        prior_desc = (f"the decoder denoises each chain's deviation from the path to {to}"
                      if flag_on(args.use_diffusion) else f"the K chains start as the paths to {to}")
    else:
        prior_desc = "OFF (the decoder starts from pure noise)" if flag_on(args.use_diffusion) else "OFF"
    if flag_on(args.use_diffusion):
        model_module = importlib.import_module("model")
        if model_module.prior_noise_of(args) == "chain":
            diff_desc = (f"ON, each chain starts from the prior plus noise {args.prior_noise_ratio:g}x the prior's "
                         f"expected mistake for it (by its speed and the turn its goal asks for); "
                         f"{args.ddim_steps} DDIM steps for a chain starting at t={model_module.PRIOR_STEP_REFERENCE - 1} "
                         f"or higher, fewer in proportion for one starting lower")
        else:
            diff_desc = (f"ON, {args.ddim_steps} DDIM steps from pure noise"
                         + (" around the prior" if prior_on else ""))
        diff_desc += f"; the network outputs the {importlib.import_module('model').decoder_target_of(args)}"
    elif prior_on:
        diff_desc = "OFF (the K chains start as the prior's paths)"
    else:
        diff_desc = "OFF (the K chains start as straight lines to the goals; constant velocity without goals)"
    if original_hdgt:
        diff_desc = "OFF"
    print("COMPONENTS:")
    print(f"  Encoder: HDGT heterogeneous graph; map nodes {on(args.use_map_nodes)}")
    if original_hdgt:
        print(f"  Decoder: ORIGINAL HDGT (v0): regression head + classification head + 5 refinement steps; loss = "
              f"{args.original_reg_weight:g} x SmoothL1 of the closest mode + {args.original_cls_weight:g} x "
              f"cross-entropy; most confident mode first. Every other module and the map are OFF")
    print(f"  Prior (minimum jerk from the observed velocity to each goal, damping {args.prior_damping}): {prior_desc}")
    print(f"  Goal predictor (weight {args.goal_loss_weight}): {goal_desc}"
          f"{'' if flag_on(args.goal_detach_encoder) else '; also trains the encoder (--goal_detach_encoder False)'}")
    print(f"  Diffusion decoder: {diff_desc}")
    print(f"  Refiner: {on(args.use_refiner)}")
    print(f"  Ranker: " + (f"{args.ranker_models} x TrajRankNN (map features {on(args.ranker_map)}, image "
                           + (f"{args.ranker_image_size} cells x {args.ranker_image_px:g} px" if flag_on(args.ranker_image) else "OFF")
                           + f"), loss weight {args.ranker_loss_weight} once the goal curriculum is done"
                           if flag_on(args.use_ranker) else "OFF" if original_hdgt else "OFF (the chains keep the goal order)"))
    dec_map = (("ON (map tokens of a " + f"{args.path_map_cells}x{args.path_map_cells} crop + point distances)"
                if flag_on(args.decoder_map) else "OFF") if flag_on(args.use_diffusion) else "n/a (no decoder)")
    ref_map = (("ON (point distances)" if flag_on(args.refiner_map) else "OFF") if flag_on(args.use_refiner)
               else "n/a (no refiner)")
    print(f"  Map for the paths (inputs, no loss): decoder {dec_map}; refiner {ref_map}")
    print(f"  Buses: {'through the car weights' if flag_on(args.bus_as_car) else 'their own weights'} (--bus_as_car)")
    print("=" * 80)
    print(args)
    print("=" * 80)
    
    if gpu_count > 1:
        if args.ddp_mode == "multi_node":
            main_worker(int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]), global_seed, args)
        else:
            mp.spawn(main_worker, nprocs=gpu_count, args=(gpu_count, global_seed, args))
    else:
        main_worker(0, gpu_count, global_seed, args)


def main_worker(gpu, gpu_count, global_seed, args):
    if args.ddp_mode == "multi_node":
        global_rank = int(os.environ["RANK"])
        init_port = "tcp://" + os.environ["MASTER_ADDR"] + ":" + os.environ["MASTER_PORT"]
    else:
        global_rank = gpu
        init_port = "tcp://127.0.0.1:" + args.port
    
    print(f"GPU: {gpu}, Global Rank: {global_rank}, World Size: {gpu_count}")
    
    # Every random stream comes from --seed, offset by the rank so each GPU draws its own dropout and
    # noise (DistributedDataParallel copies rank 0's initial weights to the others). The batch order
    # comes from --seed too (obtain_dataset). GPU training is still not bit-exact, since the scatter adds
    # behind indexing and message passing run in any order
    seed_num = global_seed
    torch.manual_seed(seed_num + global_rank)
    random.seed(seed_num + global_rank)
    np.random.seed(seed_num + global_rank)
    print(f"Seed: {seed_num} (+ rank {global_rank})")

    if gpu_count > 1:
        dist.init_process_group(backend="nccl", world_size=gpu_count, init_method=init_port, rank=global_rank)
    torch.cuda.set_device(gpu)
    device = torch.device("cuda:" + str(gpu))

    snapshot_dir = None
    writer = None
    # One "best" per selection rule (see the saver in run_model), threaded through run_model
    best_val_loss = {"min_ade": float('inf'), "min_fde": float('inf')}
    
    if global_rank == 0:
        setting_name = args.name
        log_dir = "logs/" + str(setting_name + "_" + time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime(time.time())))

        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
        sys.stdout = Logger([f"{setting_name}.log", os.path.join(log_dir, f"{setting_name}.log")])
        snapshot_dir = os.path.join(log_dir, "snapshot")
        if not os.path.isdir(snapshot_dir):
            os.makedirs(snapshot_dir)

        tensorboard_dir = os.path.join(log_dir, "tensorboard")
        writer = SummaryWriter(tensorboard_dir)
        print("TensorBoard:", tensorboard_dir)
        print("Log Directory:", log_dir)
        shutil.copyfile(__file__, os.path.join(log_dir, "train.py"))
        # sdd_dataset.py holds the split and the interaction ranges, prior_study.py the prior's fit
        for source in ("model.py", "sdd_dataset.py", "prior_study.py"):
            shutil.copyfile(source, os.path.join(log_dir, source))

    model_module = importlib.import_module("model")
    
    # Every switch as a bool: the loader reads use_val_split, use_map_nodes, bus_as_car and the
    # image settings
    for flag in ("use_refiner", "use_val_split", "use_map_nodes", "use_goal_predictor", "use_diffusion",
                 "use_ranker", "ranker_map", "ranker_image", "bus_as_car", "goal_map_crop", "goal_reach_prior",
                 "decoder_map", "refiner_map", "use_prior", "original_hdgt"):
        setattr(args, flag, flag_on(getattr(args, flag)))
    if not args.use_ranker:
        # nothing reads them: the loader cuts no image patches
        args.ranker_map = args.ranker_image = False
    args.scale_factor = SCALE_FACTOR    # the ranker's target is in pixels
    if args.ranker_models < 1:
        raise ValueError(f"--ranker_models must be at least 1, got {args.ranker_models}")
    # The dataset cuts the image patches and the ranker reads them: the same patch geometry
    if args.ranker_image and model_module.RANK_PATCH_BEHIND != RANK_PATCH_BEHIND:
        raise RuntimeError("model.RANK_PATCH_BEHIND and sdd_dataset.RANK_PATCH_BEHIND differ")

    # Saved resolved, so a checkpoint keeps what it was trained with whatever the default becomes
    args.decoder_target = model_module.decoder_target_of(args)
    args.prior_noise = model_module.prior_noise_of(args)
    model = model_module.HDGT_model(input_dim=8, args=args)
    model.apply(model_module.weights_init)
    # weights_init re-randomizes every Linear, including the diffusion decoder's output layer,
    # which the model itself starts at zero (the denoiser first predicts zero noise): put it back
    if model.diffusion_decoder is not None:
        nn.init.zeros_(model.diffusion_decoder.output_proj.weight)
        nn.init.zeros_(model.diffusion_decoder.output_proj.bias)
    # ORIGINAL HDGT (v0) starts from the original's own initialisation
    if model.original_hdgt:
        model.apply(model_module.original_hdgt_weights_init)

    print("Loading Dataset...")
    train_dataloader, val_dataloader, train_sample_num, val_sample_num = obtain_dataset(global_rank, gpu_count, global_seed, args)

    checkpoint = None
    if args.checkpoint != "none":
        print("Loading checkpoint:", args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        ckpt_has_map = any(k.startswith("encoder.map_emb") for k in checkpoint["model_state_dict"])
        if ckpt_has_map != args.use_map_nodes:
            raise RuntimeError(f"--use_map_nodes {args.use_map_nodes}, but the checkpoint {'has' if ckpt_has_map else 'has no'} "
                               f"map-node weights: resume it with --use_map_nodes {ckpt_has_map}")
        # The components and the ranker as trained: resuming must rebuild the same model
        saved = checkpoint.get("args", {})
        differ = {k: saved[k] for k in ("use_goal_predictor", "goal_predictor", "use_diffusion", "use_refiner",
                                       "use_ranker", "ranker_map", "ranker_image", "ranker_image_size",
                                       "ranker_image_px", "ranker_models", "bus_as_car", "goal_map_crop",
                                       "goal_reach_prior", "goal_grid_cells", "goal_crop_cells", "goal_hidden",
                                       "seed")   # the batch order of a resumed run is replayed from its seed
                  if k in saved and saved[k] != getattr(args, k)}
        # Absent in checkpoints from before these options: off
        for k in ("decoder_map", "refiner_map", "use_prior", "original_hdgt"):
            if flag_on(saved.get(k, False)) != flag_on(getattr(args, k)):
                differ[k] = flag_on(saved.get(k, False))
        # Absent in checkpoints from before them: the noise as the output, from pure noise
        if saved.get("decoder_target", "noise") != args.decoder_target:
            differ["decoder_target"] = saved.get("decoder_target", "noise")
        if int(saved.get("ddim_steps", 20)) != args.ddim_steps:
            differ["ddim_steps"] = int(saved.get("ddim_steps", 20))
        if flag_on(args.decoder_map) and int(saved.get("path_map_cells", args.path_map_cells)) != args.path_map_cells:
            differ["path_map_cells"] = saved["path_map_cells"]
        if args.use_prior and saved.get("prior_damping", "speed") != args.prior_damping:
            differ["prior_damping"] = saved.get("prior_damping", "speed")
        # A checkpoint whose prior started every chain at the same timestep (before per-chain starts)
        # cannot be rebuilt: that version is gone
        if (args.prior_noise == "chain" and flag_on(saved.get("use_prior", False))
                and saved.get("prior_noise") != "chain"):
            raise RuntimeError("the checkpoint's prior started every chain at the same timestep, a version this "
                               "code no longer has: it cannot be resumed")
        if args.prior_noise == "chain" and float(saved.get("prior_noise_ratio", 3.0)) != args.prior_noise_ratio:
            differ["prior_noise_ratio"] = saved.get("prior_noise_ratio", 3.0)
        if differ:
            raise RuntimeError("the checkpoint was trained with other settings: resume it with "
                               + " ".join(f"--{k} {v}" for k, v in differ.items()))
        model.load_state_dict(checkpoint["model_state_dict"])
        # The class floors' running statistics are not in the state_dict (see goal_scale_extra)
        if "goal_class_scale" in checkpoint:
            model.goal_class_scale.load(checkpoint["goal_class_scale"], checkpoint.get("goal_class_count"))

    # The prior's damping and, with per-chain starts, its expected-mistake table, fitted on the
    # training split before training (prior_study.fit_prior, CPU, about a minute) and written into
    # the model: they are in the state_dict, so every checkpoint carries the values it was trained
    # with, and a resumed run keeps its checkpoint's. With several GPUs only rank 0 fits:
    # DistributedDataParallel copies rank 0's buffers to the others when it wraps the model
    fit_damping = args.use_prior and args.prior_damping != "none"
    fit_noise = args.prior_noise == "chain"
    if checkpoint is None and (fit_damping or fit_noise) and global_rank == 0:
        print("Fitting the prior on the training split (minimum jerk to the true endpoint) ...")
        fit = prior_study.fit_prior(train_dataloader.dataset, args.pred_len, args.prior_damping, fit_noise,
                                    batch_size=64, num_worker=args.num_worker)
        print("\n".join(fit["lines"]))
        if fit_damping:
            speed_rule, type_table = fit["speed_rule"], fit["type_table"]
            model.prior_speed_damping.copy_(torch.tensor(speed_rule, dtype=torch.float32))
            model.prior_type_damping.copy_(torch.tensor(type_table, dtype=torch.float32))
            print(f"Prior damping: speed rule lambda = clamp({speed_rule[0]:.4f} x |v0| + {speed_rule[1]:.4f}, 0, 1); "
                  "type table " + ", ".join(f"{value:.2f}" for value in type_table))
        if fit_noise:
            model.prior_noise_table.copy_(torch.tensor(fit["noise_table"], dtype=torch.float32))
            # what the table means for the chains: each cell's start and number of DDIM steps
            decoder = model.diffusion_decoder
            starts = decoder.chain_start(model.prior_noise_table, args.prior_noise_ratio)
            steps = decoder.chain_steps(starts.reshape(-1), args.ddim_steps)[1].reshape(starts.shape)
            print(f"Chain starts (noise {args.prior_noise_ratio:g}x the expected mistake), t / DDIM steps, "
                  "rows by speed, columns by turn:")
            for r in range(starts.shape[0]):
                print("  " + "".join(f"{int(a):>5} /{int(b):>3}" for a, b in zip(starts[r], steps[r])))

    model = model.to(device, non_blocking=True)
    # The ranker is its own parameter group: its learning rate and weight decay never reach the
    # rest of the model, which trains exactly as with one group
    ranker_params, rest_params = ranker_and_rest(model)
    groups = [{"params": rest_params, "name": "rest"}]
    if ranker_params:
        groups.append({"params": ranker_params, "name": "ranker", "lr": args.ranker_lr,
                       "weight_decay": args.ranker_weight_decay})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    
    step_per_epoch = train_sample_num // args.batch_size // max(gpu_count, 1) + 1

    # Built with the full warm-up; restore_training_state() moves it to where a resumed run stopped
    scheduler = model_module.WarmupLinearSchedule(optimizer, step_per_epoch * args.warmup)
    
    
    if gpu_count > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[gpu], output_device=gpu, find_unused_parameters=True)
    
    if global_rank == 0:
        print("Starting Training...")
    
    # Mixed precision
    if args.amp == "fp16":
        amp_data_type = torch.float16
        scaler = torch.cuda.amp.GradScaler()
    elif args.amp == "bf16":
        amp_data_type = torch.bfloat16
        scaler = torch.cuda.amp.GradScaler()
    else:
        amp_data_type = torch.float32
        scaler = None

    # Resume (see save_checkpoint): optimizer, scheduler, AMP scaler, best-so-far scores and the
    # batch order of the epochs already done, then go on from the next epoch
    args.start_epoch = restore_training_state(checkpoint, args, optimizer, scheduler, scaler,
                                              best_val_loss, train_dataloader.batch_sampler)
    if checkpoint is not None and global_rank == 0:
        print(f"Resuming at epoch {args.start_epoch} of {args.n_epoch}; best so far: " + ", ".join(
            f"{k} {v:.4f}" for k, v in best_val_loss.items() if v != float('inf')))

    for epoch in range(args.start_epoch, args.n_epoch + 1):
        best_val_loss = run_model(
            dataloader=train_dataloader,
            num_sample=train_sample_num,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            gpu=gpu,
            global_rank=global_rank,
            gpu_count=gpu_count,
            is_train=True,
            args=args,
            val_dataloader=val_dataloader,
            val_sample_num=val_sample_num,
            snapshot_dir=snapshot_dir,
            scaler=scaler,
            amp_data_type=amp_data_type,
            writer=writer,
            best_val_loss=best_val_loss,
        )


def run_model(dataloader, num_sample, model, optimizer, scheduler, epoch, gpu, global_rank, gpu_count, is_train, args, val_dataloader=None, val_sample_num=None, snapshot_dir=None, scaler=None, amp_data_type=None, writer=None, best_val_loss=None):
    
    length_lis = [int(args.pred_len * 0.4), int(args.pred_len * 0.65), args.pred_len]
    agent_type_lis = ["PEDESTRIAN", "BIKER", "CAR", "BUS", "CART", "SKATER"]
    metric_type_lis = ["ade", "fde", "min_ade", "min_fde"]
    
    # Fresh meters: the training losses, or the validation metrics
    recorder = make_recorder(agent_type_lis, length_lis, metric_type_lis)
    # Validation: the GOAL HEAD inputs of every batch (see the validation summary)
    goal_rows = []
    model_module = importlib.import_module("model")
    # ORIGINAL HDGT (v0) clips at its own norm, which goes with the scale of its loss
    clip_norm = model_module.ORIGINAL_HDGT_CLIP_NORM if flag_on(args.original_hdgt) else 1.0

    # Goal curriculum (only meaningful during training)
    if is_train:
        model_ref = model.module if hasattr(model, 'module') else model
        model_ref.goal_curriculum_alpha = min(1.0, (epoch - 1) / max(1, args.goal_curriculum_epochs))
        # The ranker's soft-pick temperature anneals over the whole run: 0 on the first epoch,
        # 1 on the last
        model_ref.ranker_progress = min(1.0, (epoch - 1) / max(1, args.n_epoch - 1))

    start_time = time.time()
    if is_train:
        model.train()
        batch_size = args.batch_size
    else:
        model.eval()
        batch_size = args.val_batch_size
        gpu_count = 1
    
    is_dev = (args.dev_mode == "True")
    
    if is_dev:
        val_every_train_step = 1
        print_freq = 1
    else:
        val_every_train_step = args.val_every_train_step
        print_freq = 100
    
    device = torch.device("cuda:" + str(gpu))
    
    # Learning rate decay
    lr_decay_epoch = [int(e) for e in args.lr_decay_epoch.split("-")]
    decay_coefficient = 1.0
    for decay_epoch in lr_decay_epoch:
        if epoch >= decay_epoch:
            decay_coefficient *= 0.5

    if is_train and scheduler is not None and optimizer is not None:
        # Each parameter group decays from its own base rate: --lr, or --ranker_lr for the ranker
        group_lrs = [(args.ranker_lr if param_group.get("name") == "ranker" else args.lr) * decay_coefficient
                     for param_group in optimizer.param_groups]
        scheduler.base_lrs = group_lrs
        for param_group, group_lr in zip(optimizer.param_groups, group_lrs):
            param_group["lr"] = group_lr

    use_amp = (scaler is not None)
    global_step = (epoch - 1) * (num_sample // batch_size // max(gpu_count, 1))
    
    # Fixed noise for every validation pass (see VAL_SEED); the training stream is put back at
    # the end of the validation summary
    rng_state_cpu = rng_state_cuda = None
    if not is_train:
        rng_state_cpu = torch.get_rng_state()
        if torch.cuda.is_available():
            rng_state_cuda = torch.cuda.get_rng_state_all()
        torch.manual_seed(VAL_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(VAL_SEED)

    with torch.set_grad_enabled(is_train):
        for batch_index, data in enumerate(dataloader, 0):
            if data is None:
                continue
                
            data["is_train"] = is_train
            data["gpu"] = gpu
            for tensor_name in data["cuda_tensor_lis"]:
                data[tensor_name] = data[tensor_name].to(device, non_blocking=True)
            
            if is_train:
                optimizer.zero_grad()
            num_of_sample = len(data["pred_num_lis"])

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_data_type):
                if is_train:
                    # Training: returns (total_loss, diffusion_loss, refiner_loss, goal_loss, goal_best_head_loss, type_masks, types)
                    total_loss, diffusion_loss, refiner_loss, goal_loss, goal_recon_loss, pred_indice_bool_type_lis, agent_types = model(data)
                    loss = total_loss
                else:
                    # Inference: returns (trajectories, type_masks, types); no losses
                    with torch.no_grad():
                        trajectories, pred_indice_bool_type_lis, agent_types = model(data)

            if is_train:
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        clip_grads(model, clip_norm, flag_on(args.clip_ranker_separately))
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        clip_grads(model, clip_norm, flag_on(args.clip_ranker_separately))
                        optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                else:
                    print(f"Bad loss at epoch {epoch}, batch {batch_index}: "
                          f"total={loss.item():.4f}, diff={diffusion_loss.item():.4f}, "
                          f"refiner={refiner_loss.item():.4f}, goal={goal_loss.item():.4f}, "
                          f"goal_best={goal_recon_loss.item():.4f}")
                    optimizer.zero_grad()
                    continue

            # Logging
            if global_rank == 0:
                with torch.no_grad():
                    # The losses, training only. The ranker loss is stashed on the model rather
                    # than returned, so forward()'s signature stays as train/test scripts expect
                    if is_train:
                        recorder["loss"].update(loss.item(), num_of_sample)
                        recorder["diffusion_loss"].update(diffusion_loss.item(), num_of_sample)
                        recorder["refiner_loss"].update(refiner_loss.item(), num_of_sample)
                        recorder["goal_loss"].update(goal_loss.item(), num_of_sample)
                        recorder["goal_recon_loss"].update(goal_recon_loss.item(), num_of_sample)
                        _m = model.module if hasattr(model, 'module') else model
                        if getattr(_m, "last_ranker_loss", None) is not None:
                            recorder["ranker_loss"].update(_m.last_ranker_loss.item(), num_of_sample)
                        # ORIGINAL HDGT (v0): the two terms of its loss, weighted
                        if _m.original_hdgt:
                            for key, value in _m.last_original_losses.items():
                                recorder["original_" + key].update(value.item(), num_of_sample)
                        # Goal-head terms, stashed the same way (see GOAL_LOG_KEYS)
                        goal_stats = {key: float(value) for key, value in (_m.last_goal_stats or {}).items()}
                        for key in GOAL_LOG_KEYS:
                            if key in goal_stats:
                                recorder["goal_" + key].update(goal_stats[key], num_of_sample)

                    if writer is not None and is_train:
                        current_step = global_step + batch_index
                        writer.add_scalar('Loss/total', loss.item(), current_step)
                        writer.add_scalar('Loss/diffusion', diffusion_loss.item(), current_step)
                        writer.add_scalar('Loss/refiner', refiner_loss.item(), current_step)
                        writer.add_scalar('Loss/goal', goal_loss.item(), current_step)
                        writer.add_scalar('Loss/goal_best_head', goal_recon_loss.item(), current_step)
                        writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], current_step)
                        if _m.original_hdgt:    # ORIGINAL HDGT (v0)
                            for key, value in _m.last_original_losses.items():
                                writer.add_scalar(f'Loss/original_{key}', value.item(), current_step)
                        for key in GOAL_LOG_KEYS:
                            if key in goal_stats:
                                writer.add_scalar(f'Goal/{key}', goal_stats[key], current_step)
                        for agent_type, floor in zip(agent_type_lis, _m.goal_class_floors().tolist()):
                            writer.add_scalar(f'Goal/floor_px_{agent_type}', floor * SCALE_FACTOR, current_step)

                    # Validation metrics
                    if not is_train:
                        label_pos_lis = data["label_pos_lis"]
                        label_mask_lis = data["label_mask_lis"]
                        
                        model_ref = model.module if hasattr(model, 'module') else model
                        output_is_positions = getattr(model_ref, 'output_is_positions', False)
                        
                        if output_is_positions:
                            pred_positions = trajectories.cpu().numpy()
                        else:
                            pred_positions = torch.cumsum(trajectories, dim=2).cpu().numpy()
                        
                        for agent_type_index in range(6):
                            type_mask = pred_indice_bool_type_lis[agent_type_index].cpu().numpy()
                            if type_mask.sum() == 0:
                                continue
                            
                            now_preds = pred_positions[type_mask]
                            now_labels = label_pos_lis[type_mask].cpu().numpy()
                            now_masks = label_mask_lis[type_mask].cpu().numpy()
                            
                            # Chains are sorted by the ranker (without one: the goal order); index 0
                            # = its pick, which ADE/FDE read. minADE/minFDE take the best of all K
                            best_pred = now_preds[:, 0, :, :]

                            # Ranking quality at the full horizon. Chains arrive
                            # already sorted, so a chain's rank IS its index and
                            # the truly-best chain's index is its rank.
                            ade_k = np.linalg.norm(
                                now_preds - now_labels[:, None], axis=-1).mean(-1) * SCALE_FACTOR
                            rank_of_best = ade_k.argmin(1)
                            n_ag = ade_k.shape[0]
                            recorder["hit1"].update(
                                float((rank_of_best == 0).mean()) * 100.0, n_ag)
                            recorder["meanrank"].update(
                                float(rank_of_best.mean()), n_ag)
                            recorder["rank_top1_ade"].update(float(ade_k[:, 0].mean()), n_ag)
                            recorder["rank_rand_ade"].update(float(ade_k.mean()), n_ag)
                            recorder["rank_orac_ade"].update(float(ade_k.min(1).mean()), n_ag)

                            for length in length_lis:
                                res, cnt = cal_ade_fde(
                                    best_pred[:, :length, :],
                                    now_labels[:, :length, :],
                                    now_masks[:, :length],
                                    scale_factor=SCALE_FACTOR
                                )
                                if res is not None:
                                    recorder[f"{agent_type_lis[agent_type_index]}_{length}_ade"].update(res[0], cnt[0])
                                    recorder[f"{agent_type_lis[agent_type_index]}_{length}_fde"].update(res[1], cnt[1])
                                
                                res, cnt = cal_min_ade_fde(
                                    now_preds[:, :, :length, :],
                                    now_labels[:, :length, :],
                                    now_masks[:, :length],
                                    scale_factor=SCALE_FACTOR
                                )
                                if res is not None:
                                    recorder[f"{agent_type_lis[agent_type_index]}_{length}_min_ade"].update(res[0], cnt[0])
                                    recorder[f"{agent_type_lis[agent_type_index]}_{length}_min_fde"].update(res[1], cnt[1])

                        # GOAL HEAD inputs: every target of the batch, the heads in head order and
                        # the motion scale s_n the model used (its inference stash)
                        goal_logits = model_ref.last_goal_logits
                        if model_ref.use_goal_predictor:
                            goal_rows.append({
                                "goals": model_ref.last_goals_head_order.cpu().numpy(),
                                "first": model_ref.last_predicted_goals[:, 0].cpu().numpy(),
                                "conf": goal_logits.cpu().numpy() if goal_logits is not None else None,
                                "gt": label_pos_lis[:, -1].cpu().numpy(),
                                "valid": (label_mask_lis[:, -1] != 0).cpu().numpy(),
                                "s": model_ref.last_goal_s.cpu().numpy(),
                                "cls": agent_types.cpu().numpy(),
                            })

                    # Print during training
                    if is_train and ((batch_index + 1) % print_freq) == 0:
                        model_ref_log = model.module if hasattr(model, 'module') else model
                        print_text = f' Epoch: [{epoch}][{(batch_index+1)*batch_size*max(gpu_count,1)}/{num_sample}], '
                        print_text += f"Loss: {recorder['loss'].avg:.6f}, "
                        if model_ref_log.original_hdgt:     # ORIGINAL HDGT (v0): its two loss terms
                            print_text += f"Regression: {recorder['original_reg'].avg:.6f}, "
                            print_text += f"Classification: {recorder['original_cls'].avg:.6f}, "
                        else:
                            print_text += f"Diffusion: {recorder['diffusion_loss'].avg:.6f}, "
                            print_text += f"Refiner: {recorder['refiner_loss'].avg:.6f}, "
                            print_text += f"Goal: {recorder['goal_loss'].avg:.6f}, "
                            print_text += f"GoalBest: {recorder['goal_recon_loss'].avg:.6f}, "
                        if recorder["ranker_loss"].count > 0:
                            gated = (not (model_ref_log.use_goal_predictor or model_ref_log.use_prior)
                                     or model_ref_log.goal_curriculum_alpha >= 1.0)
                            print_text += (f"Ranker: {recorder['ranker_loss'].avg:.3f}"
                                           f"{'' if gated else ' [not applied yet]'}, ")
                        if not model_ref_log.original_hdgt:
                            print_text += f"Curriculum: {model_ref_log.goal_curriculum_alpha:.3f}, "
                        print_text += f"Time: {time.time()-start_time:.2f}s, "
                        print_text += f"LR: {scheduler.get_last_lr()[0]:.2e}"
                        print(print_text, flush=True)
                        if not model_ref_log.original_hdgt:
                            print("   " + goal_log_text(recorder, model_ref_log, agent_type_lis), flush=True)

                    # Validation: every val_every_train_step batches if > 0,
                    # otherwise once at the end of the epoch. (The > 0 guard
                    # matters: x % -1 == 0 for any x.)
                    if is_train and ((val_every_train_step > 0 and (batch_index + 1) % val_every_train_step == 0) or (val_every_train_step <= 0 and batch_index == len(dataloader) - 1)) and not is_dev:

                        if writer is not None:
                            writer.add_scalar('Train_Epoch/loss', recorder["loss"].avg, epoch)
                            writer.add_scalar('Train_Epoch/diffusion_loss', recorder["diffusion_loss"].avg, epoch)
                            writer.add_scalar('Train_Epoch/refiner_loss', recorder["refiner_loss"].avg, epoch)
                            writer.add_scalar('Train_Epoch/goal_loss', recorder["goal_loss"].avg, epoch)
                            writer.add_scalar('Train_Epoch/goal_recon_loss', recorder["goal_recon_loss"].avg, epoch)
                            if recorder["ranker_loss"].count > 0:
                                writer.add_scalar('Train_Epoch/ranker_loss', recorder["ranker_loss"].avg, epoch)
                            for key in ("original_reg", "original_cls"):    # ORIGINAL HDGT (v0)
                                if recorder[key].count > 0:
                                    writer.add_scalar(f'Train_Epoch/{key}_loss', recorder[key].avg, epoch)
                            for key in GOAL_LOG_KEYS:
                                if recorder["goal_" + key].count > 0:
                                    writer.add_scalar(f'Train_Epoch/goal_{key}', recorder["goal_" + key].avg, epoch)

                        # Reset recorder
                        recorder = make_recorder(agent_type_lis, length_lis, metric_type_lis)

                        # Run validation
                        if gpu_count > 1:
                            val_model = model.module
                        else:
                            val_model = model
                        val_model.eval()
                        
                        val_metrics = run_model(
                            val_dataloader, val_sample_num, val_model, optimizer, scheduler,
                            epoch, gpu, global_rank, gpu_count, is_train=False, args=args,
                            scaler=scaler, amp_data_type=amp_data_type, writer=writer,
                            best_val_loss=best_val_loss
                        )
                        model.train()

                        # The three checkpoints (see save_checkpoint), with the videos they are selected on
                        selection_videos = split_videos(args.data_folder, "val" if flag_on(args.use_val_split) else "test")
                        epoch_complete = batch_index == len(dataloader) - 1
                        for metric_name, fname in (("min_ade", "best_min_ade.pt"), ("min_fde", "best_min_fde.pt")):
                            if val_metrics[metric_name] < best_val_loss[metric_name]:
                                best_val_loss[metric_name] = val_metrics[metric_name]
                                save_checkpoint(os.path.join(snapshot_dir, fname), model, optimizer, scheduler, scaler, args,
                                                epoch, epoch_complete, best_val_loss, val_metrics, metric_name, selection_videos,
                                                extra=goal_scale_extra(model))
                                print(f"[save] {fname:<17} epoch {epoch}  {metric_name} = {val_metrics[metric_name]:.4f} px "
                                      f"(every val trajectory, {args.pred_len * 0.4:.1f}s)")
                        save_checkpoint(os.path.join(snapshot_dir, "last.pt"), model, optimizer, scheduler, scaler, args,
                                        epoch, epoch_complete, best_val_loss, val_metrics, "last", selection_videos,
                                        extra=goal_scale_extra(model))

            del data

    # Validation summary
    if not is_train:
        print_dic = {metric_type: 0.0 for metric_type in metric_type_lis}
        sub_print_dic = {}
        
        for agent_type in agent_type_lis:
            for metric_type in metric_type_lis:
                sub_print_dic[f"{agent_type}_{metric_type}"] = 0
                for length in length_lis:
                    sub_print_dic[f"{agent_type}_{metric_type}"] += recorder[f"{agent_type}_{length}_{metric_type}"].avg

        for agent_type in agent_type_lis:
            for length in length_lis:
                for metric_type in metric_type_lis:
                    print_dic[metric_type] += recorder[f"{agent_type}_{length}_{metric_type}"].avg

        print_dic = {k: v / 18.0 for k, v in print_dic.items()}
        sub_print_dic = {k: v / 3.0 for k, v in sub_print_dic.items()}

        model_ref = model.module if hasattr(model, 'module') else model
        on = lambda flag: "on" if flag else "off"
        components = (f"goals {model_ref.goal_predictor_type if model_ref.use_goal_predictor else 'off'}, "
                      f"prior {on(model_ref.use_prior)}, diffusion {on(model_ref.use_diffusion)}, "
                      f"refiner {on(model_ref.use_refiner)}, ranker {on(model_ref.use_ranker)}")
        if model_ref.original_hdgt:
            components = "ORIGINAL HDGT (v0): regression + classification heads"

        print(f"\n{'='*80}")
        print(f"VALIDATION RESULTS - Epoch {epoch} [{components}]")
        print(f"{'='*80}")
        # Ranker quality. K chains -> chance hit@1 = 100/K, chance meanRank = (K-1)/2. "gap
        # closed" is the share of the random-chain-to-best-chain ADE gap the first chain covers
        # (full horizon, every val trajectory once), so it stays comparable while the generator
        # changes. Without a ranker it describes the goal order.
        gap_closed = None
        if recorder["hit1"].count > 0:
            n_modes = getattr(model_ref, 'num_samples', 20)
            rand_ade, orac_ade = recorder["rank_rand_ade"].avg, recorder["rank_orac_ade"].avg
            gap_closed = (100.0 * (rand_ade - recorder["rank_top1_ade"].avg) / (rand_ade - orac_ade)
                          if rand_ade - orac_ade > 1e-9 else 0.0)
            order_name = ("Ranker" if model_ref.use_ranker else
                          "Classification head (ORIGINAL HDGT)" if model_ref.original_hdgt else
                          "Goal order (no ranker)")
            print(f"{order_name}:  "
                  f"hit@1 = {recorder['hit1'].avg:.1f}%  "
                  f"(chance {100.0/n_modes:.1f}%)   "
                  f"meanRank = {recorder['meanrank'].avg:.2f}  "
                  f"(chance {(n_modes-1)/2:.1f})   "
                  f"gap closed = {gap_closed:.1f}%")
            print(f"{'-'*80}")
        # GOAL HEAD diagnostics (dead heads, collapse, off goals), the same block as test_sdd.py's
        goal_diag = None
        if goal_rows:
            rows = {key: (np.concatenate([row[key] for row in goal_rows], axis=0)
                          if goal_rows[0][key] is not None else None) for key in goal_rows[0]}
            valid = rows["valid"]
            if valid.any():
                goal_diag = model_module.goal_head_diagnostics(
                    rows["goals"][valid], rows["gt"][valid], rows["s"][valid], rows["cls"][valid],
                    agent_type_lis, SCALE_FACTOR, first_goal=rows["first"][valid],
                    conf_logits=rows["conf"][valid] if rows["conf"] is not None else None,
                    rho=model_module.GOAL_CLOSE_RHO)
                first_desc = ("the ranker's pick" if model_ref.use_ranker
                              else "slot 0: without a ranker the chains keep the goal order")
                for line in model_module.goal_head_lines(
                        goal_diag, agent_type_lis, (model_ref.goal_class_floors() * SCALE_FACTOR).tolist(),
                        model_module.GOAL_CLOSE_RHO, args.pred_len, first_desc):
                    print(line)
        print(f"Averaged Metrics (pixels, scale={SCALE_FACTOR}):")
        for k, v in print_dic.items():
            print(f"  {k}: {v:.4f}")
        print(f"{'-'*80}")
        print(f"Per-Agent Metrics:")
        for agent_type in agent_type_lis:
            for metric_type in metric_type_lis:
                print(f"  {agent_type}_{metric_type}: {sub_print_dic[f'{agent_type}_{metric_type}']:.4f}")
        print(f"{'='*80}\n")

        if writer is not None:
            if recorder["hit1"].count > 0:
                writer.add_scalar('Val/ranker_hit1', recorder["hit1"].avg, epoch)
                writer.add_scalar('Val/ranker_meanrank', recorder["meanrank"].avg, epoch)
                writer.add_scalar('Val/ranker_gap_closed', gap_closed, epoch)
            for metric_type in metric_type_lis:
                writer.add_scalar(f'Val/{metric_type}_pixels', print_dic[metric_type], epoch)
            for agent_type in agent_type_lis:
                for metric_type in metric_type_lis:
                    writer.add_scalar(f'Val/{agent_type}_{metric_type}', sub_print_dic[f"{agent_type}_{metric_type}"], epoch)
            if goal_diag is not None:
                for key in ("entropy", "eff_k", "win_min", "win_max", "slot_worst", "best", "mean_k",
                            "all_p95", "min_pair", "close", "off"):
                    writer.add_scalar(f'Val/goal_{key}', goal_diag["ALL"][key], epoch)

        # Return every metric: the saver selects on two of them, so a single scalar is not
        # enough. The checkpoint selection numbers (see VAL_SEED):
        selection = full_horizon_sample_weighted(recorder, agent_type_lis, args.pred_len, metric_type_lis)
        print(f"Selection metrics, every val trajectory counted once at {args.pred_len * 0.4:.1f}s "
              f"(best_min_ade.pt / best_min_fde.pt are chosen on these):")
        for metric_type in metric_type_lis:
            print(f"  {metric_type}: {selection[metric_type]:.4f}")
        if writer is not None:
            for metric_type in metric_type_lis:
                writer.add_scalar(f'Val/{metric_type}_selection_pixels', selection[metric_type], epoch)

        # Hand the training stream back exactly where it was
        if rng_state_cpu is not None:
            torch.set_rng_state(rng_state_cpu)
            if rng_state_cuda is not None:
                torch.cuda.set_rng_state_all(rng_state_cuda)

        # The selection numbers under the metric names, the type-averaged ones beside them
        val_metrics = {f"type_averaged_{k}": v for k, v in print_dic.items()}
        val_metrics.update(selection)
        return val_metrics

    return best_val_loss


if __name__ == '__main__':
    main()
