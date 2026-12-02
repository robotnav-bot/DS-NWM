# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import torch
import argparse
import re
from pathlib import Path
from typing import Optional, Union

from tqdm import tqdm
import os
import numpy as np
import json
import torch.nn.functional as F

from PIL import Image

# Eval
import lpips
from dreamsim import dreamsim
from torcheval.metrics import FrechetInceptionDistance
from torchvision import transforms
import timm
import distributed as dist


def get_loss_fn(loss_fn_type, secs, device):
    if loss_fn_type == 'lpips':
        general_lpips_loss_fn = lpips.LPIPS(net='alex').to(device)
        def loss_fn(img0_paths, img1_paths):
            img0_list = []
            img1_list = []
            
            for img0_path, img1_path in zip(img0_paths, img1_paths):
                img0 = lpips.im2tensor(lpips.load_image(img0_path)).to(device) # RGB image from [-1,1]
                img1 = lpips.im2tensor(lpips.load_image(img1_path)).to(device)
                
                img0_list.append(img0)
                img1_list.append(img1)
                
            all_img0 = torch.cat(img0_list, dim=0)
            all_img1 = torch.cat(img1_list, dim=0)
            
            dist = general_lpips_loss_fn.forward(all_img0, all_img1)
            dist_avg = dist.mean()
            
            return dist_avg
    elif loss_fn_type == 'dreamsim':
        dreamsim_loss_fn, preprocess = dreamsim(pretrained=True, device=device)
        def loss_fn(img0_paths, img1_paths):
            img0_list = []
            img1_list = []
            
            for img0_path, img1_path in zip(img0_paths, img1_paths):
                img0 = preprocess(Image.open(img0_path)).to(device)
                img1 = preprocess(Image.open(img1_path)).to(device)
                
                img0_list.append(img0)
                img1_list.append(img1)
            
            all_img0 = torch.cat(img0_list, dim=0)
            all_img1 = torch.cat(img1_list, dim=0)
            
            dist = dreamsim_loss_fn(all_img0, all_img1)
            dist_mean = dist.mean()
            
            return dist_mean
    elif loss_fn_type == 'dino':
        dino_model = timm.create_model(
            "vit_small_patch16_224.dino", pretrained=True, num_classes=0
        )
        dino_model = dino_model.to(device)
        dino_model.eval()
        preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        def loss_fn(img0_paths, img1_paths):
            img0_list = []
            img1_list = []

            for img0_path, img1_path in zip(img0_paths, img1_paths):
                img0 = preprocess(Image.open(img0_path).convert("RGB")).unsqueeze(0).to(device)
                img1 = preprocess(Image.open(img1_path).convert("RGB")).unsqueeze(0).to(device)

                img0_list.append(img0)
                img1_list.append(img1)

            all_img0 = torch.cat(img0_list, dim=0)
            all_img1 = torch.cat(img1_list, dim=0)

            feat0 = dino_model(all_img0)
            feat1 = dino_model(all_img1)
            feat0 = F.normalize(feat0, dim=-1)
            feat1 = F.normalize(feat1, dim=-1)
            dino_dist = 1.0 - (feat0 * feat1).sum(dim=-1)

            return dino_dist.mean()
    elif loss_fn_type == 'fid':
        fid_metrics = {}
        for sec in secs:
            fid_metrics[int(sec)] = FrechetInceptionDistance(feature_dim=2048).to(device)

        return fid_metrics
    else:
        raise NotImplementedError
    
    return loss_fn


def _numeric_png_stems(ep_dir: str) -> set[int]:
    out = set()
    for name in os.listdir(ep_dir):
        if not name.endswith(".png"):
            continue
        stem = name[:-4]
        if stem.isdigit():
            out.add(int(stem))
    return out


def discover_rollout_png_steps(gt_dir: str, exp_dir: str) -> list[int]:
    """Step indices that exist for every paired episode (gt + exp both have `{i}.png`)."""
    pair_sets: list[set[int]] = []
    for ep in os.listdir(gt_dir):
        gt_ep = os.path.join(gt_dir, ep)
        exp_ep = os.path.join(exp_dir, ep)
        if not os.path.isdir(gt_ep) or not os.path.isdir(exp_ep):
            continue
        inter = _numeric_png_stems(gt_ep) & _numeric_png_stems(exp_ep)
        if inter:
            pair_sets.append(inter)
    if not pair_sets:
        raise ValueError(f"No paired rollout PNG steps under {gt_dir} vs {exp_dir}")
    shared = set.intersection(*pair_sets)
    if not shared:
        raise ValueError(
            "Rollout PNG step indices are not identical across all paired episodes; "
            "cannot define a consistent per-step metric series."
        )
    return sorted(shared)


def _loss_scalar(val):
    return float(val.item()) if isinstance(val, torch.Tensor) else float(val)


_PER_STEP_KEY_RE = re.compile(
    r"_(?P<metric>lpips|dreamsim|dino|fid)_step_(?P<step>\d+)$"
)


def _is_rollout_per_step_meter_key(k: str) -> bool:
    return _PER_STEP_KEY_RE.search(k) is not None


def evaluate(args, dataset_name, eval_type, metric_logger, loss_fns, gt_dir, exp_dir, secs, rollout_fps, rollout_per_step: bool):
    lpips_loss_fn, dreamsim_loss_fn, dino_loss_fn, fid_loss_fn = loss_fns
    
    if eval_type == 'rollout':
        eval_name = f'rollout_{rollout_fps}fps'
        image_idxs = (secs * rollout_fps) - 1
    elif eval_type == 'time':
        eval_name = eval_type
        image_idxs = secs.copy()

    rollout_steps: Optional[list[int]] = None
    fid_per_step = None
    if eval_type == 'rollout' and rollout_per_step:
        rollout_steps = discover_rollout_png_steps(gt_dir, exp_dir)
        lim = int(getattr(args, "rollout_step_limit", 0) or 0)
        if lim > 0:
            rollout_steps = [s for s in rollout_steps if s < lim]
            if not rollout_steps:
                raise ValueError(
                    f"rollout_step_limit={lim} leaves no PNG steps after filtering "
                    f"(discovered rollout_steps intersect)."
                )
        fid_per_step = get_loss_fn('fid', np.array(rollout_steps, dtype=np.int64), 'cuda')

    eps = sorted(ep for ep in os.listdir(gt_dir) if os.path.isdir(os.path.join(gt_dir, ep)))
    
    for batch_start in tqdm(range(0, len(eps), args.batch_size), total=(len(eps) + args.batch_size - 1) // args.batch_size):
        batch_eps = eps[batch_start:batch_start + args.batch_size]
        
        gt_batch, exp_batch = {}, {}
        gt_paths_batch, exp_paths_batch = {}, {}
        for sec in secs:
            gt_batch[sec] = []
            exp_batch[sec] = []
            gt_paths_batch[sec] = []
            exp_paths_batch[sec] = []

        gt_paths_by_step: Optional[dict[int, list]] = None
        exp_paths_by_step: Optional[dict[int, list]] = None
        gt_batch_by_step: Optional[dict[int, list]] = None
        exp_batch_by_step: Optional[dict[int, list]] = None
        if rollout_steps is not None:
            gt_paths_by_step = {s: [] for s in rollout_steps}
            exp_paths_by_step = {s: [] for s in rollout_steps}
            gt_batch_by_step = {s: [] for s in rollout_steps}
            exp_batch_by_step = {s: [] for s in rollout_steps}
        
        for ep in batch_eps:
            gt_ep_dir = os.path.join(gt_dir, ep)
            exp_ep_dir = os.path.join(exp_dir, ep)
        
            if not os.path.isdir(gt_ep_dir) and not os.path.isdir(exp_ep_dir):
                continue
        
            for sec, image_idx in zip(secs, image_idxs):
                gt_sec_img_path = os.path.join(gt_ep_dir, f'{image_idx}.png')
                gt_sec_img = transforms.ToTensor()(Image.open(gt_sec_img_path).convert("RGB")).unsqueeze(0)
                exp_sec_img_path = os.path.join(exp_ep_dir, f'{image_idx}.png')
                exp_sec_img = transforms.ToTensor()(Image.open(exp_sec_img_path).convert("RGB")).unsqueeze(0)
                
                gt_batch[sec].append(gt_sec_img)
                gt_paths_batch[sec].append(gt_sec_img_path)
                exp_batch[sec].append(exp_sec_img)
                exp_paths_batch[sec].append(exp_sec_img_path)

            if rollout_steps is not None and gt_paths_by_step is not None:
                for step in rollout_steps:
                    gt_p = os.path.join(gt_ep_dir, f'{step}.png')
                    exp_p = os.path.join(exp_ep_dir, f'{step}.png')
                    if not (os.path.isfile(gt_p) and os.path.isfile(exp_p)):
                        continue
                    gt_paths_by_step[step].append(gt_p)
                    exp_paths_by_step[step].append(exp_p)
                    gt_batch_by_step[step].append(
                        transforms.ToTensor()(Image.open(gt_p).convert("RGB")).unsqueeze(0)
                    )
                    exp_batch_by_step[step].append(
                        transforms.ToTensor()(Image.open(exp_p).convert("RGB")).unsqueeze(0)
                    )
            
        for sec in secs:
            lpips_dists = lpips_loss_fn(gt_paths_batch[sec], exp_paths_batch[sec])
            dreamsim_dists = dreamsim_loss_fn(gt_paths_batch[sec], exp_paths_batch[sec])
            dino_dists = dino_loss_fn(gt_paths_batch[sec], exp_paths_batch[sec])
            
            metric_logger.meters[f'{dataset_name}_{eval_name}_lpips_{sec}s'].update(
                _loss_scalar(lpips_dists), n=len(gt_paths_batch[sec])
            )
            metric_logger.meters[f'{dataset_name}_{eval_name}_dreamsim_{sec}s'].update(
                _loss_scalar(dreamsim_dists), n=len(gt_paths_batch[sec])
            )
            metric_logger.meters[f'{dataset_name}_{eval_name}_dino_{sec}s'].update(_loss_scalar(dino_dists), n=len(gt_paths_batch[sec]))
            
            sec_gt_batch = torch.cat(gt_batch[sec], dim=0)
            sec_exp_batch = torch.cat(exp_batch[sec], dim=0)
            
            fid_loss_fn[int(sec)].update(images=sec_gt_batch, is_real=True)
            fid_loss_fn[int(sec)].update(images=sec_exp_batch, is_real=False)

        if (
            rollout_steps is not None
            and fid_per_step is not None
            and gt_paths_by_step is not None
            and exp_paths_by_step is not None
            and gt_batch_by_step is not None
            and exp_batch_by_step is not None
        ):
            for step in rollout_steps:
                gtp = gt_paths_by_step[step]
                if not gtp:
                    continue
                lp = lpips_loss_fn(gtp, exp_paths_by_step[step])
                ds = dreamsim_loss_fn(gtp, exp_paths_by_step[step])
                dn = dino_loss_fn(gtp, exp_paths_by_step[step])
                metric_logger.meters[f'{dataset_name}_{eval_name}_lpips_step_{step}'].update(_loss_scalar(lp), n=len(gtp))
                metric_logger.meters[f'{dataset_name}_{eval_name}_dreamsim_step_{step}'].update(_loss_scalar(ds), n=len(gtp))
                metric_logger.meters[f'{dataset_name}_{eval_name}_dino_step_{step}'].update(_loss_scalar(dn), n=len(gtp))
                sg = torch.cat(gt_batch_by_step[step], dim=0)
                se = torch.cat(exp_batch_by_step[step], dim=0)
                fid_per_step[step].update(images=sg, is_real=True)
                fid_per_step[step].update(images=se, is_real=False)
            
    for sec in secs:
        metric_logger.meters[f'{dataset_name}_{eval_name}_fid_{sec}s'].update(
            fid_loss_fn[int(sec)].compute().item(), n=1
        )

    if rollout_steps is not None and fid_per_step is not None:
        for step in rollout_steps:
            metric_logger.meters[f'{dataset_name}_{eval_name}_fid_step_{step}'].update(
                fid_per_step[step].compute().item(), n=1
            )


def save_metric_to_disk(
    metric_logger,
    log_p: Union[str, Path],
    split_rollout_per_step: bool = False,
):
    metric_logger.synchronize_between_processes()
    log_stats = {k: float(meter.global_avg) for k, meter in metric_logger.meters.items()}
    log_p = Path(log_p)
    if split_rollout_per_step:
        coarse = {k: v for k, v in log_stats.items() if not _is_rollout_per_step_meter_key(k)}
        per_step = {k: v for k, v in log_stats.items() if _is_rollout_per_step_meter_key(k)}
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with log_p.open('w', encoding='utf-8') as json_file:
            json.dump(coarse, json_file, indent=4)
        if per_step:
            step_path = log_p.with_name(f'{log_p.stem}_per_step.json')
            with step_path.open('w', encoding='utf-8') as jf:
                json.dump(per_step, jf, indent=4)
            print(f"Per-step rollout metrics saved to {step_path}")
    else:
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with log_p.open('w', encoding='utf-8') as json_file:
            json.dump(log_stats, json_file, indent=4)


def main(args):
    device = 'cuda'
          
    # Loading Datasets
    dataset_names = args.datasets.split(',')
    
    secs = np.array([2**i for i in range(0, args.num_sec_eval)])
    
    # These loss functions do not accumulate
    lpips_loss_fn = get_loss_fn('lpips', secs, device)
    dreamsim_loss_fn = get_loss_fn('dreamsim', secs, device)
    dino_loss_fn = get_loss_fn('dino', secs, device)

    for dataset_name in dataset_names:
        gt_dataset_dir = os.path.join(args.gt_dir, dataset_name)
        exp_dataset_dir = os.path.join(args.exp_dir, dataset_name)
        
        if 'rollout' in args.eval_types:
            for rollout_fps in args.rollout_fps_values:
                try:
                    metric_logger = dist.MetricLogger(delimiter="  ")
                    print("Evaluating rollout", rollout_fps, dataset_name)
                    # Rollout (LPIPS, DreamSim, FID)
                    eval_name = f'rollout_{rollout_fps}fps'
                    gt_dataset_rollout_dir = os.path.join(gt_dataset_dir, eval_name)
                    exp_dataset_rollout_dir = os.path.join(exp_dataset_dir, eval_name)
                    lim = int(getattr(args, "rollout_step_limit", 0) or 0)
                    secs_rollout = secs
                    if lim > 0:
                        frame_idx = (secs * rollout_fps) - 1
                        mask = frame_idx < lim
                        secs_rollout = secs[mask]
                        if secs_rollout.size == 0:
                            print(
                                f"Skipping rollout ({rollout_fps} fps): rollout_step_limit={lim} "
                                "removes all configured time buckets (check NUM_SEC_EVAL / INPUT_FPS)."
                            )
                            continue
                        print(
                            f"Rollout metrics use PNG steps in [0, {lim - 1}] only; "
                            f"time buckets kept: {secs_rollout.tolist()} (fps={rollout_fps})."
                        )
                    rollout_fid_loss_fn = get_loss_fn('fid', secs_rollout, device)
                    rollout_loss_fns = (lpips_loss_fn, dreamsim_loss_fn, dino_loss_fn, rollout_fid_loss_fn)
                    with torch.no_grad():
                        evaluate(
                            args,
                            dataset_name,
                            'rollout',
                            metric_logger,
                            rollout_loss_fns,
                            gt_dataset_rollout_dir,
                            exp_dataset_rollout_dir,
                            secs_rollout,
                            rollout_fps,
                            rollout_per_step=(not args.no_rollout_per_step),
                        )
                    output_fn = os.path.join(args.exp_dir, f'{dataset_name}_{eval_name}.json')
                    save_metric_to_disk(
                        metric_logger,
                        output_fn,
                        split_rollout_per_step=(not args.no_rollout_per_step),
                    )
                except Exception as e:
                    raise RuntimeError(f"Rollout evaluation failed for {dataset_name}") from e

        if 'time' in args.eval_types:
            try:
                metric_logger = dist.MetricLogger(delimiter="  ")
                print("Evaluating time", dataset_name)
                eval_name = 'time'
                gt_dataset_time_dir = os.path.join(gt_dataset_dir, eval_name)
                exp_dataset_time_dir = os.path.join(exp_dataset_dir, eval_name)
                time_fid_loss_fn = get_loss_fn('fid', secs, device)
                time_loss_fns = (lpips_loss_fn, dreamsim_loss_fn, dino_loss_fn, time_fid_loss_fn)
                with torch.no_grad():
                    evaluate(
                        args,
                        dataset_name,
                        eval_name,
                        metric_logger,
                        time_loss_fns,
                        gt_dataset_time_dir,
                        exp_dataset_time_dir,
                        secs,
                        None,
                        rollout_per_step=False,
                    )
                output_fn = os.path.join(args.exp_dir, f'{dataset_name}_{eval_name}.json')
                save_metric_to_disk(metric_logger, output_fn)
            except Exception as e:
                raise RuntimeError(f"Time evaluation failed for {dataset_name}") from e

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--eval_types", type=str, default='time,rollout,rollout_video', help="evluations")
    parser.add_argument("--gt_dir", type=str, default=None, help="gt directory")
    parser.add_argument("--exp_dir", type=str, default=None, help="experiment directory")
    parser.add_argument("--num_sec_eval", type=int, default=5, help="experiment name")
    parser.add_argument("--datasets", type=str, default="habitat-<test_scene>", help="dataset name")
    
    parser.add_argument("--input_fps", type=int, default=1, help="experiment name")
    parser.add_argument("--rollout_fps_values", type=str, default='1,4', help="")
    parser.add_argument(
        "--no_rollout_per_step",
        action="store_true",
        help="Do not compute/save per-rollout-frame metrics (only 1s/2s/... buckets). Much faster.",
    )
    parser.add_argument(
        "--rollout_step_limit",
        type=int,
        default=0,
        help=(
            "Rollout only: evaluate PNG indices in [0, N). "
            "E.g. 6 uses steps 0..5 for per-step metrics and drops time buckets whose rollout "
            "frame index exceeds this. 0 = no limit (full rollout)."
        ),
    )

    args = parser.parse_args()

    args.rollout_fps_values = [int(fps) for fps in args.rollout_fps_values.split(',')]
    
    args.eval_types = args.eval_types.split(',')
    
    main(args)
