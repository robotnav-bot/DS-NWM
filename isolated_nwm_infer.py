# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from distributed import init_distributed
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import yaml
import argparse
import os
import numpy as np

from diffusers.models import AutoencoderKL

import misc
from flowmatching import flow_matching_infer
import distributed as dist
from models import CDiT_models
from datasets import EvalDataset
from PIL import Image


def load_state_dict_allowing_missing_prefixes(
    module,
    state_dict,
    optional_missing_prefixes=(),
    optional_missing_contains=(),
    optional_unexpected_prefixes=(),
    optional_unexpected_contains=(),
):
    incompatible = module.load_state_dict(state_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)

    def _is_optional_missing(key):
        return any(key.startswith(prefix) for prefix in optional_missing_prefixes) or any(
            token in key for token in optional_missing_contains
        )

    def _is_optional_unexpected(key):
        return any(key.startswith(prefix) for prefix in optional_unexpected_prefixes) or any(
            token in key for token in optional_unexpected_contains
        )

    required_missing = [key for key in missing if not _is_optional_missing(key)]
    required_unexpected = [key for key in unexpected if not _is_optional_unexpected(key)]
    if required_missing or required_unexpected:
        raise RuntimeError(
            "State dict mismatch. "
            f"missing={required_missing}, unexpected={required_unexpected}, "
            f"optional_missing={[key for key in missing if _is_optional_missing(key)]}, "
            f"optional_unexpected={[key for key in unexpected if _is_optional_unexpected(key)]}"
        )
    return incompatible


def save_image(output_file, img, unnormalize_img):
    img = img.detach().cpu()
    if unnormalize_img:
        img = misc.unnormalize(img)
        
    img = img * 255
    img = img.byte()
    image = Image.fromarray(img.permute(1, 2, 0).numpy(), mode='RGB')

    image.save(output_file)
    
    
def get_dataset_eval(config, dataset_name, eval_type, predefined_index=True):
    data_config = config["eval_datasets"][dataset_name]
    if predefined_index:
        candidate = f"data_splits/{dataset_name}/test/{eval_type}.pkl"
        predefined_index = candidate if os.path.exists(candidate) else None
        if predefined_index is None:
            print(f"Warning: predefined index not found at {candidate}, building index dynamically.")
    else:
        predefined_index = None

    
    dataset = EvalDataset(
                data_folder=data_config["data_folder"],
                data_split_folder=data_config["test"],
                dataset_name=dataset_name,
                image_size=config["image_size"],
                min_dist_cat=config["eval_distance"]["eval_min_dist_cat"],
                max_dist_cat=config["eval_distance"]["eval_max_dist_cat"],
                len_traj_pred=config["eval_len_traj_pred"],
                traj_stride=config["traj_stride"], 
                context_size=config["eval_context_size"],
                normalize=config["normalize"],
                transform=misc.transform,
                goals_per_obs=4,
                predefined_index=predefined_index,
                traj_names='traj_names.txt'
            )
    
    return dataset


def resolve_eval_dataset_name(dataset_name, eval_datasets):
    """Resolve CLI dataset token to a key in config['eval_datasets'].

    Supports both canonical names (e.g. "habitat-<test_scene>") and scene IDs
    (e.g. "<test_scene>") for Habitat datasets.
    """
    name = (dataset_name or "").strip()
    if not name:
        raise ValueError("Empty dataset name found in --datasets")

    candidates = [name]
    if name.startswith("habitat-"):
        scene_id = name[len("habitat-"):]
        if scene_id:
            candidates.append(scene_id)
    else:
        candidates.append(f"habitat-{name}")

    for candidate in candidates:
        if candidate in eval_datasets:
            return candidate

    available = sorted(eval_datasets.keys())
    available_preview = ", ".join(available[:10]) + (" ..." if len(available) > 10 else "")
    raise KeyError(
        f"Dataset {name!r} not found in eval_datasets. "
        f"Tried aliases: {candidates}. Available keys: {available_preview}"
    )


def load_inference_model(config, ckp, num_cond, latent_size, device):
    model = CDiT_models[config["model"]](
        context_size=num_cond,
        input_size=latent_size,
        in_channels=4,
    )
    print(
        load_state_dict_allowing_missing_prefixes(
            model,
            ckp["ema"],
            optional_missing_prefixes=("final_layer.",),
        )
    )
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def model_forward_wrapper(all_models, curr_obs, curr_delta, num_timesteps, latent_size, device, num_cond, num_goals=1, rel_t=None,
                          fm_num_timesteps=1000, fm_num_inference_steps=10):
    model, vae = all_models
    x = curr_obs.to(device)
    y = curr_delta.to(device)

    with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        B, T = x.shape[:2]

        if rel_t is None:
            rel_t = (torch.ones(B) * (1. / 128.)).to(device)
            rel_t *= num_timesteps

        x = x.flatten(0, 1)
        x = vae.encode(x).latent_dist.sample().mul_(0.18215).unflatten(0, (B, T))
        x_cond = x[:, :num_cond].unsqueeze(1).expand(B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4]).flatten(0, 1)
        y = y.flatten(0, 1)
        rel_t = rel_t.unsqueeze(1).expand(B, num_goals).flatten(0, 1)
        return flow_matching_infer(
            model, vae, None, y, rel_t, x_cond, None,
            latent_size=latent_size, num_goals=num_goals, device=device,
            num_inference_steps=fm_num_inference_steps, num_timesteps=fm_num_timesteps,
        )


def _torch_action_stats(device, dtype):
    stats = misc.data_config["action_stats"]
    return {
        "min": torch.as_tensor(stats["min"], device=device, dtype=dtype).view(1, 1, 2),
        "max": torch.as_tensor(stats["max"], device=device, dtype=dtype).view(1, 1, 2),
    }


def _normalize_xy_torch(xy, stats):
    nxy = (xy - stats["min"]) / (stats["max"] - stats["min"])
    return nxy * 2 - 1


def _unnormalize_xy_torch(xy, stats):
    nxy = (xy + 1) / 2
    return nxy * (stats["max"] - stats["min"]) + stats["min"]


def _wrap_angle_torch(theta):
    return torch.atan2(torch.sin(theta), torch.cos(theta))


def rollout_delta_to_block_local_pose(delta, rollout_stride):
    """Convert dataset deltas into per-rollout-block local target poses."""
    if delta.shape[1] % rollout_stride != 0:
        raise ValueError(
            f"delta length {delta.shape[1]} must be divisible by rollout_stride={rollout_stride}"
        )

    stats = _torch_action_stats(delta.device, delta.dtype)

    abs_pose = torch.cumsum(delta, dim=1)
    abs_xy = _unnormalize_xy_torch(abs_pose[..., :2], stats)
    abs_yaw = abs_pose[..., 2]

    end_xy = abs_xy[:, rollout_stride - 1::rollout_stride]
    end_yaw = abs_yaw[:, rollout_stride - 1::rollout_stride]

    zero_xy = torch.zeros_like(end_xy[:, :1])
    zero_yaw = torch.zeros_like(end_yaw[:, :1])
    start_xy = torch.cat((zero_xy, end_xy[:, :-1]), dim=1)
    start_yaw = torch.cat((zero_yaw, end_yaw[:, :-1]), dim=1)

    dxy = end_xy - start_xy
    cos_yaw = torch.cos(start_yaw)
    sin_yaw = torch.sin(start_yaw)
    rel_x = dxy[..., 0] * cos_yaw + dxy[..., 1] * sin_yaw
    rel_y = -dxy[..., 0] * sin_yaw + dxy[..., 1] * cos_yaw
    rel_xy = torch.stack((rel_x, rel_y), dim=-1)
    rel_yaw = _wrap_angle_torch(end_yaw - start_yaw).unsqueeze(-1)

    rel_xy = _normalize_xy_torch(rel_xy, stats)
    return torch.cat((rel_xy, rel_yaw), dim=-1)

def generate_rollout(args, output_dir, rollout_fps, idxs, all_models, obs_image, gt_image, delta, num_cond, device):
    rollout_stride = args.input_fps // rollout_fps
    gt_image = gt_image[:, rollout_stride-1::rollout_stride]
    delta = rollout_delta_to_block_local_pose(delta, rollout_stride)
    curr_obs = obs_image.clone().to(device)
    
    for i in range(gt_image.shape[1]):
        curr_delta = delta[:, i:i+1].to(device)
        if args.gt:
            x_pred_pixels = gt_image[:, i].clone().to(device)
        else:
            x_pred_pixels = model_forward_wrapper(
                all_models, curr_obs, curr_delta, rollout_stride, args.latent_size, num_cond=num_cond, num_goals=1, device=device,
                fm_num_timesteps=args.fm_num_timesteps, fm_num_inference_steps=args.fm_num_inference_steps,
            )

        curr_obs = torch.cat((curr_obs, x_pred_pixels.unsqueeze(1)), dim=1) # append current prediction
        curr_obs = curr_obs[:, 1:] # remove first observation
        visualize_preds(output_dir, idxs, i, x_pred_pixels)

def generate_time(args, output_dir, idxs, all_models, obs_image, gt_output, delta, secs, num_cond, device):
    eval_timesteps = [sec*args.input_fps for sec in secs]
    print(f"eval_timesteps: {eval_timesteps}")
    T_avail = min(gt_output.shape[1], delta.shape[1])
    for sec, timestep in zip(secs, eval_timesteps):
        if timestep > T_avail:
            print(f"Skipping sec={sec}s (timestep={timestep}): exceeds available frames ({T_avail})")
            continue
        curr_delta = delta[:, :timestep].sum(dim=1, keepdim=True)
        if args.gt:
            x_pred_pixels = gt_output[:, timestep-1].clone().to(device)
        else:
            x_pred_pixels = model_forward_wrapper(
                all_models, obs_image, curr_delta, timestep, args.latent_size, num_cond=num_cond, num_goals=1, device=device,
                fm_num_timesteps=args.fm_num_timesteps, fm_num_inference_steps=args.fm_num_inference_steps,
            )
        visualize_preds(output_dir, idxs, sec, x_pred_pixels)

def visualize_preds(output_dir, idxs, sec, x_pred_pixels):
    # Avoid idxs.squeeze(): batch_size==1 can yield a 0-d tensor and break iteration.
    flat_idx = idxs.detach().reshape(-1)
    for batch_idx in range(flat_idx.shape[0]):
        sample_idx = int(flat_idx[batch_idx].item())
        sample_folder = os.path.join(output_dir, f'id_{sample_idx}')
        os.makedirs(sample_folder, exist_ok=True)
        image_file = os.path.join(sample_folder, f'{sec}.png')
        save_image(image_file, x_pred_pixels[batch_idx], True)

@torch.no_grad()
def main(args):
    _, _, device, _ = init_distributed()
    print(args)
    device = torch.device(device)
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    exp_eval = args.exp

    # model & config setup
    if args.gt:
        args.save_output_dir = os.path.join(args.output_dir, 'gt')
    else:
        exp_name = os.path.basename(exp_eval).split('.')[0]
        args.save_output_dir = os.path.join(args.output_dir, exp_name)
    
    if args.ckp != 'latest':
        args.save_output_dir = args.save_output_dir + "_%s" % args.ckp

    os.makedirs(args.save_output_dir, exist_ok=True)

    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config

    with open(exp_eval, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)
    from config_utils import expand_habitat_list_config
    expand_habitat_list_config(config)
    if not (args.datasets or "").strip():
        args.datasets = ",".join(config["eval_datasets"].keys())

    args.fm_num_timesteps = config.get('fm_num_timesteps', 1000)
    args.fm_num_inference_steps = config.get('fm_num_inference_steps', 10)

    latent_size = config['image_size'] // 8
    args.latent_size = config['image_size'] // 8

    num_cond = config['context_size']
    print("loading")
    model_lst = (None, None)
    if not args.gt:
        ckp_path = os.path.join(config["results_dir"], config["run_name"], "checkpoints", f"{args.ckp}.pth.tar")
        ckp = torch.load(ckp_path, map_location="cpu", weights_only=False)
        model = load_inference_model(
            config, ckp, num_cond, latent_size, device
        )
        model = torch.compile(model)
        vae_path = args.vae_path or config.get("vae_path", "<vae_path>")
        vae = AutoencoderKL.from_pretrained(vae_path).to(device)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device], find_unused_parameters=False
        )
        model_lst = (model, vae)

    # Loading Datasets
    requested_dataset_names = [d.strip() for d in args.datasets.split(',') if d.strip()]
    dataset_names = [resolve_eval_dataset_name(d, config["eval_datasets"]) for d in requested_dataset_names]
    datasets = {}

    for dataset_name in dataset_names:
        dataset_val = get_dataset_eval(config, dataset_name, args.eval_type, predefined_index=True)

        if len(dataset_val) % num_tasks != 0:
            print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                    'This will slightly alter validation results as extra duplicate entries are added to achieve '
                    'equal num of samples per-process.')
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)

        curr_data_loader = torch.utils.data.DataLoader(
                            dataset_val, sampler=sampler_val,
                            batch_size=args.batch_size,
                            num_workers=args.num_workers,
                            pin_memory=True,
                            drop_last=False
                        )
        datasets[dataset_name] = curr_data_loader

    print_freq = 1
    header = 'Evaluation: '
    metric_logger = dist.MetricLogger(delimiter="  ")

    for dataset_name in dataset_names:
        dataset_save_output_dir = os.path.join(args.save_output_dir, dataset_name)
        os.makedirs(dataset_save_output_dir, exist_ok=True)
        curr_data_loader = datasets[dataset_name]
        
        for data_iter_step, (idxs, obs_image, gt_image, delta) in enumerate(metric_logger.log_every(curr_data_loader, print_freq, header)):
            with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
                obs_image = obs_image[:, -num_cond:].to(device)
                gt_image = gt_image.to(device)
                num_cond = config["context_size"]
                if args.eval_type == 'rollout':
                    for rollout_fps in args.rollout_fps_values:
                        curr_rollout_output_dir = os.path.join(dataset_save_output_dir, f'rollout_{rollout_fps}fps')
                        os.makedirs(curr_rollout_output_dir, exist_ok=True)
                        generate_rollout(
                            args, curr_rollout_output_dir, rollout_fps, idxs, model_lst,
                            obs_image, gt_image, delta, num_cond, device,
                        )
                elif args.eval_type == 'time':
                    secs = np.array([2**i for i in range(0, args.num_sec_eval)])
                    curr_time_output_dir = os.path.join(dataset_save_output_dir, 'time')
                    os.makedirs(curr_time_output_dir, exist_ok=True)
                    generate_time(
                        args, curr_time_output_dir, idxs, model_lst,
                        obs_image, gt_image, delta, secs, num_cond, device,
                    )
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--output_dir", type=str, default="eval_out", help="output directory")
    parser.add_argument("--exp", type=str, default="config/ds_nwm.yaml", help="experiment config")
    parser.add_argument("--ckp", type=str, default='0060000', help="checkpoint name, e.g. latest or 0040000")
    parser.add_argument("--vae-path", type=str, default=None, help="path or model id for the VAE tokenizer")
    parser.add_argument("--num_sec_eval", type=int, default=5)
    parser.add_argument("--input_fps", type=int, default=1)
    parser.add_argument("--datasets", type=str, default="", help="comma-separated dataset names; if empty, use all from eval_config (e.g. 9 habitat test scenes)")
    parser.add_argument("--num_workers", type=int, default=8, help="num workers")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--eval_type", type=str, default="time", help="type of evaluation has to be either 'time' or 'rollout'")
    # Rollout Evaluation Args
    parser.add_argument("--rollout_fps_values", type=str, default='1', help="")
    parser.add_argument("--gt", type=int, default=0, help="set to 1 to produce ground truth evaluation set")
    args = parser.parse_args()
    
    args.rollout_fps_values = [int(fps) for fps in args.rollout_fps_values.split(',')]
    
    main(args)




