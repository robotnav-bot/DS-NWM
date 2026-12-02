# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# NoMaD, GNM, ViNT: https://github.com/robodhruv/visualnav-transformer
# --------------------------------------------------------

from typing import Optional
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from collections import OrderedDict
from copy import deepcopy
from time import time
import argparse
import logging
import os
import math
import yaml
import hashlib
import torch.nn.functional as F

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torch.utils.data.distributed import DistributedSampler
from diffusers.models import AutoencoderKL

from distributed import init_distributed
from models import CDiT_models
from datasets import TrainingDataset
from misc import transform
from config_utils import expand_habitat_list_config
from flowmatching import create_flow_targets
from probe import LocationProbe

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace('_orig_mod.', '')
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def compute_grl_alpha(
    train_steps: int,
    total_train_steps: int,
    schedule: str,
    gamma: float,
    warmup_ratio: float,
    power: float,
    alpha_max: float = 1.0,
    alpha_constant: Optional[float] = None,
) -> float:
    """Compute GRL alpha with configurable schedules. Final alpha is scaled so its max equals alpha_max."""
    if schedule == "constant":
        if alpha_constant is not None:
            return float(alpha_constant)
        return float(alpha_max)

    p = min(train_steps / max(total_train_steps, 1), 1.0)
    p = max(p, 0.0)
    warmup_ratio = min(max(warmup_ratio, 0.0), 0.99)

    if schedule == "sigmoid":
        raw = 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0
        return raw * alpha_max

    if schedule == "delayed_power":
        if p <= warmup_ratio:
            return 0.0
        p_eff = (p - warmup_ratio) / max(1.0 - warmup_ratio, 1e-8)
        p_eff = min(max(p_eff, 0.0), 1.0)
        return (p_eff ** max(power, 1.0)) * alpha_max

    raise ValueError(
        f"Unknown grl_alpha_schedule={schedule!r}. "
        "Use one of: constant, sigmoid, delayed_power."
    )


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def maybe_limit_dataset_per_scene(dataset, max_samples: int, dataset_name: str):
    """Limit one scene dataset to a deterministic random subset."""
    if max_samples <= 0 or len(dataset) <= max_samples:
        return dataset

    seed_bytes = hashlib.sha1(dataset_name.encode("utf-8")).digest()[:8]
    generator = torch.Generator()
    generator.manual_seed(int.from_bytes(seed_bytes, "big"))
    keep_indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    return Subset(dataset, keep_indices)

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new CDiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    _, rank, device, _ = init_distributed()
    # rank = dist.get_rank()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config
    
    with open(args.config, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)
    if args.max_steps is None:
        args.max_steps = int(config.get("max_steps", 400000))
    expand_habitat_list_config(config)

    # Setup an experiment folder:
    os.makedirs(config['results_dir'], exist_ok=True)  # Make results folder (holds all experiment subfolders)
    experiment_dir = f"{config['results_dir']}/{config['run_name']}"  # Create an experiment folder
    checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    else:
        logger = create_logger(None)

    # Create model:
    vae_path = config.get("vae_path", "<vae_path>")
    tokenizer = AutoencoderKL.from_pretrained(vae_path).to(device)
    latent_size = config['image_size'] // 8

    assert config['image_size'] % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    num_cond = config['context_size']

    model = CDiT_models[config['model']](
        context_size=num_cond, input_size=latent_size, in_channels=4,
    ).to(device)

    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)

    scene_name_to_idx = {name: idx for idx, name in enumerate(config["datasets"])}
    if rank == 0:
        logger.info(f"Scene name -> index mapping: {scene_name_to_idx}")

    use_grl = config.get("use_grl", False)
    probes: dict = {}        # layer_name -> LocationProbe
    hook_features: dict = {} # layer_name -> captured activation tensor
    probe_hooks: list = []   # hook handles for cleanup

    if use_grl:
        num_envs       = len(config["datasets"])
        # alpha is scheduled dynamically.
        grl_alpha_schedule = str(config.get("grl_alpha_schedule", "delayed_power"))
        grl_gamma      = float(config.get("grl_gamma", 10.0))
        grl_warmup_ratio = float(config.get("grl_warmup_ratio", 0.3))
        grl_ramp_power = float(config.get("grl_ramp_power", 2.0))
        grl_lambda_pos = float(config.get("grl_lambda_pos", 0.1))
        grl_lambda_env = float(config.get("grl_lambda_env", 0.1))
        grl_alpha_max  = float(config.get("grl_alpha_max", config.get("grl_alpha", 1.0)))
        _pos_scale     = float(config.get("grl_pos_scale", 10.0))

        # CDiT hidden_size is the feature dimension of every transformer block.
        hidden_size = model.pos_embed.shape[-1]

        for layer_name in config.get("grl_probe_layers", ["blocks.27"]):
            probes[layer_name] = LocationProbe(hidden_size, num_envs).to(device)

        if rank == 0:
            logger.info(
                f"GRL probes on layers {list(probes.keys())}, "
                f"schedule={grl_alpha_schedule}, gamma={grl_gamma}, warmup={grl_warmup_ratio}, "
                f"power={grl_ramp_power}, alpha_max={grl_alpha_max}, "
                f"lambda_pos={grl_lambda_pos}, lambda_env={grl_lambda_env}"
            )

    # Optimizer (model params + optional probe params)
    lr = float(config.get('lr', 1e-4))
    _probe_params = [p for probe in probes.values() for p in probe.parameters()]
    opt = torch.optim.AdamW(
        list(model.parameters()) + _probe_params, lr=lr, weight_decay=0,
    )

    bfloat_enable = bool(hasattr(args, 'bfloat16') and args.bfloat16)
    if bfloat_enable:
        scaler = torch.amp.GradScaler()

    # load existing checkpoint
    latest_path = os.path.join(checkpoint_dir, "latest.pth.tar")
    print('Searching for model from ', checkpoint_dir)
    start_epoch = 0
    train_steps = 0
    if os.path.isfile(latest_path) or config.get('from_checkpoint', 0):
        if os.path.isfile(latest_path) and config.get('from_checkpoint', 0):
            raise ValueError("Resuming from checkpoint, this might override latest.pth.tar!!")
        latest_path = latest_path if os.path.isfile(latest_path) else config.get('from_checkpoint', 0)
        print("Loading model from ", latest_path)
        latest_checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False) 

        if "model" in latest_checkpoint:
            model_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['model'].items()}
            res = model.load_state_dict(model_ckp, strict=True)
            print("Loading model weights", res)

            model_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['ema'].items()}
            res = ema.load_state_dict(model_ckp, strict=True)
            print("Loading EMA model weights", res)
        else:
            update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights

        if "opt" in latest_checkpoint:
            opt_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['opt'].items()}
            opt.load_state_dict(opt_ckp)
            print("Loading optimizer params")
        
        if "epoch" in latest_checkpoint:
            start_epoch = latest_checkpoint['epoch'] + 1

        if "train_steps" in latest_checkpoint:
            train_steps = latest_checkpoint["train_steps"]

        if bfloat_enable and "scaler" in latest_checkpoint:
            scaler.load_state_dict(latest_checkpoint["scaler"])

        if use_grl and "probes" in latest_checkpoint:
            for k, v in latest_checkpoint["probes"].items():
                if k in probes:
                    probes[k].load_state_dict(v)
                    print(f"Loaded GRL probe weights for layer '{k}'")
        
    # ~40% speedup but might leads to worse performance depending on pytorch version
    if args.max_steps > 0 and train_steps >= args.max_steps:
        logger.info("Checkpoint already reached the requested maximum step.")
        cleanup()
        return
    if dist.get_world_size() > 1:
        probes = {k: DDP(v, device_ids=[device]) for k, v in probes.items()}
        for tensor in ema.state_dict().values():
            dist.broadcast(tensor, src=0)
    if args.torch_compile:
        model = torch.compile(model)
    model = DDP(model, device_ids=[device])

    fm_num_timesteps = int(config.get("fm_num_timesteps", 1000))

    if rank == 0:
        logger.info(f"CDiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.info("training objective=flowmatching")

    # Register GRL forward hooks after DDP/compile so the underlying CDiT
    # submodule is stable.  Hooks fire on model.module (the CDiT inside DDP).
    if use_grl:
        def _make_hook(name):
            def _hook(module, inp, output):
                # CDiT block outputs shape: (N, num_patches, hidden_size)
                # Mean-pool patches to (N, hidden_size) for the probe.
                hook_features[name] = output.mean(dim=1)
            return _hook

        _raw_model = getattr(model.module, "_orig_mod", model.module)
        for layer_name in probes:
            _mod = _raw_model
            for part in layer_name.split("."):
                _mod = _mod[int(part)] if part.isdigit() else getattr(_mod, part)
            probe_hooks.append(_mod.register_forward_hook(_make_hook(layer_name)))

        if rank == 0:
            logger.info(f"GRL hooks registered on: {list(probes.keys())}")

    train_dataset = []
    test_dataset = []

    for dataset_name in config["datasets"]:
        data_config = config["datasets"][dataset_name]

        for data_split_type in ["train", "test"]:
            if data_split_type in data_config:
                    goals_per_obs = int(data_config["goals_per_obs"])
                    if data_split_type == 'test':
                        goals_per_obs = 4 # standardize testing
                    
                    if "distance" in data_config:
                        min_dist_cat=data_config["distance"]["min_dist_cat"]
                        max_dist_cat=data_config["distance"]["max_dist_cat"]
                    else:
                        min_dist_cat=config["distance"]["min_dist_cat"]
                        max_dist_cat=config["distance"]["max_dist_cat"]

                    if "len_traj_pred" in data_config:
                        len_traj_pred=data_config["len_traj_pred"]
                    else:
                        len_traj_pred=config["len_traj_pred"]

                    dataset = TrainingDataset(
                        data_folder=data_config["data_folder"],
                        data_split_folder=data_config[data_split_type],
                        dataset_name=dataset_name,
                        image_size=config["image_size"],
                        min_dist_cat=min_dist_cat,
                        max_dist_cat=max_dist_cat,
                        len_traj_pred=len_traj_pred,
                        context_size=config["context_size"],
                        normalize=config["normalize"],
                        goals_per_obs=goals_per_obs,
                        transform=transform,
                        predefined_index=None,
                        traj_stride=1,
                        max_trajectories=int(data_config.get("max_trajectories", 0)),
                    )
                    max_samples = int(data_config.get("max_samples", 0))
                    dataset = maybe_limit_dataset_per_scene(dataset, max_samples, dataset_name)
                    if data_split_type == "train":
                        train_dataset.append(dataset)
                    else:
                        test_dataset.append(dataset)
                    max_trajectories = int(data_config.get("max_trajectories", 0))
                    limit_parts = []
                    if max_trajectories > 0:
                        limit_parts.append(f"max_trajectories={max_trajectories}")
                    if max_samples > 0:
                        limit_parts.append(f"max_samples={max_samples}")
                    limit_msg = f", {', '.join(limit_parts)}" if limit_parts else ""
                    print(f"Dataset: {dataset_name} ({data_split_type}), size: {len(dataset)}{limit_msg}")

    # combine all the datasets from different robots
    print(f"Combining {len(train_dataset)} datasets.")
    train_dataset = ConcatDataset(train_dataset)
    test_dataset = ConcatDataset(test_dataset)

    sampler = DistributedSampler(
        train_dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        sampler=sampler,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True,
        persistent_workers=True
    )
    logger.info(f"Dataset contains {len(train_dataset):,} images")

    # Prepare models for training:
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # Total steps used to normalize p in [0, 1] for GRL alpha scheduling.
    total_train_steps = args.epochs * len(loader)
    if getattr(args, "max_steps", 0) > 0:
        total_train_steps = min(total_train_steps, args.max_steps)
        logger.info(f"Using max training steps: {args.max_steps}")
    else:
        logger.info(f"Using total epochs: {args.epochs}")
    # Variables for monitoring/logging purposes:
    log_steps = 0
    running_loss = 0
    running_main_loss = 0.0
    running_probe_pos_loss = 0.0
    running_probe_env_loss = 0.0
    running_grl_alpha = 0.0
    start_time = time()

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")

        for x, y, rel_t, abs_coords, scene_names in loader:
            x          = x.to(device, non_blocking=True)
            y          = y.to(device, non_blocking=True)
            rel_t      = rel_t.to(device, non_blocking=True)
            abs_coords = abs_coords.to(device, non_blocking=True)
            scene_ids  = torch.tensor(
                [scene_name_to_idx[n] for n in scene_names], dtype=torch.long, device=device
            )

            with torch.amp.autocast('cuda', enabled=bfloat_enable, dtype=torch.bfloat16):
                with torch.no_grad():
                    # Map input images to latent space + normalize latents:
                    B, T = x.shape[:2]
                    x = x.flatten(0, 1)
                    x = tokenizer.encode(x).latent_dist.sample().mul_(0.18215)
                    x = x.unflatten(0, (B, T))

                num_goals = T - num_cond
                x_start = x[:, num_cond:].flatten(0, 1)
                x_cond  = (x[:, :num_cond]
                            .unsqueeze(1)
                            .expand(B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4])
                            .flatten(0, 1))
                y_flat     = y.flatten(0, 1)
                rel_t_flat = rel_t.flatten(0, 1)

                x_t, v_t, t_fm = create_flow_targets(x_start, num_timesteps=fm_num_timesteps)
                # Scale t to the embedding range expected by the sinusoidal embedder.
                t_emb = t_fm * fm_num_timesteps
                v_pred = model(x_t, t_emb, y_flat, x_cond, rel_t_flat)
                if isinstance(v_pred, tuple):
                    v_pred = v_pred[0]
                main_loss = F.mse_loss(v_pred, v_t)

            loss = main_loss

            if use_grl and hook_features:
                grl_alpha = compute_grl_alpha(
                    train_steps=train_steps,
                    total_train_steps=total_train_steps,
                    schedule=grl_alpha_schedule,
                    gamma=grl_gamma,
                    warmup_ratio=grl_warmup_ratio,
                    power=grl_ramp_power,
                    alpha_max=grl_alpha_max,
                )

                _probe_pos_loss = torch.tensor(0.0, device=device)
                _probe_env_loss = torch.tensor(0.0, device=device)

                # hook_features[name]: (B*num_goals, hidden_size)
                # abs_coords: (B, goals_per_obs, 3), goal frames only
                # Position target: (B, num_goals, 2) to flat (B*num_goals, 2)
                _pos_target = (abs_coords[:, :, :2].float() / _pos_scale
                               ).reshape(B * num_goals, 2)
                # Environment target: same scene_id for each goal in a sample.
                _scene_ids_flat = (scene_ids.unsqueeze(1)
                                   .expand(B, num_goals)
                                   .reshape(B * num_goals))

                for layer_name, probe in probes.items():
                    feat = hook_features[layer_name].float()          # (B*num_goals, H)
                    feat = F.normalize(feat, p=2, dim=-1)
                    pos_pred, env_pred = probe(feat, alpha=grl_alpha)
                    _probe_pos_loss = _probe_pos_loss + F.mse_loss(pos_pred, _pos_target)
                    _probe_env_loss = _probe_env_loss + F.cross_entropy(env_pred, _scene_ids_flat)

                loss = loss + grl_lambda_pos * _probe_pos_loss + grl_lambda_env * _probe_env_loss
            

            opt.zero_grad()
            if not bfloat_enable:
                loss.backward()
                opt.step()
            else:
                scaler.scale(loss).backward()
                if config.get('grad_clip_val', 0) > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config['grad_clip_val'])
                scaler.step(opt)
                scaler.update()

            update_ema(ema, model.module)

            # Log loss values:
            running_loss += loss.detach().item()
            running_main_loss += main_loss.detach().item()
            if use_grl and hook_features:
                running_probe_pos_loss += _probe_pos_loss.detach().item()
                running_probe_env_loss += _probe_env_loss.detach().item()
                running_grl_alpha += grl_alpha
            log_steps += 1
            train_steps += 1

            final_step = args.max_steps > 0 and train_steps >= args.max_steps
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                samples_per_sec = dist.get_world_size() * x_cond.shape[0] * steps_per_sec
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                avg_main_loss = running_main_loss / log_steps
                if use_grl and hook_features:
                    avg_probe_pos = running_probe_pos_loss / log_steps
                    avg_probe_env = running_probe_env_loss / log_steps
                    avg_alpha     = running_grl_alpha / log_steps
                    logger.info(
                        f"(step={train_steps:07d}) "
                        f"Total Loss: {avg_loss:.4f}, "
                        f"Main Loss: {avg_main_loss:.4f}, "
                        f"GRL Pos Loss: {avg_probe_pos:.4f}, "
                        f"GRL Env Loss: {avg_probe_env:.4f}, "
                        f"GRL alpha: {avg_alpha:.4f}, "
                        f"Train Steps/Sec: {steps_per_sec:.2f}, "
                        f"Samples/Sec: {samples_per_sec:.2f}"
                    )
                    running_probe_pos_loss = 0.0
                    running_probe_env_loss = 0.0
                    running_grl_alpha = 0.0
                else:
                    logger.info(
                        f"(step={train_steps:07d}) "
                        f"Total Loss: {avg_loss:.4f}, "
                        f"Main Loss: {avg_main_loss:.4f}, "
                        f"Train Steps/Sec: {steps_per_sec:.2f}, "
                        f"Samples/Sec: {samples_per_sec:.2f}"
                    )
                # Reset monitoring variables:
                running_loss = 0
                running_main_loss = 0.0
                log_steps = 0
                start_time = time()

            # Save DiT checkpoint:
            if final_step or train_steps % args.ckpt_every == 0:
                if rank == 0:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args,
                        "epoch": epoch,
                        "train_steps": train_steps,
                    }
                    if bfloat_enable:
                        checkpoint.update({"scaler": scaler.state_dict()})
                    if use_grl:
                        checkpoint["probes"] = {k: (v.module if isinstance(v, DDP) else v).state_dict() for k, v in probes.items()}
                    checkpoint_path = f"{checkpoint_dir}/latest.pth.tar"
                    torch.save(checkpoint, checkpoint_path + ".tmp")
                    os.replace(checkpoint_path + ".tmp", checkpoint_path)
                    if final_step or train_steps % (10*args.ckpt_every) == 0:
                        checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pth.tar"
                        torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
            
            if final_step:
                cleanup()
                return

            if train_steps % args.eval_every == 0 and train_steps > 0:
                eval_start_time = time()
                save_dir = os.path.join(experiment_dir, str(train_steps))
                sim_score = evaluate(
                    ema, tokenizer, test_dataset, rank,
                    config["batch_size"], config["num_workers"], latent_size, device,
                    save_dir, args.global_seed, bfloat_enable, num_cond,
                    fm_num_timesteps=fm_num_timesteps,
                    fm_num_inference_steps=int(config.get("fm_num_inference_steps", 10)),
                )
                dist.barrier()
                eval_end_time = time()
                eval_time = eval_end_time - eval_start_time
                logger.info(f"(step={train_steps:07d}) Perceptual Loss: {sim_score:.4f}, Eval Time: {eval_time:.2f}")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    logger.info("Done!")
    cleanup()


@torch.no_grad()
def evaluate(model, vae, test_dataloaders, rank, batch_size, num_workers,
             latent_size, device, save_dir, seed, bfloat_enable, num_cond,
             fm_num_timesteps=1000, fm_num_inference_steps=10):
    sampler = DistributedSampler(
        test_dataloaders,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=seed
    )
    loader = DataLoader(
        test_dataloaders,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    # Perceptual similarity model (LPIPS).
    from lpips import LPIPS
    eval_model = LPIPS(net='vgg').to(device)
    score = torch.tensor(0.).to(device)
    n_samples = torch.tensor(0).to(device)

    # Dataset returns (x, y, rel_t, abs_coords, scene_names); last two unused here.
    for x, y, rel_t, _abs_coords, _scene_names in loader:
        x     = x.to(device)
        y     = y.to(device)
        rel_t = rel_t.to(device).flatten(0, 1)
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            B, T    = x.shape[:2]
            num_goals = T - num_cond

            # Encode all frames to latent space.
            x_lat = vae.encode(x.flatten(0, 1)).latent_dist.sample().mul_(0.18215).unflatten(0, (B, T))
            x_cond = (x_lat[:, :num_cond]
                      .unsqueeze(1)
                      .expand(B, num_goals, num_cond, x_lat.shape[2], x_lat.shape[3], x_lat.shape[4])
                      .flatten(0, 1))
            y_flat = y.flatten(0, 1)

            z = torch.randn(B * num_goals, 4, latent_size, latent_size, device=device)
            delta_t = 1.0 / fm_num_inference_steps
            for step in range(fm_num_inference_steps):
                t_val = step / fm_num_inference_steps
                t_vec = torch.full((B * num_goals,), t_val * fm_num_timesteps, device=device)
                v = model(z, t_vec, y_flat, x_cond, rel_t)
                if isinstance(v, tuple):
                    v = v[0]
                z = z + v * delta_t
            samples = vae.decode(z / 0.18215).sample

            samples = torch.clip(samples, -1., 1.)

            x_start_pixels = x[:, num_cond:].flatten(0, 1)
            x_cond_pixels  = (x[:, :num_cond]
                              .unsqueeze(1)
                              .expand(B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4])
                              .flatten(0, 1))
            samples        = samples * 0.5 + 0.5
            x_start_pixels = x_start_pixels * 0.5 + 0.5
            x_cond_pixels  = x_cond_pixels * 0.5 + 0.5
            # LPIPS expects inputs in [-1, 1].
            gt_for_lpips = x_start_pixels * 2.0 - 1.0
            pred_for_lpips = samples * 2.0 - 1.0
            res = eval_model(gt_for_lpips, pred_for_lpips)
            res = res.view(-1)
            score     += res.sum()
            n_samples += res.numel()
        break


    dist.all_reduce(score)
    dist.all_reduce(n_samples)
    sim_score = score / n_samples
    return sim_score

def get_args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from YAML (0 = no limit)")
    # parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--bfloat16", type=int, default=1)
    parser.add_argument("--torch-compile", type=int, default=0)
    return parser

if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)



