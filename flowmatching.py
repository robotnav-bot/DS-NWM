"""Flow matching utilities for nwm's CDiT model.

Implements pure conditional flow matching (no shortcut bootstrapping).
The CDiT model operates on single-frame 4-D latents (B, C, H, W), unlike
NOW's UNet3D which uses 5-D tensors (B, C, F, H, W).
"""

import torch
import torch.nn as nn


def create_flow_targets(x_start: torch.Tensor, num_timesteps: int = 1000):
    """Compute flow-matching training targets for a batch of latent frames.

    Samples t ~ Uniform[0, 1), builds the interpolated noisy sample x_t,
    and returns the constant-velocity target v_t = x_1 - (1-1e-5)*x_0.

    Args:
        x_start: clean latent frames, shape (B, C, H, W).
        num_timesteps: number of discrete time bins used for sampling.

    Returns:
        x_t:  noisy interpolated latent, shape (B, C, H, W).
        v_t:  velocity target,           shape (B, C, H, W).
        t:    normalised timesteps in [0, 1), shape (B,).
    """
    B = x_start.shape[0]
    device = x_start.device

    t = torch.randint(0, num_timesteps, (B,), dtype=torch.float32, device=device) / num_timesteps
    t_bc = t.view(B, 1, 1, 1)

    x_0 = torch.randn_like(x_start)
    x_1 = x_start
    x_t = (1.0 - (1.0 - 1e-5) * t_bc) * x_0 + t_bc * x_1
    v_t = x_1 - (1.0 - 1e-5) * x_0

    return x_t, v_t, t


@torch.no_grad()
def flow_matching_infer(
    model: nn.Module,
    vae,
    obs_latents: torch.Tensor,
    y: torch.Tensor,
    rel_t: torch.Tensor,
    x_cond: torch.Tensor,
    scene_ids: torch.Tensor,
    latent_size: int,
    num_goals: int,
    device: torch.device,
    num_inference_steps: int = 10,
    num_timesteps: int = 1000,
):
    """Euler integration for a flow-matching CDiT model.

    Args:
        model:               CDiT model (or DDP-wrapped).
        vae:                 AutoencoderKL tokenizer.
        obs_latents:         not used here (latents already encoded upstream).
        y:                   goal positions, shape (B*num_goals, 3).
        rel_t:               relative time, shape (B*num_goals,).
        x_cond:              context latents, shape (B*num_goals, context_size, C, H, W).
        latent_size:         spatial size of the latent (e.g. 28 for 224-px images).
        num_goals:           goals per observation.
        device:              target device.
        num_inference_steps: number of Euler integration steps.
        num_timesteps:       time-step scale (must match training).

    Returns:
        Decoded pixel samples in [-1, 1], shape (B*num_goals, C, H, W).
    """
    N = y.shape[0]  # B * num_goals
    C = 4           # latent channels

    x = torch.randn(N, C, latent_size, latent_size, device=device)
    delta_t = 1.0 / num_inference_steps

    for step in range(num_inference_steps):
        t_val = step / num_inference_steps
        t_vec = torch.full((N,), t_val * num_timesteps, device=device)
        if scene_ids is None:
            v = model(x, t_vec, y, x_cond, rel_t)
        else:
            v = model(x, t_vec, y, x_cond, rel_t, scene_ids)
        if isinstance(v, tuple):
            v = v[0]
        if v.shape[1] > C:
            v = v[:, :C]
        x = x + v * delta_t

    samples = vae.decode(x / 0.18215).sample
    return torch.clip(samples, -1.0, 1.0)

