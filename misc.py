# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import yaml
import torch
import numpy as np
import os
from typing import Optional
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF


IMAGE_ASPECT_RATIO = (4 / 3)  # all images are centered cropped to a 4:3 aspect ratio in training

with open("config/data_config.yaml", "r") as f:
    data_config = yaml.safe_load(f)

_DEFAULT_METRIC_SPACING = float(data_config["habitat_default"]["metric_waypoint_spacing"])


def resolve_dataset_data_config(dataset_name: str) -> dict:
    """Match datasets.BaseDataset: per-scene key or habitat_default for habitat-*."""
    if dataset_name in data_config:
        return data_config[dataset_name]
    if dataset_name.startswith("habitat-") and "habitat_default" in data_config:
        return data_config["habitat_default"]
    raise KeyError(
        f"Dataset {dataset_name!r} not in config/data_config.yaml "
        f"and no habitat_default fallback"
    )


def get_action_torch(model_output, action_stats, metric_waypoint_spacing: Optional[float] = None):
    """Decode model deltas to cumulative pose in the **start frame** via SE(2) integration.

    Uses an inverse linear map on xy per step;
    translation compounded in the **body frame** at the current yaw.

    Returns cumulative ``(x, y, theta)`` with xy in **meters / metric_waypoint_spacing**; theta in radians.
    """
    d = model_output.reshape(model_output.shape[0], -1, model_output.shape[-1])
    spacing = float(metric_waypoint_spacing if metric_waypoint_spacing is not None else _DEFAULT_METRIC_SPACING)
    device = d.device
    dtype = d.dtype
    min_v = action_stats["min"].to(device=device, dtype=dtype)
    max_v = action_stats["max"].to(device=device, dtype=dtype)
    scale = 2.0 / (max_v - min_v)

    if d.shape[-1] == 2:
        inc_xy_m = d[..., :2] / scale * spacing
        x = torch.cumsum(inc_xy_m[..., 0], dim=1)
        y = torch.cumsum(inc_xy_m[..., 1], dim=1)
        xy_out = torch.stack((x, y), dim=-1) / spacing
        return xy_out.to(dtype=dtype)

    inc_xy_m = d[..., :2] / scale * spacing
    inc_yaw = d[..., 2]

    yaw_before = torch.cat(
        (
            torch.zeros(d.shape[0], 1, device=device, dtype=dtype),
            torch.cumsum(inc_yaw[:, :-1], dim=1),
        ),
        dim=1,
    )
    cos_t = torch.cos(yaw_before)
    sin_t = torch.sin(yaw_before)
    dx_w = cos_t * inc_xy_m[..., 0] - sin_t * inc_xy_m[..., 1]
    dy_w = sin_t * inc_xy_m[..., 0] + cos_t * inc_xy_m[..., 1]
    x = torch.cumsum(dx_w, dim=1)
    y = torch.cumsum(dy_w, dim=1)
    psi = torch.cumsum(inc_yaw, dim=1)

    xy_out = torch.stack((x, y), dim=-1) / spacing
    out = torch.cat((xy_out, psi.unsqueeze(-1)), dim=-1)
    return out.to(dtype=dtype)


def sum_action_deltas_by_stride(delta: torch.Tensor, rollout_stride: int) -> torch.Tensor:
    """Pack per-frame conditioning deltas into non-overlapping stride windows by summation.

    Dataset rows are consecutive differences of cumulative normalized pose (``get_delta_np``), i.e.
    each row encodes motion **from the previous time index to the current one**. Summing over a window
    telescopes to the net pose change across those steps in model space (same idea as
    ``delta[:, :k].sum(dim=1)`` in ``isolated_nwm_infer.generate_time``).

    Upstream trajectories should already be restricted to discrete F/L/R primitives before building
    ``delta``; this only aggregates timesteps for each model forward when ``rollout_stride`` > 1.
    """
    if rollout_stride < 1:
        raise ValueError(f"rollout_stride must be >= 1, got {rollout_stride}")
    if delta.shape[1] % rollout_stride != 0:
        raise ValueError(
            f"delta length {delta.shape[1]} must be divisible by rollout_stride={rollout_stride}"
        )
    b, t, c = delta.shape
    n_blocks = t // rollout_stride
    return delta.reshape(b, n_blocks, rollout_stride, c).sum(dim=2)


def normalize_data(data, stats):
    # nomalize to [0,1]
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    return ndata

def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'].to(ndata) - stats['min'].to(ndata)) + stats['min'].to(ndata)
    return data

def get_data_path(data_folder: str, f: str, time: int, data_type: str = "image"):
    data_ext = {
        # "image": ".jpg",
        "image": ".png",
        # add more data types here
    }
    return os.path.join(data_folder, f, f"{str(time)}{data_ext[data_type]}")

def yaw_rotmat(yaw: float) -> np.ndarray:
    return np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
    )

def angle_difference(theta1, theta2):
    delta_theta = theta2 - theta1    
    delta_theta = delta_theta - 2 * np.pi * np.floor((delta_theta + np.pi) / (2 * np.pi))    
    return delta_theta

def get_delta_np(actions):
    # append zeros to first action (unbatched)
    ex_actions = np.concatenate((np.zeros((1, actions.shape[1])), actions), axis=0)
    delta = ex_actions[1:] - ex_actions[:-1]
    
    return delta
    
# def get_delta_np(actions):
#     """
#     Compute pose deltas as relative changes: each delta is the next pose expressed
#     in the previous frame (not simple subtraction in a single frame).
#     - Position: displacement from prev to next, in previous frame's coordinates.
#     - Yaw: angle_difference(prev_yaw, next_yaw).
#     """
#     n = actions.shape[0]
#     delta = np.zeros_like(actions)
#     # First delta: from start (identity) to first waypoint
#     delta[0] = actions[0]
#     # Subsequent deltas: relative to previous waypoint frame
#     for i in range(1, n):
#         delta[i, :2] = to_local_coords(
#             actions[i, :2].reshape(1, 2),
#             actions[i - 1, :2],
#             actions[i - 1, 2],
#         ).flatten()
#         delta[i, 2] = angle_difference(actions[i - 1, 2], actions[i, 2])
#     return delta

def to_local_coords(
    positions: np.ndarray, curr_pos: np.ndarray, curr_yaw: float
) -> np.ndarray:
    """
    Convert positions to local coordinates

    Args:
        positions (np.ndarray): positions to convert
        curr_pos (np.ndarray): current position
        curr_yaw (float): current yaw
    Returns:
        np.ndarray: positions in local coordinates
    """
    rotmat = yaw_rotmat(curr_yaw)
    if positions.shape[-1] == 2:
        rotmat = rotmat[:2, :2]
    elif positions.shape[-1] == 3:
        pass
    else:
        raise ValueError

    return (positions - curr_pos).dot(rotmat)

def calculate_delta_yaw(unnorm_actions):
    x = unnorm_actions[..., 0]
    y = unnorm_actions[..., 1]
    
    yaw = torch.atan2(y, x).unsqueeze(-1)
    delta_yaw = torch.cat((torch.zeros(yaw.shape[0], 1, yaw.shape[2]).to(yaw.device), yaw), dim=1)
    delta_yaw = delta_yaw[:, 1:, :] - delta_yaw[:, :-1, :]
    
    return delta_yaw

def save_planning_pred(dataset_save_output_dir, B, idxs, obs_image, goal_image, preds, deltas, loss, gt_actions, plan_iter=0):
    for batch_idx, idx in enumerate(idxs.flatten()):
        sample_idx = int(idx)
        sample_folder = os.path.join(dataset_save_output_dir, f'id_{sample_idx}')
        os.makedirs(sample_folder, exist_ok=True)
        
        preds_save = {
            'obs_image': obs_image[batch_idx],
            'goal_image': goal_image[batch_idx],
            'nwm_preds': preds[batch_idx],
            'deltas': deltas[batch_idx],
            'loss': loss[batch_idx],
            'gt_actions': gt_actions[batch_idx],
        }
        preds_file = os.path.join(sample_folder, f"preds_{plan_iter}.pth")
        torch.save(preds_save, preds_file)
        
class CenterCropAR:
    def __init__(self, ar: float = IMAGE_ASPECT_RATIO):
        self.ar = ar

    def __call__(self, img: Image.Image):
        w, h = img.size
        if w > h:
            img = TF.center_crop(img, (h, int(h * self.ar)))
        else:
            img = TF.center_crop(img, (int(w / self.ar), w))
        return img

transform = transforms.Compose([
    CenterCropAR(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
])

unnormalize = transforms.Normalize(
    mean=[-0.5 / 0.5, -0.5 / 0.5, -0.5 / 0.5],
    std=[1 / 0.5, 1 / 0.5, 1 / 0.5]
)


