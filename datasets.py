# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# NoMaD, GNM, ViNT: https://github.com/robodhruv/visualnav-transformer
# --------------------------------------------------------

import numpy as np
import torch
import os
import hashlib
from PIL import Image
from typing import Optional, Tuple
import yaml
import pickle
import tqdm
from torch.utils.data import Dataset
from misc import angle_difference, get_data_path, get_delta_np, normalize_data, to_local_coords

class BaseDataset(Dataset):
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
        max_trajectories: int = 0,
    ):
        self.data_folder = data_folder
        self.data_split_folder = data_split_folder
        self.dataset_name = dataset_name
        self.goals_per_obs = goals_per_obs


        traj_names_file = os.path.join(data_split_folder, traj_names)
        with open(traj_names_file, "r") as f:
            file_lines = f.read()
            self.traj_names = file_lines.split("\n")
        if "" in self.traj_names:
            self.traj_names.remove("")
        self.traj_names = self._limit_traj_names(self.traj_names, max_trajectories)

        self.image_size = image_size
        self.distance_categories = list(range(min_dist_cat, max_dist_cat + 1))
        self.min_dist_cat = self.distance_categories[0]
        self.max_dist_cat = self.distance_categories[-1]
        self.len_traj_pred = len_traj_pred
        self.traj_stride = traj_stride

        self.context_size = context_size
        self.normalize = normalize

        # load data/data_config.yaml
        with open("config/data_config.yaml", "r") as f:
            all_data_config = yaml.safe_load(f)

        dataset_names = list(all_data_config.keys())
        dataset_names.sort()
        # use this index to retrieve the dataset name from the data_config.yaml
        if self.dataset_name in all_data_config:
            self.data_config = all_data_config[self.dataset_name]
        elif self.dataset_name.startswith("habitat-") and "habitat_default" in all_data_config:
            self.data_config = all_data_config["habitat_default"]
        else:
            raise KeyError(f"Dataset {self.dataset_name!r} not in config/data_config.yaml")
        self.transform = transform
        self._load_index(predefined_index)
        self.ACTION_STATS = {}
        for key in all_data_config['action_stats']:
            self.ACTION_STATS[key] = np.expand_dims(all_data_config['action_stats'][key], axis=0)

    def _limit_traj_names(self, traj_names, max_trajectories: int):
        if max_trajectories <= 0 or len(traj_names) <= max_trajectories:
            return traj_names

        seed_bytes = hashlib.sha1(self.dataset_name.encode("utf-8")).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(seed_bytes, "big"))
        keep_indices = np.sort(rng.choice(len(traj_names), size=max_trajectories, replace=False))
        return [traj_names[i] for i in keep_indices]

    def _index_reserved_suffix_len(self) -> int:
        """Minimum trailing trajectory length (in frames) required after ``curr_time``."""
        return self.len_traj_pred

    def _index_cache_suffix(self) -> str:
        return ""

    def _load_index(self, predefined_index) -> None:
        """
        Generates a list of tuples of (obs_traj_name, goal_traj_name, obs_time, goal_time) for each observation in the dataset
        """
        if predefined_index:
            print(f"****** Using a predefined evaluation index... {predefined_index}******")
            with open(predefined_index, "rb") as f:
                loaded_data = pickle.load(f)
                if len(loaded_data) == 3:
                    self.index_to_data, self.goals_index, self.scene_position_center = loaded_data
                else:
                    self.index_to_data, self.goals_index = loaded_data
                    self.scene_position_center = self._compute_scene_position_center()
                return
        else:
            print("****** Evaluating from NON PREDEFINED index... ******")
            index_to_data_path = os.path.join(
                self.data_split_folder,
                f"dataset_dist_{self.min_dist_cat}_to_{self.max_dist_cat}_n{self.context_size}_len_traj_pred_{self.len_traj_pred}{self._index_cache_suffix()}.pkl",
            )
            
            self.index_to_data, self.goals_index, self.scene_position_center = self._build_index()
            with open(index_to_data_path, "wb") as f:
                pickle.dump((self.index_to_data, self.goals_index, self.scene_position_center), f)

    def _build_index(self, use_tqdm: bool = False):
        """
        Build an index consisting of tuples (trajectory name, time, max goal distance)
        """
        samples_index = []
        goals_index = []
        position_min = None
        position_max = None

        for traj_name in tqdm.tqdm(self.traj_names, disable=not use_tqdm, dynamic_ncols=True):
            traj_data = self._get_trajectory(traj_name)
            traj_len = len(traj_data["position"])
            traj_positions = traj_data["position"]
            traj_min = traj_positions.min(axis=0)
            traj_max = traj_positions.max(axis=0)
            position_min = traj_min if position_min is None else np.minimum(position_min, traj_min)
            position_max = traj_max if position_max is None else np.maximum(position_max, traj_max)
            for goal_time in range(0, traj_len):
                goals_index.append((traj_name, goal_time))

            begin_time = self.context_size - 1
            suffix_need = self._index_reserved_suffix_len()
            end_time = traj_len - suffix_need
            for curr_time in range(begin_time, end_time, self.traj_stride):
                max_goal_distance = min(self.max_dist_cat, traj_len - curr_time - 1)
                min_goal_distance = max(self.min_dist_cat, -curr_time)
                samples_index.append((traj_name, curr_time, min_goal_distance, max_goal_distance))

        scene_position_center = ((position_min + position_max) / 2.0).astype(np.float32)
        return samples_index, goals_index, scene_position_center

    def _compute_scene_position_center(self):
        position_min = None
        position_max = None

        for traj_name in self.traj_names:
            traj_positions = self._get_trajectory(traj_name)["position"]
            traj_min = traj_positions.min(axis=0)
            traj_max = traj_positions.max(axis=0)
            position_min = traj_min if position_min is None else np.minimum(position_min, traj_min)
            position_max = traj_max if position_max is None else np.maximum(position_max, traj_max)

        return ((position_min + position_max) / 2.0).astype(np.float32)
  
    # def _get_trajectory(self, trajectory_name):
    #     with open(os.path.join(self.data_folder, trajectory_name, "traj_data.pkl"), "rb") as f:
    #         traj_data = pickle.load(f)
    #     for k,v in traj_data.items():
    #         traj_data[k] = v.astype('float')
    #     return traj_data

    def _get_trajectory(self, trajectory_name):

        with open(os.path.join(self.data_folder, trajectory_name, "traj_data.pkl"), "rb") as f:
            traj_data = pickle.load(f)

        if "habitat" in self.dataset_name:
            if isinstance(traj_data, list):
                traj_data = np.array(traj_data)

            traj_data_new = np.zeros_like(traj_data)
            traj_data_new[:,0] = -traj_data[:,1]
            traj_data_new[:,1] = -traj_data[:,0]
            traj_data_new[:,2] =  traj_data[:,2]

            traj_data={}
            traj_data["position"]=traj_data_new[:,:2]
            traj_data["yaw"]=traj_data_new[:,2]
        else:
            for k,v in traj_data.items():
                traj_data[k] = v.astype('float')

        return traj_data

    def __len__(self) -> int:
        return len(self.index_to_data)

    def _compute_actions(self, traj_data, curr_time, goal_time):
        start_index = curr_time
        end_index = curr_time + self.len_traj_pred + 1
        yaw = traj_data["yaw"][start_index:end_index]
        positions = traj_data["position"][start_index:end_index]
        goal_pos = traj_data["position"][goal_time]
        goal_yaw = traj_data["yaw"][goal_time]

        if len(yaw.shape) == 2:
            yaw = yaw.squeeze(1)

        if yaw.shape != (self.len_traj_pred + 1,):
            raise ValueError("is used?")
            # const_len = self.len_traj_pred + 1 - yaw.shape[0]
            # yaw = np.concatenate([yaw, np.repeat(yaw[-1], const_len)])
            # positions = np.concatenate([positions, np.repeat(positions[-1][None], const_len, axis=0)], axis=0)

        waypoints_pos = to_local_coords(positions, positions[0], yaw[0])
        waypoints_yaw = angle_difference(yaw[0], yaw)
        actions = np.concatenate([waypoints_pos, waypoints_yaw.reshape(-1, 1)], axis=-1)
        # Drop t=0 (identity). Row actions[k] is waypoint (curr_time + k + 1) expressed in the
        # **same** start ego frame (origin at positions[0], x aligned with yaw[0]), i.e. cumulative
        # pose under that origin - not a SE(2) increment expressed in the *previous* waypoint frame.
        actions = actions[1:]
        
        goal_pos = to_local_coords(goal_pos, positions[0], yaw[0])
        goal_yaw = angle_difference(yaw[0], goal_yaw)
        
        if self.normalize:
            actions[:, :2] /= self.data_config["metric_waypoint_spacing"]
            goal_pos[:, :2] /= self.data_config["metric_waypoint_spacing"]
        
        goal_pos = np.concatenate([goal_pos, goal_yaw.reshape(-1, 1)], axis=-1)
        return actions, goal_pos    

class TrainingDataset(BaseDataset):
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str = 'traj_names.txt',
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
        max_trajectories: int = 0,
    ):
        super().__init__(data_folder, data_split_folder, dataset_name, image_size, min_dist_cat, max_dist_cat,
            len_traj_pred, traj_stride, context_size, transform, traj_names, normalize, predefined_index, goals_per_obs, max_trajectories)


    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        try:
            f_curr, curr_time, min_goal_dist, max_goal_dist = self.index_to_data[i]
            goal_offset = np.random.randint(min_goal_dist, max_goal_dist + 1, size=(self.goals_per_obs))
            goal_time = (curr_time + goal_offset).astype('int')
            rel_time = (goal_offset).astype('float')/(128.) # TODO: refactor, currently a fixed const

            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))
            context = [(f_curr, t) for t in context_times] + [(f_curr, t) for t in goal_time]

            obs_image = torch.stack([self.transform(Image.open(get_data_path(self.data_folder, f, t))) for f, t in context])

            # Load other trajectory data
            curr_traj_data = self._get_trajectory(f_curr)

            # Compute actions
            _, goal_pos = self._compute_actions(curr_traj_data, curr_time, goal_time)
            goal_pos[:, :2] = normalize_data(goal_pos[:, :2], self.ACTION_STATS)

            # Absolute world coordinates (x, y, yaw) for goal frames only.
            # Layout: [goals_per_obs, 3].
            abs_positions = curr_traj_data["position"][list(goal_time)].astype(np.float32)  # [goals_per_obs, 2]
            abs_yaws = curr_traj_data["yaw"][list(goal_time)].astype(np.float32)            # [goals_per_obs] or [goals_per_obs, 1]
            if abs_yaws.ndim == 2:
                abs_yaws = abs_yaws.squeeze(1)
            abs_coords = torch.as_tensor(
                np.concatenate([abs_positions, abs_yaws.reshape(-1, 1)], axis=-1),
                dtype=torch.float32,
            )  # [goals_per_obs, 3]
            abs_coords[:, :2] -= torch.as_tensor(self.scene_position_center, dtype=torch.float32)

            # Name of the scene / environment this sample comes from.
            scene_name = self.dataset_name

            return (
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(goal_pos, dtype=torch.float32),
                torch.as_tensor(rel_time, dtype=torch.float32),
                abs_coords,
                scene_name,
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)

class EvalDataset(BaseDataset):
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
        max_trajectories: int = 0,
    ):
        super().__init__(data_folder, data_split_folder, dataset_name, image_size, min_dist_cat, max_dist_cat,
            len_traj_pred, traj_stride, context_size, transform, traj_names, normalize, predefined_index, goals_per_obs, max_trajectories)
  
    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        try:
            f_curr, curr_time, _, _ = self.index_to_data[i]
            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))
            pred_times = list(range(curr_time + 1, curr_time + self.len_traj_pred + 1))
            
            context = [(f_curr, t) for t in context_times]
            pred = [(f_curr, t) for t in pred_times]

            obs_image = torch.stack([self.transform(Image.open(get_data_path(self.data_folder, f, t))) for f, t in context])
            pred_image = torch.stack([self.transform(Image.open(get_data_path(self.data_folder, f, t))) for f, t in pred])

            curr_traj_data = self._get_trajectory(f_curr)

            # Compute actions
            actions, _ = self._compute_actions(curr_traj_data, curr_time, np.array([curr_time+1])) # last argument is dummy goal
            actions[:, :2] = normalize_data(actions[:, :2], self.ACTION_STATS)
            delta = get_delta_np(actions)

            return (
                torch.tensor([i], dtype=torch.float32), # for logging purposes
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(pred_image, dtype=torch.float32),
                torch.as_tensor(delta, dtype=torch.float32),
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)
        
class TrajectoryEvalDataset(BaseDataset):
    """Planning/eval loader with a fixed goal offset from ``curr_time``.

    The last context frame is at ``curr_time``. The goal image is at
    ``curr_time + goal_horizon`` (default: same as ``len_traj_pred``, or set via config).
    GT ``actions`` from ``_compute_actions`` always have length ``len_traj_pred``.
    """

    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int,
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
        max_trajectories: int = 0,
        goal_horizon: Optional[int] = None,
    ):
        self.goal_horizon = int(goal_horizon) if goal_horizon is not None else int(len_traj_pred)
        super().__init__(
            data_folder,
            data_split_folder,
            dataset_name,
            image_size,
            min_dist_cat,
            max_dist_cat,
            len_traj_pred,
            traj_stride,
            context_size,
            transform,
            traj_names,
            normalize,
            predefined_index,
            goals_per_obs,
            max_trajectories,
        )

    def _index_reserved_suffix_len(self) -> int:
        return max(self.len_traj_pred, self.goal_horizon)

    def _index_cache_suffix(self) -> str:
        return f"_gh{self.goal_horizon}"

    def _sample_goal(self, trajectory_name, curr_time, min_goal_dist, max_goal_dist):
        """
        Fixed goal on the same trajectory: ``curr_time + goal_horizon``.

        ``min_goal_dist`` / ``max_goal_dist`` from the index are ignored.
        """
        del min_goal_dist, max_goal_dist
        goal_time = curr_time + int(self.goal_horizon)
        return trajectory_name, goal_time, False

    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        try:
            f_curr, curr_time, min_goal_dist, max_goal_dist = self.index_to_data[i]
            f_goal, goal_time, _ = self._sample_goal(f_curr, curr_time, min_goal_dist, max_goal_dist)

            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))           
            context = [(f_curr, t) for t in context_times]

            obs_image = torch.stack([self.transform(Image.open(get_data_path(self.data_folder, f, t))) for f, t in context])
            goal_image = self.transform(Image.open(get_data_path(self.data_folder, f_goal, goal_time))).unsqueeze(0)
            curr_traj_data = self._get_trajectory(f_curr)

            actions, goal_pos = self._compute_actions(curr_traj_data, curr_time, np.array([goal_time]))

            return (
                torch.tensor([i], dtype=torch.float32), # for logging purposes
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(goal_image, dtype=torch.float32),
                torch.as_tensor(actions, dtype=torch.float32),
                torch.as_tensor(goal_pos, dtype=torch.float32),
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)
