"""
Expand habitat_from_list / habitat_eval_from_list in config into full datasets / eval_datasets.
Keeps YAML short: one block instead of 80 or 9 repeated entries.
"""
import os


def _load_scene_list(scenes_file: str):
    """Return list of scene IDs (one per line), stripped, non-empty."""
    path = os.path.abspath(scenes_file)
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _expand_habitat_datasets(opts: dict, scene_ids: list, mode: str):
    """
    opts: data_root, data_splits_root, goals_per_obs,
    max_trajectories_per_scene, max_samples_per_scene.
    scene_ids: list of scene IDs (from train_scenes.txt or test_scenes.txt).
    mode: "train" -> each gets train+test paths; "eval" -> each gets test path only.
    """
    data_root = os.path.abspath(opts["data_root"])
    data_splits_root = os.path.abspath(opts["data_splits_root"])
    goals_per_obs = int(opts.get("goals_per_obs", 4))
    max_trajectories_per_scene = int(opts.get("max_trajectories_per_scene", 0))
    max_samples_per_scene = int(opts.get("max_samples_per_scene", 0))
    out = {}
    for scene_id in scene_ids:
        name = f"habitat-{scene_id}"
        entry = {
            "data_folder": os.path.join(data_root, scene_id),
            "goals_per_obs": goals_per_obs,
            "max_trajectories": max_trajectories_per_scene,
            "max_samples": max_samples_per_scene,
        }
        if mode == "train":
            entry["train"] = os.path.join(data_splits_root, name, "train") + "/"
            entry["test"] = os.path.join(data_splits_root, name, "test") + "/"
        else:
            entry["test"] = os.path.join(data_splits_root, name, "test") + "/"
        out[name] = entry
    return out


def expand_habitat_list_config(config: dict) -> None:
    """
    In-place: if config has habitat_from_list, set config["datasets"] from train_scenes_file (one scene ID per line).
    If config has habitat_eval_from_list, merge into config["eval_datasets"] from test_scenes_file.
    """
    base = os.getcwd()
    if "habitat_from_list" in config:
        opts = config["habitat_from_list"]
        train_file = opts["train_scenes_file"]
        if not os.path.isabs(train_file):
            train_file = os.path.join(base, train_file)
        scene_ids = _load_scene_list(train_file)
        config["datasets"] = _expand_habitat_datasets(opts, scene_ids, "train")
        del config["habitat_from_list"]
    if "habitat_eval_from_list" in config:
        opts = config["habitat_eval_from_list"]
        test_file = opts["test_scenes_file"]
        if not os.path.isabs(test_file):
            test_file = os.path.join(base, test_file)
        scene_ids = _load_scene_list(test_file)
        habitat_eval = _expand_habitat_datasets(opts, scene_ids, "eval")
        existing = config.get("eval_datasets") or {}
        config["eval_datasets"] = {**existing, **habitat_eval}
        del config["habitat_eval_from_list"]
