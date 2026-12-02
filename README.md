# DS-NWM

PyTorch implementation for *Decoupling Spatial Memory in Navigation World Models* (AAAI-27). This release covers Habitat data collection, the flow-matching CDiT baseline, adversarial position and scene supervision, and direct and autoregressive visual prediction.

The paper also evaluates DS-NWM-Mem and CEM image-goal navigation. Their implementations, trained weights, and original scene lists are outside this release.

## Setup

```bash
mamba create -n ds-nwm python=3.10
mamba activate ds-nwm
pip install torch torchvision torchaudio
pip install torch-fidelity decord einops evo transformers diffusers tqdm timm dreamsim torcheval lpips pyyaml pillow
```

Run the commands from the repository root. Training and inference use a CUDA GPU. Install a CUDA-compatible PyTorch build and a matching torchvision build.

## Habitat Data Collection

Collect trajectories for multiple MP3D scenes. The scenes are collected in the same way; the train/test scene assignment is controlled later by the scene-list files. Download the MP3D dataset from the [Matterport3D project page](https://niessner.github.io/Matterport/).

```bash
MP3D_ROOT="/path/to/mp3d"
HABITAT_DATA_ROOT="/path/to/collected-trajectories"
SCENES="<scene_1> <scene_2> ... <scene_n>"

for scene in $SCENES; do
  python collect_habitat_dataset.py \
    --scene "$scene" \
    --data-root "$MP3D_ROOT" \
    --output-dir "$HABITAT_DATA_ROOT/$scene" \
    --num-traj 200 \
    --image-h 224 \
    --image-w 224 \
    --gpu-ids 0
done
```

The collector requires Habitat-Sim and OpenCV in addition to the training dependencies.

## Creating Train/Test Splits

Create an 80/20 trajectory split for each collected scene:

```bash
HABITAT_DATA_ROOT="/path/to/collected-trajectories"
SCENES="<scene_1> <scene_2> ... <scene_n>"

for scene in $SCENES; do
  python data_split.py \
    --data-dir "$HABITAT_DATA_ROOT/$scene" \
    --dataset-name "habitat-$scene" \
    --split 0.8 \
    --data-splits-dir data_splits
done
```

For the scene-level experiment, place the training scene IDs in `config/habitat_train_scenes.txt` and place the held-out scene IDs in `config/habitat_test_scenes.txt`. Training will use the train split of the listed training scenes, and evaluation will use the test split of the held-out scenes. Replace the placeholders with one scene ID per line.

`data_split.py` clears any existing files under the target split directories before writing the new split.

## Training

Set both `data_root` entries in `config/ds_nwm.yaml` to the collected trajectory root and `vae_path` to a compatible Diffusers AutoencoderKL tokenizer. The supplied CDiT-B/2 configuration uses a maximum of 400,000 steps, a quadratic GRL ramp after the first 50% of training, and a maximum coefficient of 0.1. These defaults follow the paper description.

DS-NWM on the training scenes listed in `config/habitat_train_scenes.txt`:

```bash
torchrun --nproc-per-node=1 train.py \
  --config config/ds_nwm.yaml \
  --ckpt-every 2000 \
  --eval-every 10000 \
  --bfloat16 1
```

For the matched flow-matching baseline, copy the configured YAML to `config/nwm_baseline.yaml`, set `use_grl: false` and `run_name: nwm_baseline`, and run the same command with that config. Each run saves its checkpoints in `logs/<run_name>/checkpoints/`.

## Evaluation

Choose a scene ID from your test list. Export the ground truth and model predictions for 1, 2, and 4 seconds, then compare the matching directories.

```bash
SCENE_ID="replace-with-a-test-scene-id"
DATASET="habitat-$SCENE_ID"
python isolated_nwm_infer.py --exp config/ds_nwm.yaml --datasets "$DATASET" --ckp latest --eval_type time --num_sec_eval 3 --output_dir eval_out --gt 1
python isolated_nwm_infer.py --exp config/ds_nwm.yaml --datasets "$DATASET" --ckp latest --eval_type time --num_sec_eval 3 --output_dir eval_out
python isolated_nwm_eval.py --datasets "$DATASET" --gt_dir eval_out/gt --exp_dir eval_out/ds_nwm --eval_types time --num_sec_eval 3
```

For 1 FPS rollouts, change the inference and scoring modes from `time` to `rollout` and pass `--rollout_fps_values 1` to all three commands. The evaluator computes FID, LPIPS, DreamSim and a DINO distance. Its DINO implementation uses pooled ViT-S/16 DINO features; the paper describes a patchwise DINOv2 metric. These DINO scores use different definitions.

## Attribution and license

This implementation adapts [Navigation World Models](https://github.com/facebookresearch/nwm) by Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell and Yann LeCun. DS-NWM adds flow-matching training, adversarial position and scene probes, and Habitat data collection and evaluation support. The code is distributed under [CC BY-NC 4.0](LICENSE), which permits attributed, noncommercial reuse. Matterport3D data and separately obtained model weights have their own terms.
