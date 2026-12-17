# python isaacgymenvs/eval.py task=FetchMeshCurobo scene=benchmark_eval/RigidObjDesk_0
# python isaacgymenvs/eval.py task=FetchMeshCuroboPtdCGNBeta scene=benchmark_eval/RigidObjDesk_0

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

import logging
import os
from datetime import datetime

import isaacgym
import gym
from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict
from isaacgymenvs.utils.utils import set_np_formatting, set_seed

import isaacgymenvs
import imageio.v3 as iio
import numpy as np

from isaacgymenvs.utils.hj_utils import npy_to_csv


def log_videos(path, idx, videos, fps=10):
    # solve() can legitimately return an empty list (e.g. early-return paths
    # in some tasks, or stubs without grasp/motion execution wired up). np.stack
    # would crash on []; skip the write with a notice instead.
    if not videos:
        print(f"[log_videos] no frames for task {idx} at {path}/log_{idx}.mp4 — skipped")
        return
    if not os.path.exists(f'{path}'):
        os.makedirs(f'{path}')

    iio.imwrite(f'{path}/log_{idx}.mp4', np.stack(videos, axis=0), fps=fps)

def log_first_frame(path, idx, videos):
    if not os.path.exists(f'{path}'):
        os.makedirs(f'{path}')

    first_frame = np.asarray(videos[0])
    iio.imwrite(f"{path}/log_{idx}.png", first_frame)

def log_results(path, results):
    count, success = 0, 0

    # Accept whatever keys each task's eval() returns (planner-aware tasks
    # add extra fields like `planner_*`). defaultdict avoids KeyError.
    from collections import defaultdict
    log = defaultdict(list)

    for i, res in enumerate(results):
        count += np.product(*np.array(res['success']).shape)
        success += np.array(res['success']).astype(np.float32).sum()

        for k, v in res.items():
            log[k].append(v)
    log = dict(log)

    print("Success Rate: ", success / count)

    np.save(f'{path}/result.npy', log)
    
    #### Added by HJ
    npy_to_csv(f'{path}/result.npy', f'{path}/result.csv')

@hydra.main(version_base="1.1", config_name="config", config_path="./config")
def launch_eval_hydra(cfg: DictConfig):
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    cfg_dict = omegaconf_to_dict(cfg)
    # print_dict(cfg_dict)

    experiment_name = f'{cfg.scene.name}_{cfg.task.name}_{cfg.task.prefix}_{time_str}'
    # result_dir='' keeps the legacy ./runs ./videos layout; otherwise
    # <result_dir>/runs/<exp> and <result_dir>/videos/<exp> (task gets runs_root)
    result_dir = str(cfg.get('result_dir', '') or '') or '.'
    runs_dir = os.path.join(result_dir, 'runs')
    videos_dir = os.path.join(result_dir, 'videos')
    experiment_dir = os.path.join(runs_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    with open(os.path.join(experiment_dir, 'config.yaml'), 'w') as f:
        f.write(OmegaConf.to_yaml(cfg))

    # set numpy formatting for printing only
    set_np_formatting()

    # global rank of the GPU
    global_rank = int(os.getenv("RANK", "0"))

    # sets seed. if seed is -1 will pick a random one
    cfg.seed = set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic, rank=global_rank)

    # Load Eval Env Set
    cfg.task.task.scene_config_path = cfg.scene.scene_list
    cfg.task.experiment_name = experiment_name
    with open_dict(cfg.task):          # task cfg is struct-locked; runs_root is a new key
        cfg.task.runs_root = runs_dir

    # Create Vectorized Env
    vec_env = isaacgymenvs.make(
            cfg.seed,
            cfg.task_name,
            cfg.task.env.numEnvs,
            cfg.sim_device,
            cfg.rl_device,
            cfg.graphics_device_id,
            cfg.headless,
            cfg.multi_gpu,
            cfg.capture_video,
            cfg.force_render,
            cfg
    )

    if cfg.task.name.startswith('FetchPtdOptimus'):
        from isaacgymenvs.tasks.fetch.utils.optimus_utils import load_optimus_algo
        algo = load_optimus_algo(cfg["task"])
        vec_env.update_algo(algo)
    if cfg.task.name.startswith('FetchPtdImit'):
        from isaacgymenvs.tasks.fetch.utils.imit_utils import load_imitation_algo
        algo = load_imitation_algo(cfg["task"]["solution"]["ckpt_path"])
        vec_env.update_algo(algo)

    # Eval Env
    results, logs = [], []
    for i in range(cfg.scene.num_tasks):
        vec_env.reset_task(i)
        # input("solve?")
        rgb, log = vec_env.solve()
        res = vec_env.eval()

        res['extra'] = log
        results.append(res)

        log_videos(os.path.join(videos_dir, experiment_name), i, rgb, fps=24)
        # log_first_frame(f'./scene_images/{experiment_name}', i, rgb)

    # Log Results
    log_results(experiment_dir, results)

    vec_env.exit()
    exit()


if __name__ == "__main__":
    launch_eval_hydra()
