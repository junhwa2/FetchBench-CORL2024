# Run only specific task indices of a scene (new file — eval.py untouched).
# Mirrors eval.py exactly, but iterates `+task_ids=[...]` instead of
# range(scene.num_tasks). Example:
#   python isaacgymenvs/eval_tasks.py task=FetchMeshCuroboGORun \
#       scene=benchmark_eval_v1.3/RigidObjCellShelfDesk_0 "+task_ids=[36]"
# Omitting +task_ids falls back to the full range, i.e. eval.py behavior.

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

import os
from datetime import datetime

import isaacgym  # noqa: F401  (must precede torch-importing modules)
import isaacgymenvs
from isaacgymenvs.utils.reformat import omegaconf_to_dict
from isaacgymenvs.utils.utils import set_np_formatting, set_seed

from isaacgymenvs.eval import log_videos, log_results


@hydra.main(version_base="1.1", config_name="config", config_path="./config")
def launch_eval_hydra(cfg: DictConfig):
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    cfg_dict = omegaconf_to_dict(cfg)  # noqa: F841  (parity with eval.py)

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

    set_np_formatting()
    global_rank = int(os.getenv("RANK", "0"))
    cfg.seed = set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic, rank=global_rank)

    cfg.task.task.scene_config_path = cfg.scene.scene_list
    cfg.task.experiment_name = experiment_name
    with open_dict(cfg.task):          # task cfg is struct-locked; runs_root is a new key
        cfg.task.runs_root = runs_dir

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

    task_ids = cfg.get('task_ids', None)
    ids = ([int(i) for i in task_ids] if task_ids is not None
           else list(range(cfg.scene.num_tasks)))
    print(f"[eval_tasks] running task ids: {ids}")

    results = []
    for i in ids:
        vec_env.reset_task(i)
        rgb, log = vec_env.solve()
        res = vec_env.eval()

        res['extra'] = log
        results.append(res)

        log_videos(os.path.join(videos_dir, experiment_name), i, rgb, fps=24)

    log_results(experiment_dir, results)

    vec_env.exit()
    exit()


if __name__ == "__main__":
    launch_eval_hydra()
