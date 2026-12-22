import argparse
import ast
import copy
import logging
import os
import time

import easydict
import jinja2
import torch
import yaml
from jinja2 import meta
from torch import distributed as dist

from ultra import datasets

logger = logging.getLogger(__file__)


def detect_variables(cfg_file):
    with open(cfg_file) as fin:
        raw = fin.read()
    env = jinja2.Environment()
    tree = env.parse(raw)
    vars = meta.find_undeclared_variables(tree)
    return vars


def load_config(cfg_file, context=None):
    with open(cfg_file) as fin:
        raw = fin.read()
    template = jinja2.Template(raw)
    instance = template.render(context)
    cfg = yaml.safe_load(instance)
    cfg = easydict.EasyDict(cfg)
    return cfg


def literal_eval(string):
    try:
        return ast.literal_eval(string)
    except (ValueError, SyntaxError):
        return string


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", help="yaml configuration file", required=True)
    parser.add_argument(
        "-s", "--seed", help="random seed for PyTorch", type=int, default=1024
    )

    args, unparsed = parser.parse_known_args()
    # get dynamic arguments defined in the config file
    vars = detect_variables(args.config)
    parser = argparse.ArgumentParser()
    for var in vars:
        parser.add_argument("--%s" % var, required=True)
    vars = parser.parse_known_args(unparsed)[0]
    vars = {k: literal_eval(v) for k, v in vars._get_kwargs()}

    return args, vars


def get_root_logger(file=True):
    format = "%(asctime)-10s %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(format=format, datefmt=datefmt)
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)

    if file:
        handler = logging.FileHandler("log.txt")
        format = logging.Formatter(format, datefmt)
        handler.setFormatter(format)
        logger.addHandler(handler)

    return logger


def get_rank():
    if dist.is_initialized():
        return dist.get_rank()
    if os.getenv("RANK") is not None:
        return int(os.getenv("RANK", "0"))
    return 0


def get_world_size():
    if dist.is_initialized():
        return dist.get_world_size()
    if os.getenv("WORLD_SIZE") is not None:
        return int(os.getenv("WORLD_SIZE", "0"))
    return 1


def synchronize():
    if get_world_size() > 1:
        dist.barrier()


def get_device(cfg):
    if cfg.train.gpus and cfg.train.gpus != "None":
        print(cfg.train.gpus)
        # Use LOCAL_RANK if available; fall back to RANK or 0
        local_rank = int(os.getenv("LOCAL_RANK", os.getenv("RANK", 0)))
        device = torch.device(cfg.train.gpus[local_rank])
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def create_working_directory(cfg):
    # Job-specific lock file name: concurrent jobs sharing this CWD (e.g. NFS)
    # must not race on the same fixed filename.
    job_id = os.getenv("SLURM_JOB_ID", str(os.getpid()))
    file_name = f"working_dir.tmp.{job_id}"
    world_size = get_world_size()

    # Set device BEFORE init_process_group
    if torch.cuda.is_available():
        # Prefer LOCAL_RANK if present
        local_rank = int(os.getenv("LOCAL_RANK", os.getenv("RANK", 0)))
        # Map through user-configured GPU list if provided
        if cfg.train.gpus is not None:
            gpu_list = cfg.train.gpus
            # If user passed [0,1,2,3], map local_rank to that list
            device_index = (
                gpu_list[local_rank]
                if isinstance(gpu_list, (list, tuple))
                else local_rank
            )
        else:
            device_index = local_rank
        torch.cuda.set_device(device_index)

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", init_method="env://")

    # Allow an explicit, stable working directory via env var so that a job
    # restarted after spot preemption reuses the same directory (and therefore
    # its saved epoch checkpoints) instead of timestamping a fresh one.
    override = os.getenv("ULTRA_WORKING_DIR")
    if override:
        working_dir = os.path.expanduser(override)
    else:
        working_dir = os.path.join(
            os.path.expanduser(cfg.output_dir),
            cfg.model["class"],
            cfg.dataset["name"],
            time.strftime("%Y-%m-%d-%H-%M-%S"),
        )

    # synchronize working directory
    if get_rank() == 0:
        with open(file_name, "w") as fout:
            fout.write(working_dir)
        os.makedirs(working_dir, exist_ok=True)
    synchronize()
    if get_rank() != 0:
        with open(file_name) as fin:
            working_dir = fin.read()
    synchronize()
    if get_rank() == 0:
        os.remove(file_name)

    os.chdir(working_dir)
    return working_dir


def build_dataset(cfg):
    data_config = copy.deepcopy(cfg.dataset)
    cls = data_config.pop("class")

    ds_cls = getattr(datasets, cls)
    dataset = ds_cls(**data_config)

    if get_rank() == 0:
        logger.warning(
            "%s dataset"
            % (cls if "version" not in cfg.dataset else f"{cls}({cfg.dataset.version})")
        )
        if cls != "JointDataset":
            logger.warning(
                "#train: %d, #valid: %d, #test: %d"
                % (
                    dataset[0].target_edge_index.shape[1],
                    dataset[1].target_edge_index.shape[1],
                    dataset[2].target_edge_index.shape[1],
                )
            )
        else:
            logger.warning(
                "#train: %d, #valid: %d, #test: %d"
                % (
                    sum(d.target_edge_index.shape[1] for d in dataset._data[0]),
                    sum(d.target_edge_index.shape[1] for d in dataset._data[1]),
                    sum(d.target_edge_index.shape[1] for d in dataset._data[2]),
                )
            )

    return dataset
