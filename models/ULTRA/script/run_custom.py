import math
import os
import pprint
import sys
from itertools import islice

import torch
from torch import distributed as dist
from torch import nn, optim
from torch.amp import GradScaler
from torch.nn import functional as F
from torch.utils import data as torch_data
from torch_geometric.data import Data

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import pickle

from ultra import tasks, util
from ultra.models import Ultra

separator = ">" * 30
line = "-" * 30


def deep_getsizeof(obj, seen=None):
    # seen checks for objects referenced in multiple places to avoid double counting
    if seen is None:
        seen = set()

    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    size = 0
    if isinstance(obj, torch.Tensor):
        # start with the shallow size of the tensor object.
        size += sys.getsizeof(obj)

        if obj.is_sparse:  # sparse tensor
            idxs = obj._indices()
            vals = obj._values()
            size += deep_getsizeof(idxs, seen)
            size += deep_getsizeof(vals, seen)

        else:  # dense tensor
            size += obj.nelement() * obj.element_size()
        return size

    # For lists and tuples, include the size of each element.
    if isinstance(obj, (list, tuple)):
        size += sys.getsizeof(obj)
        for item in obj:
            size += deep_getsizeof(item, seen)
        return size

    # base case return size of item if not one of the container objects you mentioned
    return sys.getsizeof(obj)


def train_and_validate(
    cfg,
    model,
    train_data,
    valid_data,
    device,
    logger,
    filtered_data=None,
    batch_per_epoch=None,
):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()
    print(f"{world_size=}, {rank=}")

    scaler = GradScaler("cuda", enabled=True)

    train_triplets = torch.cat(
        [train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0)]
    ).t()
    print("train_triplets", train_triplets.shape, deep_getsizeof(train_triplets))

    sampler = torch_data.DistributedSampler(
        train_triplets, world_size, rank, shuffle=True
    )
    train_loader = torch_data.DataLoader(
        train_triplets, cfg.train.batch_size, sampler=sampler
    )

    batch_per_epoch = batch_per_epoch or len(train_loader)

    cls = cfg.optimizer.pop("class")
    optimizer = getattr(optim, cls)(model.parameters(), **cfg.optimizer)
    num_params = sum(p.numel() for p in model.parameters())
    logger.warning(line)
    logger.warning(f"Number of parameters: {num_params}")

    # Resume from the latest epoch checkpoint in the working directory (cwd),
    # if any exist. This makes the job restartable after spot preemption: a
    # requeued job reuses the same working dir (see ULTRA_WORKING_DIR) and
    # continues from the last completed epoch instead of restarting at 0.
    import glob
    import re

    start_epoch = 0
    ckpt_files = glob.glob("model_epoch_*.pth")
    if ckpt_files:

        def _epoch_of(path):
            match = re.search(r"model_epoch_(\d+)\.pth", path)
            return int(match.group(1)) if match else -1

        latest = max(ckpt_files, key=_epoch_of)
        start_epoch = _epoch_of(latest)
        if rank == 0:
            logger.warning(line)
            logger.warning(
                "Resuming from checkpoint %s at epoch %d" % (latest, start_epoch)
            )
        state = torch.load(latest, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(
            model, device_ids=[device], bucket_cap_mb=25
        )
    else:
        parallel_model = model

    step = 1  # math.ceil(cfg.train.num_epoch / 10)
    best_result = float("-inf")
    best_epoch = start_epoch

    batch_id = 0
    for i in range(start_epoch, cfg.train.num_epoch, step):
        parallel_model.train()
        for epoch in range(i, min(cfg.train.num_epoch, i + step)):
            if util.get_rank() == 0:
                logger.warning(separator)
                logger.warning("Epoch %d begin" % epoch)

            losses = []
            sampler.set_epoch(epoch)
            for batch in islice(train_loader, batch_per_epoch):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    batch = tasks.negative_sampling(
                        train_data,
                        batch,
                        cfg.task.num_negative,
                        strict=cfg.task.strict_negative,
                    )
                    pred = parallel_model(train_data, batch)
                    target = torch.zeros_like(pred)
                    target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(
                    pred, target, reduction="none"
                )

                neg_weight = torch.ones_like(pred)
                if cfg.task.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(
                            pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1
                        )
                else:
                    neg_weight[:, 1:] = 1 / cfg.task.num_negative
                loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                loss = loss.mean()

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if util.get_rank() == 0 and batch_id % cfg.train.log_interval == 0:
                    logger.warning(separator)
                    logger.warning("binary cross entropy: %g" % loss.detach())
                losses.append(loss.item())
                batch_id += 1

            if util.get_rank() == 0:
                avg_loss = sum(losses) / len(losses)
                logger.warning(separator)
                logger.warning("Epoch %d end" % epoch)
                logger.warning(line)
                logger.warning("average binary cross entropy: %g" % avg_loss)

        epoch = min(cfg.train.num_epoch, i + step)
        if rank == 0:
            logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            torch.save(state, "model_epoch_%d.pth" % epoch)
        util.synchronize()

        if rank == 0:
            logger.warning(separator)
            logger.warning("Evaluate on valid")
        result = test(
            cfg,
            model,
            valid_data,
            filtered_data=filtered_data,
            device=device,
            logger=logger,
        )
        if result > best_result:
            best_result = result
            best_epoch = epoch

    if rank == 0:
        logger.warning("Load checkpoint from model_epoch_%d.pth" % best_epoch)
    state = torch.load("model_epoch_%d.pth" % best_epoch, map_location=device)
    model.load_state_dict(state["model"])
    util.synchronize()


@torch.no_grad()
def test(
    cfg,
    model,
    test_data,
    device,
    logger,
    filtered_data=None,
    return_metrics=False,
    max_batches=100,
):
    world_size = util.get_world_size()
    rank = util.get_rank()

    test_triplets = torch.cat(
        [test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]
    ).t()
    if max_batches is not None:
        test_triplets = test_triplets[:max_batches,]
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank)
    test_loader = torch_data.DataLoader(
        test_triplets, cfg.train.batch_size, sampler=sampler
    )

    if rank == 0:
        with open("test_triplets_ultra.pkl", "wb") as f:
            pickle.dump(test_triplets.cpu(), f)

    from tqdm import tqdm

    model.eval()
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = (
        [],
        [],
    )  # for explicit tail-only evaluation needed for 5 datasets
    batches_temp = []
    h_top_prob, t_top_prob = [], []
    h_top_index, t_top_index = [], []
    for batch in tqdm(test_loader, total=len(test_loader), desc="Evaluating batches"):
        t_batch, h_batch = tasks.all_negative(test_data, batch)
        t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)

        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
        h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        num_t_negative = t_mask.sum(dim=-1)
        num_h_negative = h_mask.sum(dim=-1)

        # t_top_p, t_top = torch.sort(softmax(t_pred, dim=1), dim=1, descending=True)
        t_top_p, t_top = torch.sort(t_pred, dim=1, descending=True)
        t_top_p, t_top = t_top_p[:, :20], t_top[:, :20]
        # h_top_p, h_top = torch.sort(softmax(h_pred, dim=1), dim=1, descending=True)
        h_top_p, h_top = torch.sort(h_pred, dim=1, descending=True)
        h_top_p, h_top = h_top_p[:, :20], h_top[:, :20]

        batches_temp += [batch]

        t_top_prob += [t_top_p]
        h_top_prob += [h_top_p]
        t_top_index += [t_top]
        h_top_index += [h_top]

        rankings += [t_ranking, h_ranking]
        num_negatives += [num_t_negative, num_h_negative]

        tail_rankings += [t_ranking]
        num_tail_negs += [num_t_negative]

    ######### NO MASK TESTIN
    # with open("t_pred.pkl", "wb") as f:
    #     pickle.dump(t_pred.cpu(), f)
    # with open("h_pred.pkl", "wb") as f:
    #     pickle.dump(h_pred.cpu(), f)
    # with open("pos_t_index.pkl", "wb") as f:
    #     pickle.dump(pos_t_index.cpu(), f)
    # with open("pos_h_index.pkl", "wb") as f:
    #     pickle.dump(pos_h_index.cpu(), f)
    # with open("t_mask.pkl", "wb") as f:
    #     pickle.dump(t_mask.cpu(), f)
    # with open("h_mask.pkl", "wb") as f:
    #     pickle.dump(h_mask.cpu(), f)
    # with open("t_batch.pkl", "wb") as f:
    #     pickle.dump(t_batch.cpu(), f)
    # with open("h_batch.pkl", "wb") as f:
    #     pickle.dump(h_batch.cpu(), f)

    batches = torch.cat(batches_temp)
    t_top_probs = torch.cat(t_top_prob)
    h_top_probs = torch.cat(h_top_prob)
    t_top_indices = torch.cat(t_top_index)
    h_top_indices = torch.cat(h_top_index)
    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    if rank == 0:
        with open("test_ranking.pkl", "wb") as f:
            pickle.dump(ranking.cpu(), f)
        with open("num_negatives.pkl", "wb") as f:
            pickle.dump(num_negative.cpu(), f)

        with open("batches.pkl", "wb") as f:
            pickle.dump(batches.cpu(), f)
        with open("t_top_indices.pkl", "wb") as f:
            pickle.dump(t_top_indices.cpu(), f)
        with open("h_top_indices.pkl", "wb") as f:
            pickle.dump(h_top_indices.cpu(), f)
        with open("t_top_probs.pkl", "wb") as f:
            pickle.dump(t_top_probs.cpu(), f)
        with open("h_top_probs.pkl", "wb") as f:
            pickle.dump(h_top_probs.cpu(), f)

    # ugly repetitive code for tail-only ranks processing
    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    # obtaining all ranks
    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank] : cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank] : cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank] : cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank] : cum_size_t[rank]] = (
        num_tail_neg
    )
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    metrics = {}
    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking
                _num_neg = all_num_negative
                _metric_name = metric

            if _metric_name == "mr":
                score = _ranking.float().mean()
            elif _metric_name == "mrr":
                score = (1 / _ranking.float()).mean()
            elif _metric_name.startswith("hits@"):
                values = _metric_name[5:].split("_")
                threshold = int(values[0])
                if len(values) > 1:
                    num_sample = int(values[1])
                    # unbiased estimation
                    fp_rate = (_ranking - 1).float() / _num_neg
                    score = 0
                    for i in range(threshold):
                        # choose i false positive from num_sample - 1 negatives
                        num_comb = (
                            math.factorial(num_sample - 1)
                            / math.factorial(i)
                            / math.factorial(num_sample - i - 1)
                        )
                        score += (
                            num_comb
                            * (fp_rate**i)
                            * ((1 - fp_rate) ** (num_sample - i - 1))
                        )
                    score = score.mean()
                else:
                    score = (_ranking <= threshold).float().mean()
            logger.warning(f"{metric}: {score:g}")
            metrics[metric] = score
    mrr = (1 / all_ranking.float()).mean()

    return mrr if not return_metrics else metrics


if __name__ == "__main__":
    args, vars = util.parse_args()
    cfg = util.load_config(args.config, context=vars)
    working_dir = util.create_working_directory(cfg)

    print(f"Outputting in {working_dir=}")
    torch.manual_seed(args.seed + util.get_rank())

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))

    task_name = cfg.task["name"]
    if cfg.dataset.get("custom") is True:
        with open(f"{cfg.dataset.root}/{cfg.dataset.name}.pkl", "rb") as f:
            import pickle

            dataset = pickle.load(f)
    else:
        dataset = util.build_dataset(cfg)

    device = util.get_device(cfg)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_data, valid_data, test_data = dataset[0], dataset[1], dataset[2]
    train_data = train_data.to(device)
    valid_data = valid_data.to(device)
    test_data = test_data.to(device)

    model = Ultra(
        rel_model_cfg=cfg.model.relation_model,
        entity_model_cfg=cfg.model.entity_model,
    )

    if "checkpoint" in cfg and cfg.checkpoint is not None:
        state = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])

    # model = pyg.compile(model, dynamic=True)
    model = model.to(device)

    if task_name == "InductiveInference":
        # filtering for inductive datasets
        # Grail, MTDEA, HM datasets have validation sets based off the training graph
        # ILPC, Ingram have validation sets from the inference graph
        # filtering dataset should contain all true edges (base graph + (valid) + test)
        if "ILPC" in cfg.dataset["class"] or "Ingram" in cfg.dataset["class"]:
            # add inference, valid, test as the validation and test filtering graphs
            full_inference_edges = torch.cat(
                [
                    valid_data.edge_index,
                    valid_data.target_edge_index,
                    test_data.target_edge_index,
                ],
                dim=1,
            )
            full_inference_etypes = torch.cat(
                [
                    valid_data.edge_type,
                    valid_data.target_edge_type,
                    test_data.target_edge_type,
                ]
            )
            test_filtered_data = Data(
                edge_index=full_inference_edges,
                edge_type=full_inference_etypes,
                num_nodes=test_data.num_nodes,
            )
            val_filtered_data = test_filtered_data
        else:
            # test filtering graph: inference edges + test edges
            full_inference_edges = torch.cat(
                [test_data.edge_index, test_data.target_edge_index], dim=1
            )
            full_inference_etypes = torch.cat(
                [test_data.edge_type, test_data.target_edge_type]
            )
            test_filtered_data = Data(
                edge_index=full_inference_edges,
                edge_type=full_inference_etypes,
                num_nodes=test_data.num_nodes,
            )

            # validation filtering graph: train edges + validation edges
            val_filtered_data = Data(
                edge_index=torch.cat(
                    [train_data.edge_index, valid_data.target_edge_index], dim=1
                ),
                edge_type=torch.cat(
                    [train_data.edge_type, valid_data.target_edge_type]
                ),
                num_nodes=valid_data.num_nodes,  # ensure same width as model logits
            )
    else:
        # for transductive setting, use the whole graph for filtered ranking
        filtered_data = Data(
            edge_index=dataset._data.target_edge_index,
            edge_type=dataset._data.target_edge_type,
            num_nodes=dataset[0].num_nodes,
        )
        val_filtered_data = test_filtered_data = filtered_data

    val_filtered_data = val_filtered_data.to(device)
    test_filtered_data = test_filtered_data.to(device)

    train_and_validate(
        cfg,
        model,
        train_data,
        valid_data,
        filtered_data=val_filtered_data,
        device=device,
        batch_per_epoch=cfg.train.batch_per_epoch,
        logger=logger,
    )
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on valid")

    if valid_data["target_edge_index"].shape[1] != 0:
        test(
            cfg,
            model,
            valid_data,
            filtered_data=val_filtered_data,
            device=device,
            logger=logger,
        )

    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on test")
    test(
        cfg,
        model,
        test_data,
        filtered_data=test_filtered_data,
        device=device,
        logger=logger,
    )
