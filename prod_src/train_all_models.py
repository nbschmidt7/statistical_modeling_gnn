import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from dataset import StaticGraphBatchLoader, MaskCurriculumSampler, apply_sensor_masks
from losses import HydraulicPINNLoss, StagnationCurriculumController
from model import WaterGNN

# ------------------------------------------------------------------
# 1. Defaults & 4-Model Experimental Matrix
# ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "prod_data" / "ltown_real_1yr"
DEFAULT_OUT_DIR = REPO_ROOT / "prod_runs" / "ltown_4model_benchmark"

MODEL_CONFIGS = {
    "model_1_fixed_anneal": {
        "varying_mask": False,
        "use_physics_annealing": True,
        "use_weight_climbing": False,
    },
    "model_2_fixed_climb": {
        "varying_mask": False,
        "use_physics_annealing": True,
        "use_weight_climbing": True,
    },
    "model_3_curriculum_fixed_w": {
        "varying_mask": True,
        "use_physics_annealing": True,
        "use_weight_climbing": False,
    },
    "model_4_curriculum_climb": {
        "varying_mask": True,
        "use_physics_annealing": True,
        "use_weight_climbing": True,
    },
}


def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    sampler,
    controller,
    epoch: int,
    device: torch.device,
):
    model.train()
    num_graphs_total = 0
    running = {
        "total": 0.0,
        "data_node": 0.0,
        "data_edge": 0.0,
        "mass_balance": 0.0,
        "hazen_williams": 0.0,
        "pump_head_curve": 0.0,
        "prv_behavior": 0.0,
    }

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)

        n_mask_1, e_mask_bi = sampler.sample_masks(epoch, device)
        x_in, e_in, n_mask, e_mask, infer_pipe_mask = apply_sensor_masks(
            batch, n_mask_1, e_mask_bi, sampler.infer_pipe_mask_1
        )

        pred_node, pred_edge = model(x_in, batch.edge_index, e_in)

        loss, loss_dict = criterion(
            pred_node,
            batch.y_node,
            pred_edge,
            batch.y_edge,
            n_mask,
            e_mask,
            infer_pipe_mask,
            batch,
            controller,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = batch.num_graphs
        num_graphs_total += bs
        running["total"] += loss.item() * bs
        for k, v in loss_dict.items():
            running[k] += v * bs

    return {k: v / max(1, num_graphs_total) for k, v in running.items()}


@torch.no_grad()
def evaluate(
    model,
    loader,
    fixed_node_mask_1: torch.Tensor,
    fixed_edge_mask_bi: torch.Tensor,
    infer_pipe_mask_1: torch.Tensor,
    norm_stats: dict,
    device: torch.device,
):
    """
    Evaluates unweighted MSE strictly on masked nodes (752/785) and masked
    forward pipes (902/905) using the same deterministic L-Town target mask.
    """
    model.eval()
    node_std = norm_stats["node_dyn_std"].to(device)
    edge_std = norm_stats["edge_dyn_std"].to(device)

    node_se_norm = 0.0
    node_se_per_col = torch.zeros(3, device=device)
    node_count = 0

    pipe_se_norm = 0.0
    pipe_count = 0

    for batch in loader:
        x_in, e_in, n_mask, e_mask, infer_pipe_mask = apply_sensor_masks(
            batch, fixed_node_mask_1, fixed_edge_mask_bi, infer_pipe_mask_1
        )

        pred_node, pred_edge = model(x_in, batch.edge_index, e_in)

        node_diff = pred_node[n_mask] - batch.y_node[n_mask]
        node_se_norm += (node_diff ** 2).sum().item()
        node_se_per_col += (node_diff ** 2).sum(dim=0)
        node_count += n_mask.sum().item()

        eval_pipe_mask = e_mask & infer_pipe_mask
        pipe_diff = pred_edge[eval_pipe_mask] - batch.y_edge[eval_pipe_mask]
        pipe_se_norm += (pipe_diff ** 2).sum().item()
        pipe_count += eval_pipe_mask.sum().item()

    val_node_mse = node_se_norm / max(1, node_count * 3)
    val_pipe_mse = pipe_se_norm / max(1, pipe_count)
    val_data_loss = val_node_mse + val_pipe_mse

    col_rmse_phys = torch.sqrt(node_se_per_col / max(1, node_count)) * node_std
    pipe_rmse_phys = (val_pipe_mse ** 0.5) * edge_std[0].item()

    return {
        "node_mse_norm": val_node_mse,
        "pipe_mse_norm": val_pipe_mse,
        "total_data_mse": val_data_loss,
        "node_rmse_norm": val_node_mse ** 0.5,
        "pipe_rmse_norm": val_pipe_mse ** 0.5,
        "head_rmse_m": col_rmse_phys[0].item(),
        "pressure_rmse_m": col_rmse_phys[1].item(),
        "demand_rmse_m3s": col_rmse_phys[2].item(),
        "flow_rmse_m3s": pipe_rmse_phys,
    }


def run_benchmark(args):
    device = get_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")

    # --------------------------------------------------------------
    # 2. Load 1-Year Compact Tensors & Build Static-Topology Loaders
    # --------------------------------------------------------------
    meta_path = args.data_dir / "graph_meta.pt"
    tensors_path = args.data_dir / "ltown_real_1yr_tensors.pt"
    print(f"Loading dataset from {args.data_dir} ...")
    graph_meta = torch.load(meta_path, weights_only=False)
    tensors_payload = torch.load(tensors_path, weights_only=False)

    train_loader = StaticGraphBatchLoader(
        tensors_payload,
        graph_meta,
        split="train",
        batch_size=args.batch_size,
        device=device,
        shuffle=True,
        stride=args.train_stride,
    )
    val_loader = StaticGraphBatchLoader(
        tensors_payload,
        graph_meta,
        split="val",
        batch_size=args.batch_size,
        device=device,
        shuffle=False,
        stride=args.val_stride,
    )
    # Test set ALWAYS evaluated at full 5-minute resolution (stride=1)
    test_loader = StaticGraphBatchLoader(
        tensors_payload,
        graph_meta,
        split="test",
        batch_size=args.batch_size,
        device=device,
        shuffle=False,
        stride=1,
    )

    print(
        f"Snapshots -> Train: {train_loader.num_snapshots:,} (stride={args.train_stride}, {len(train_loader)} batches) | "
        f"Val: {val_loader.num_snapshots:,} (stride={args.val_stride}, {len(val_loader)} batches) | "
        f"Test: {test_loader.num_snapshots:,} (full 5-min, {len(test_loader)} batches)"
    )

    # Deterministic 95.78% / 99.67% evaluation mask (sampled on CPU for MPS safety)
    eval_sampler = MaskCurriculumSampler(
        pipe_mask=graph_meta["pipe_mask"],
        num_nodes=len(graph_meta["node_names"]),
        varying=False,
    )
    eval_gen = torch.Generator(device="cpu").manual_seed(args.eval_mask_seed)
    fixed_n_mask_1, fixed_e_mask_bi = eval_sampler.sample_masks(
        epoch=0, device=torch.device("cpu"), generator=eval_gen
    )
    fixed_n_mask_1 = fixed_n_mask_1.to(device)
    fixed_e_mask_bi = fixed_e_mask_bi.to(device)
    infer_pipe_mask_1 = eval_sampler.infer_pipe_mask_1.to(device)

    torch.save(
        {
            "fixed_node_mask_1": fixed_n_mask_1.cpu(),
            "fixed_edge_mask_bi": fixed_e_mask_bi.cpu(),
            "infer_pipe_mask_1": infer_pipe_mask_1.cpu(),
        },
        args.out_dir / "eval_masks.pt",
    )

    selected_models = args.models if args.models else list(MODEL_CONFIGS.keys())
    benchmark_summary = {}

    # --------------------------------------------------------------
    # 3. Train & Benchmark Each of the 4 Models
    # --------------------------------------------------------------
    for name in selected_models:
        cfg = MODEL_CONFIGS[name]
        print(f"\n==================== Training {name} ====================")
        set_seed(args.seed)

        model = WaterGNN(
            node_in_dim=8,
            edge_in_dim=5,
            node_out_dim=3,
            edge_out_dim=1,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        criterion = HydraulicPINNLoss(
            graph_meta=graph_meta,
            lambda_mb=args.lambda_mb,
            lambda_hw=args.lambda_hw,
            lambda_pump=args.lambda_pump,
            lambda_prv=args.lambda_prv,
        ).to(device)

        train_sampler = MaskCurriculumSampler(
            pipe_mask=graph_meta["pipe_mask"],
            num_nodes=len(graph_meta["node_names"]),
            varying=cfg["varying_mask"],
            max_epochs=args.epochs,
        )
        controller = StagnationCurriculumController(
            rel_eps=args.rel_eps,
            patience=args.patience,
            cooldown_epochs=args.cooldown,
            min_epoch_start=args.min_epoch_start,
            use_physics_annealing=cfg["use_physics_annealing"],
            use_weight_climbing=cfg["use_weight_climbing"],
            max_weight=args.max_weight,
        )

        best_val_loss = float("inf")
        best_epoch = 0
        best_state = None
        history = []
        t_start = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()

            train_metrics = train_one_epoch(
                model, train_loader, optimizer, criterion,
                train_sampler, controller, epoch, device,
            )
            val_metrics = evaluate(
                model, val_loader, fixed_n_mask_1, fixed_e_mask_bi,
                infer_pipe_mask_1, graph_meta["norm_stats"], device,
            )

            event = controller.step(epoch, val_metrics["total_data_mse"])

            if val_metrics["total_data_mse"] < best_val_loss:
                best_val_loss = val_metrics["total_data_mse"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            ep_sec = time.perf_counter() - t_ep
            record = {
                "epoch": epoch,
                "elapsed_sec": round(ep_sec, 2),
                "train": train_metrics,
                "val": val_metrics,
                "physics_stage": controller.physics_stage,
                "active_physics": list(controller.active_physics),
                "w_node_masked": controller.w_node_masked,
                "w_edge_masked": controller.w_edge_masked,
                "curriculum_event": event,
            }
            history.append(record)

            if epoch == 1 or epoch % args.log_every == 0 or event is not None:
                print(
                    f"Ep {epoch:03d}/{args.epochs} ({ep_sec:.1f}s) | "
                    f"TrLoss: {train_metrics['total']:.5f} | "
                    f"ValDataMSE: {val_metrics['total_data_mse']:.5f} "
                    f"(Head: {val_metrics['head_rmse_m']:.3f}m, Flow: {val_metrics['flow_rmse_m3s']:.5f}m3/s) | "
                    f"Phys: {controller.physics_stage}/4 | W: {controller.w_node_masked:.0f}"
                    + (f" | EVENT: {event}" if event else "")
                )

        total_min = (time.perf_counter() - t_start) / 60.0

        ckpt_best = args.out_dir / f"{name}_best.pt"
        ckpt_last = args.out_dir / f"{name}_last.pt"
        torch.save(best_state, ckpt_best)
        torch.save(model.state_dict(), ckpt_last)

        model.load_state_dict(best_state)
        test_metrics = evaluate(
            model, test_loader, fixed_n_mask_1, fixed_e_mask_bi,
            infer_pipe_mask_1, graph_meta["norm_stats"], device,
        )

        hist_path = args.out_dir / f"{name}_history.json"
        with open(hist_path, "w") as f:
            json.dump(
                {
                    "model_name": name,
                    "config": cfg,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "best_epoch": best_epoch,
                    "best_val_data_mse": best_val_loss,
                    "train_minutes": round(total_min, 2),
                    "test_metrics": test_metrics,
                    "history": history,
                },
                f,
                indent=2,
            )

        benchmark_summary[name] = {
            "best_epoch": best_epoch,
            "train_minutes": round(total_min, 2),
            "final_physics_stage": controller.physics_stage,
            "final_masked_weight": controller.w_node_masked,
            "test_metrics": test_metrics,
        }

        print(
            f"\n[{name} DONE in {total_min:.1f} min | Best Ep {best_epoch}] "
            f"Test Node RMSE (norm): {test_metrics['node_rmse_norm']:.5f} | "
            f"Test Pipe RMSE (norm): {test_metrics['pipe_rmse_norm']:.5f} | "
            f"Head: {test_metrics['head_rmse_m']:.3f} m | "
            f"Pressure: {test_metrics['pressure_rmse_m']:.3f} m | "
            f"Flow: {test_metrics['flow_rmse_m3s']:.5f} m^3/s"
        )

    # --------------------------------------------------------------
    # 4. Save Combined Benchmark Summary & Print Comparison Table
    # --------------------------------------------------------------
    summary_path = args.out_dir / "benchmark_summary.json"
    with open(summary_path, "w") as f:
        json.dump(benchmark_summary, f, indent=2)

    print("\n================ FINAL TEST BENCHMARK (FULL 5-MIN, DAYS 311-365) ================")
    header = f"{'Model':<28} | {'Node RMSE':>9} | {'Pipe RMSE':>9} | {'Head (m)':>8} | {'Press (m)':>9} | {'Flow (m3/s)':>11}"
    print(header)
    print("-" * len(header))
    for name, info in benchmark_summary.items():
        m = info["test_metrics"]
        print(
            f"{name:<28} | {m['node_rmse_norm']:>9.5f} | {m['pipe_rmse_norm']:>9.5f} | "
            f"{m['head_rmse_m']:>8.3f} | {m['pressure_rmse_m']:>9.3f} | {m['flow_rmse_m3s']:>11.5f}"
        )
    print(f"\nSaved all checkpoints, histories, and summary to: {args.out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Train and benchmark all 4 L-Town PI-GNN models.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--models", nargs="+", choices=list(MODEL_CONFIGS.keys()), default=None)

    # Data sampling
    p.add_argument("--train-stride", type=int, default=1, help="1 = 5 min train intervals")
    p.add_argument("--val-stride", type=int, default=1, help="1 =  5-min val intervals")

    # Model & optimization
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=10)

    # Stagnation & physics weights
    p.add_argument("--rel-eps", type=float, default=0.005)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--cooldown", type=int, default=2)
    p.add_argument("--min-epoch-start", type=int, default=5)
    p.add_argument("--max-weight", type=float, default=10.0)
    p.add_argument("--lambda-mb", type=float, default=1.0)
    p.add_argument("--lambda-hw", type=float, default=1.0)
    p.add_argument("--lambda-pump", type=float, default=1.0)
    p.add_argument("--lambda-prv", type=float, default=1.0)

    # Reproducibility & logging
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-mask-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())