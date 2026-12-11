import copy
import time
import torch
from torch_geometric.loader import DataLoader
import wntr

from models.gnn_model import WaterNetworkGNN
from physics.losses import HydraulicPhysicsLoss

DATA_FILES = {
    "50%": "data/scenarios_mask50.pt",
    "75%": "data/scenarios_mask75.pt",
    "90%": "data/scenarios_mask90.pt",
}
MODELS = {
    "Baseline": "data/baseline_gnn.pt",
    "PI-GNN": "data/pignn_model_100_epoch.pt",
}
INP_PATH = "data/Net3.inp"
BATCH_SIZE = 32


def get_test_split(dataset, train_ratio=0.70, val_ratio=0.15):
    """Returns the exact unseen test scenarios (85-99)."""
    scenario_ids = sorted({g.scenario_id for g in dataset})
    cutoff = int(len(scenario_ids) * (train_ratio + val_ratio))
    test_ids = set(scenario_ids[cutoff:])
    return [g for g in dataset if g.scenario_id in test_ids]


def prepare_graphs(raw_graphs, stats):
    """Clone graphs, store raw elevation/junction masks, and apply model-specific norm."""
    prepared = []
    for g in raw_graphs:
        g_copy = g.clone()
        g_copy.raw_elevation = g_copy.x[:, 3].clone()
        g_copy.is_junction = (g_copy.x[:, 4] == 1.0)
        g_copy.x = (g_copy.x - stats["x_mean"]) / stats["x_std"]
        g_copy.edge_attr = (g_copy.edge_attr - stats["e_mean"]) / stats["e_std"]
        prepared.append(g_copy)
    return prepared


def load_model(path, device):
    checkpoint = torch.load(path, weights_only=False, map_location=device)
    model = WaterNetworkGNN(
        node_in_dim=8,
        edge_in_dim=5,
        node_out_dim=3,
        edge_out_dim=1,
        hidden_dim=64,
        num_layers=4,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["norm_stats"]


@torch.no_grad()
def evaluate_model(model, graphs, phys_fn, device):
    loader = DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False)

    hidden_p_err, hidden_count = 0.0, 0
    flow_err, edge_count = 0.0, 0
    sym_sum, head_sum, mass_sum = 0.0, 0.0, 0.0

    start = time.perf_counter()
    for batch in loader:
        batch = batch.to(device)
        pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

        _, parts = phys_fn(
            pred_node,
            pred_edge,
            batch.edge_index,
            batch.raw_elevation,
            batch.is_junction,
            batch.reservoir_mask,
        )

        n_g = batch.num_graphs
        sym_sum += parts["sym"] * n_g
        head_sum += parts["head"] * n_g
        mass_sum += parts["mass"] * n_g

        mask = batch.eval_mask
        if mask.any():
            hidden_p_err += torch.abs(pred_node[mask, 0] - batch.y[mask, 0]).sum().item()
            hidden_count += mask.sum().item()

        flow_err += torch.abs(pred_edge - batch.edge_y).sum().item()
        edge_count += pred_edge.numel()

    elapsed = time.perf_counter() - start
    total_graphs = len(graphs)

    return {
        "p_mae": hidden_p_err / max(hidden_count, 1),
        "f_mae": flow_err / max(edge_count, 1),
        "sym": sym_sum / total_graphs,
        "head": head_sum / total_graphs,
        "mass": mass_sum / total_graphs,
        "time_sec": elapsed,
    }


def benchmark_epanet(inp_path, num_scenarios=15):
    """Times EPANET running the same number of 24-hour scenarios as the test split."""
    base_wn = wntr.network.WaterNetworkModel(inp_path)
    base_wn.options.time.duration = 23 * 3600
    base_wn.options.time.hydraulic_timestep = 3600
    base_wn.options.time.report_timestep = 3600
    base_wn.options.time.report_start = 0

    start = time.perf_counter()
    for _ in range(num_scenarios):
        wn = copy.deepcopy(base_wn)
        sim = wntr.sim.EpanetSimulator(wn)
        sim.run_sim()
    return time.perf_counter() - start


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    phys_fn = HydraulicPhysicsLoss(w_sym=1.0, w_head=1.0, w_mass=1.0)

    loaded_models = {name: load_model(path, device) for name, path in MODELS.items()}

    print("=" * 92)
    print(f"{'Mask':<6} | {'Model':<9} | {'Hidden P MAE':>12} | {'Flow MAE':>10} | {'Mass Res':>10} | {'Sym Res':>10} | {'Head Res':>10}")
    print("-" * 92)

    gnn_times = []
    for label, path in DATA_FILES.items():
        ds = torch.load(path, weights_only=False)
        raw_test = get_test_split(ds)

        for model_name, (model, stats) in loaded_models.items():
            test_graphs = prepare_graphs(raw_test, stats)
            metrics = evaluate_model(model, test_graphs, phys_fn, device)
            if model_name == "PI-GNN":
                gnn_times.append(metrics["time_sec"])

            print(
                f"{label:<6} | {model_name:<9} | "
                f"{metrics['p_mae']:>12.4f} | "
                f"{metrics['f_mae']:>10.5f} | "
                f"{metrics['mass']:>10.6f} | "
                f"{metrics['sym']:>10.6f} | "
                f"{metrics['head']:>10.4f}"
            )
        print("-" * 92)

    # Runtime benchmark (15 unseen 24-hour scenarios = 360 graphs)
    epanet_sec = benchmark_epanet(INP_PATH, num_scenarios=15)
    avg_gnn_sec = sum(gnn_times) / len(gnn_times)
    speedup = epanet_sec / max(avg_gnn_sec, 1e-6)

    print("\n--- Runtime Benchmark (15 Test Scenarios / 360 Hourly Snapshots) ---")
    print(f"EPANET Simulator : {epanet_sec:.4f} sec")
    print(f"PI-GNN Inference : {avg_gnn_sec:.4f} sec")
    print(f"Speedup          : {speedup:.1f}x faster")


if __name__ == "__main__":
    main()