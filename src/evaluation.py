import torch
from torch_geometric.loader import DataLoader

from models.gnn_model import WaterNetworkGNN

DATA_FILES = {
    "50%": "data/scenarios_mask50.pt",
    "75%": "data/scenarios_mask75.pt",
    "90%": "data/scenarios_mask90.pt",
}
MODEL_PATH = "data/baseline_gnn.pt"


def get_test_split(dataset, train_ratio=0.70, val_ratio=0.15):
    scenario_ids = sorted({g.scenario_id for g in dataset})
    cutoff = int(len(scenario_ids) * (train_ratio + val_ratio))
    test_ids = set(scenario_ids[cutoff:])
    return [g for g in dataset if g.scenario_id in test_ids]


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load saved model weights and normalization stats
    checkpoint = torch.load(MODEL_PATH, weights_only=False, map_location=device)
    stats = checkpoint["norm_stats"]

    model = WaterNetworkGNN(
        node_in_dim=8, edge_in_dim=5, node_out_dim=3, edge_out_dim=1,
        hidden_dim=64, num_layers=4,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("--- Test Set Evaluation (Unseen Scenarios 85-99) ---")
    for label, path in DATA_FILES.items():
        ds = torch.load(path, weights_only=False)
        test_graphs = get_test_split(ds)

        # Apply the exact same normalization used during training
        for g in test_graphs:
            g.x = (g.x - stats["x_mean"]) / stats["x_std"]
            g.edge_attr = (g.edge_attr - stats["e_mean"]) / stats["e_std"]

        loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

        hidden_p_err, hidden_count = 0.0, 0
        flow_err, edge_count = 0.0, 0

        for batch in loader:
            batch = batch.to(device)
            pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

            mask = batch.eval_mask
            if mask.any():
                hidden_p_err += torch.abs(pred_node[mask, 0] - batch.y[mask, 0]).sum().item()
                hidden_count += mask.sum().item()

            flow_err += torch.abs(pred_edge - batch.edge_y).sum().item()
            edge_count += pred_edge.numel()

        p_mae = hidden_p_err / max(hidden_count, 1)
        f_mae = flow_err / max(edge_count, 1)
        print(f"Mask {label} | Hidden Pressure MAE: {p_mae:.4f} | Flow MAE: {f_mae:.5f}")


if __name__ == "__main__":
    main()