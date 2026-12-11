import os
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from models.gnn_model import WaterNetworkGNN

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_FILES = {
    "50%": "data/scenarios_mask50.pt",
    "75%": "data/scenarios_mask75.pt",
    "90%": "data/scenarios_mask90.pt",
}
SAVE_PATH = "data/baseline_gnn.pt"

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
HIDDEN_DIM = 64
NUM_LAYERS = 4


def split_by_scenario(dataset, train_ratio=0.70, val_ratio=0.15):
    """Splits graphs by scenario_id so test scenarios are 100% unseen."""
    scenario_ids = sorted({g.scenario_id for g in dataset})
    n_total = len(scenario_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = set(scenario_ids[:n_train])
    val_ids = set(scenario_ids[n_train : n_train + n_val])

    train_gs = [g for g in dataset if g.scenario_id in train_ids]
    val_gs = [g for g in dataset if g.scenario_id in val_ids]
    test_gs = [g for g in dataset if g.scenario_id not in train_ids and g.scenario_id not in val_ids]
    return train_gs, val_gs, test_gs


def compute_norm_stats(train_graphs):
    """Compute mean/std on training data only. Keep binary/one-hot columns untouched."""
    all_x = torch.cat([g.x for g in train_graphs], dim=0)
    all_e = torch.cat([g.edge_attr for g in train_graphs], dim=0)

    x_mean = all_x.mean(dim=0)
    x_std = all_x.std(dim=0).clamp(min=1e-6)
    # Columns 4,5,6,7 are [is_junc, is_tank, is_res, is_observed] -> leave as 0/1
    x_mean[4:] = 0.0
    x_std[4:] = 1.0

    e_mean = all_e.mean(dim=0)
    e_std = all_e.std(dim=0).clamp(min=1e-6)
    # Columns 3,4 are [is_pump, is_valve] -> leave as 0/1
    e_mean[3:] = 0.0
    e_std[3:] = 1.0

    return {"x_mean": x_mean, "x_std": x_std, "e_mean": e_mean, "e_std": e_std}


def apply_norm(graphs, stats):
    for g in graphs:
        g.x = (g.x - stats["x_mean"]) / stats["x_std"]
        g.edge_attr = (g.edge_attr - stats["e_mean"]) / stats["e_std"]


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

        # Supervised MSE on [pressure, head, demand] and directional pipe flow
        loss_node = criterion(pred_node, batch.y)
        loss_edge = criterion(pred_edge, batch.edge_y)
        loss = loss_node + loss_edge

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    hidden_p_err = 0.0
    hidden_count = 0
    flow_err = 0.0
    edge_count = 0

    for batch in loader:
        batch = batch.to(device)
        pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

        loss = criterion(pred_node, batch.y) + criterion(pred_edge, batch.edge_y)
        total_loss += loss.item() * batch.num_graphs

        # Pressure MAE on HIDDEN (masked) nodes only (column 0 = pressure)
        mask = batch.eval_mask
        if mask.any():
            hidden_p_err += torch.abs(pred_node[mask, 0] - batch.y[mask, 0]).sum().item()
            hidden_count += mask.sum().item()

        # Flow MAE across all pipes
        flow_err += torch.abs(pred_edge - batch.edge_y).sum().item()
        edge_count += pred_edge.numel()

    return (
        total_loss / len(loader.dataset),
        hidden_p_err / max(hidden_count, 1),
        flow_err / max(edge_count, 1),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    train_all, val_all = [], []
    test_sets = {}

    for label, path in DATA_FILES.items():
        ds = torch.load(path, weights_only=False)
        tr, va, te = split_by_scenario(ds)
        train_all.extend(tr)
        val_all.extend(va)
        test_sets[label] = te
        print(f"Loaded {label} mask ({path}): {len(tr)} train | {len(va)} val | {len(te)} test")

    # Normalize all splits using training stats only
    stats = compute_norm_stats(train_all)
    apply_norm(train_all, stats)
    apply_norm(val_all, stats)
    for label in test_sets:
        apply_norm(test_sets[label], stats)

    train_loader = DataLoader(train_all, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_all, batch_size=BATCH_SIZE, shuffle=False)

    model = WaterNetworkGNN(
        node_in_dim=8,
        edge_in_dim=5,
        node_out_dim=3,
        edge_out_dim=1,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_p_mae, val_f_mae = evaluate(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "norm_stats": stats}, SAVE_PATH)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: {tr_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Hidden Pressure MAE: {val_p_mae:.4f} | "
                f"Val Flow MAE: {val_f_mae:.5f}"
            )

    # Final evaluation on each masking level separately
    print("\n--- Final Test Results (Best Baseline Model) ---")
    checkpoint = torch.load(SAVE_PATH, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    for label, te_graphs in test_sets.items():
        te_loader = DataLoader(te_graphs, batch_size=BATCH_SIZE, shuffle=False)
        _, p_mae, f_mae = evaluate(model, te_loader, criterion, device)
        print(f"Mask {label} | Hidden Pressure MAE: {p_mae:.4f} | Flow MAE: {f_mae:.5f}")


if __name__ == "__main__":
    main()