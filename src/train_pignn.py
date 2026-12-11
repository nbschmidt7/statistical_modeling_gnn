import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from models.gnn_model import WaterNetworkGNN
from physics.losses import HydraulicPhysicsLoss

DATA_FILES = {
    "50%": "data/scenarios_mask50.pt",
    "75%": "data/scenarios_mask75.pt",
    "90%": "data/scenarios_mask90.pt",
}
SAVE_PATH = "data/pignn_model_100_epoch.pt"

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
HIDDEN_DIM = 64
NUM_LAYERS = 4

# Loss weights (scaled so flow and mass conservation aren't drowned out by pressure)
EDGE_LOSS_WEIGHT = 100.0
PHYSICS_WEIGHT = 1.0


def split_by_scenario(dataset, train_ratio=0.70, val_ratio=0.15):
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
    all_x = torch.cat([g.x for g in train_graphs], dim=0)
    all_e = torch.cat([g.edge_attr for g in train_graphs], dim=0)

    x_mean = all_x.mean(dim=0)
    x_std = all_x.std(dim=0).clamp(min=1e-6)
    x_mean[4:] = 0.0
    x_std[4:] = 1.0

    e_mean = all_e.mean(dim=0)
    e_std = all_e.std(dim=0).clamp(min=1e-6)
    e_mean[3:] = 0.0
    e_std[3:] = 1.0

    return {"x_mean": x_mean, "x_std": x_std, "e_mean": e_mean, "e_std": e_std}


def apply_norm(graphs, stats):
    for g in graphs:
        # Preserve raw elevation & junction mask BEFORE normalizing g.x
        g.raw_elevation = g.x[:, 3].clone()
        g.is_junction = (g.x[:, 4] == 1.0)
        g.x = (g.x - stats["x_mean"]) / stats["x_std"]
        g.edge_attr = (g.edge_attr - stats["e_mean"]) / stats["e_std"]


def train_one_epoch(model, loader, optimizer, criterion, phys_fn, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

        # Data-driven supervised loss
        loss_node = criterion(pred_node, batch.y)
        loss_edge = criterion(pred_edge, batch.edge_y)

        # Physics-informed loss
        loss_phys, _ = phys_fn(
            pred_node,
            pred_edge,
            batch.edge_index,
            batch.raw_elevation,
            batch.is_junction,
            batch.reservoir_mask,
        )

        loss = loss_node + EDGE_LOSS_WEIGHT * loss_edge + PHYSICS_WEIGHT * loss_phys
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, phys_fn, device):
    model.eval()
    total_loss = 0.0
    hidden_p_err, hidden_count = 0.0, 0
    flow_err, edge_count = 0.0, 0
    mass_res_sum = 0.0

    for batch in loader:
        batch = batch.to(device)
        pred_node, pred_edge = model(batch.x, batch.edge_index, batch.edge_attr)

        loss_node = criterion(pred_node, batch.y)
        loss_edge = criterion(pred_edge, batch.edge_y)
        loss_phys, parts = phys_fn(
            pred_node, pred_edge, batch.edge_index,
            batch.raw_elevation, batch.is_junction, batch.reservoir_mask,
        )
        total_loss += (loss_node + EDGE_LOSS_WEIGHT * loss_edge + PHYSICS_WEIGHT * loss_phys).item() * batch.num_graphs
        mass_res_sum += parts["mass"] * batch.num_graphs

        mask = batch.eval_mask
        if mask.any():
            hidden_p_err += torch.abs(pred_node[mask, 0] - batch.y[mask, 0]).sum().item()
            hidden_count += mask.sum().item()

        flow_err += torch.abs(pred_edge - batch.edge_y).sum().item()
        edge_count += pred_edge.numel()

    n = len(loader.dataset)
    return (
        total_loss / n,
        hidden_p_err / max(hidden_count, 1),
        flow_err / max(edge_count, 1),
        mass_res_sum / n,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PI-GNN on: {device}\n")

    train_all, val_all = [], []
    test_sets = {}

    for label, path in DATA_FILES.items():
        ds = torch.load(path, weights_only=False)
        tr, va, te = split_by_scenario(ds)
        train_all.extend(tr)
        val_all.extend(va)
        test_sets[label] = te

    stats = compute_norm_stats(train_all)
    apply_norm(train_all, stats)
    apply_norm(val_all, stats)
    for label in test_sets:
        apply_norm(test_sets[label], stats)

    train_loader = DataLoader(train_all, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_all, batch_size=BATCH_SIZE, shuffle=False)

    model = WaterNetworkGNN(
        node_in_dim=8, edge_in_dim=5, node_out_dim=3, edge_out_dim=1,
        hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = nn.MSELoss()
    phys_fn = HydraulicPhysicsLoss(w_sym=10.0, w_head=1.0, w_mass=100.0)

    best_val_loss = float("inf")
    print("Starting PI-GNN training...")

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, phys_fn, device)
        val_loss, val_p_mae, val_f_mae, val_mass = evaluate(model, val_loader, criterion, phys_fn, device)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "norm_stats": stats}, SAVE_PATH)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Hidden P MAE: {val_p_mae:.4f} | "
                f"Flow MAE: {val_f_mae:.5f} | "
                f"Mass Res: {val_mass:.6f}"
            )

    print("\n--- Final Test Results (Best PI-GNN Model) ---")
    checkpoint = torch.load(SAVE_PATH, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    for label, te_graphs in test_sets.items():
        te_loader = DataLoader(te_graphs, batch_size=BATCH_SIZE, shuffle=False)
        _, p_mae, f_mae, mass_res = evaluate(model, te_loader, criterion, phys_fn, device)
        print(f"Mask {label} | Hidden Pressure MAE: {p_mae:.4f} | Flow MAE: {f_mae:.5f} | Mass Res: {mass_res:.6f}")


if __name__ == "__main__":
    main()