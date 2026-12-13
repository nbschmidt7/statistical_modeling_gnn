import argparse
import time
from pathlib import Path
import numpy as np
import torch
import wntr

# ------------------------------------------------------------------
# 1. Configuration (Full Year: 365 Days @ 5-Minute Increments)
# ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INP_PATH = REPO_ROOT / "prod_data" / "L-TOWN_Real.inp"
DEFAULT_OUT_DIR = REPO_ROOT / "prod_data" / "ltown_real_1yr"

DAYS = 365
STEP_SEC = 300                            # 5-minute increments
STEPS_PER_DAY = 86400 // STEP_SEC         # 288
NUM_SNAPSHOTS = DAYS * STEPS_PER_DAY      # 105,120

# Chronological day-boundary split (70% / 15% / 15%)
TRAIN_END = 255 * STEPS_PER_DAY           # 73,440 (Days 1-255)
VAL_END = (255 + 55) * STEPS_PER_DAY      # 89,280 (Days 256-310; Test = Days 311-365)


def run_epanet_year(inp_path: Path):
    inp_path = inp_path.expanduser().resolve()
    if not inp_path.is_file():
        raise FileNotFoundError(
            f"Could not find .inp file at: {inp_path}\n"
            f"Pass the exact file with: python3 prod_src/generate_scenarios.py --inp /path/to/file.inp"
        )

    t0 = time.perf_counter()
    print(f"Loading network: {inp_path} (large .inp files may take 1-3 min to parse)...")
    wn = wntr.network.WaterNetworkModel(str(inp_path))
    print(f"Loaded in {time.perf_counter() - t0:.1f}s.")

    wn.options.time.duration = DAYS * 86400
    wn.options.time.hydraulic_timestep = STEP_SEC
    wn.options.time.report_timestep = STEP_SEC
    wn.options.time.pattern_timestep = STEP_SEC

    wn.options.hydraulic.demand_model = "PDD"
    if wn.options.hydraulic.required_pressure < 0.1:
        wn.options.hydraulic.required_pressure = 0.1

    t1 = time.perf_counter()
    print(f"Running EPANET for {DAYS} days ({NUM_SNAPSHOTS:,} steps)...")
    sim = wntr.sim.EpanetSimulator(wn)
    results = sim.run_sim()
    print(f"EPANET simulation finished in {time.perf_counter() - t1:.1f}s.")
    return wn, results


def extract_topology_and_physics_meta(wn):
    node_names = list(wn.node_name_list)
    link_names = list(wn.link_name_list)
    node_to_idx = {name: i for i, name in enumerate(node_names)}

    num_nodes = len(node_names)
    num_links = len(link_names)

    # Static node features
    elevation = np.zeros(num_nodes, dtype=np.float32)
    is_junction = np.zeros(num_nodes, dtype=np.float32)
    is_reservoir = np.zeros(num_nodes, dtype=np.float32)
    is_tank = np.zeros(num_nodes, dtype=np.float32)

    for i, name in enumerate(node_names):
        node = wn.get_node(name)
        if node.node_type == "Junction":
            elevation[i] = float(node.elevation)
            is_junction[i] = 1.0
        elif node.node_type == "Reservoir":
            elevation[i] = float(node.base_head)
            is_reservoir[i] = 1.0
        elif node.node_type == "Tank":
            elevation[i] = float(node.elevation)
            is_tank[i] = 1.0

    # Static link features & physics metadata
    src_idx, dst_idx = [], []
    length = np.zeros(num_links, dtype=np.float32)
    diameter = np.zeros(num_links, dtype=np.float32)
    roughness = np.zeros(num_links, dtype=np.float32)
    resistance = np.zeros(num_links, dtype=np.float32)

    pipe_mask = np.zeros(num_links, dtype=bool)
    pump_mask = np.zeros(num_links, dtype=bool)
    prv_mask = np.zeros(num_links, dtype=bool)

    pump_a, pump_b, pump_c = [], [], []
    prv_settings = []

    for i, name in enumerate(link_names):
        link = wn.get_link(name)
        src_idx.append(node_to_idx[link.start_node_name])
        dst_idx.append(node_to_idx[link.end_node_name])

        if link.link_type == "Pipe":
            pipe_mask[i] = True
            L = float(link.length)
            D = float(link.diameter)
            C = float(link.roughness)
            length[i], diameter[i], roughness[i] = L, D, C
            # EPANET Hazen-Williams SI resistance coefficient
            resistance[i] = 10.667 * L / ((C ** 1.852) * (D ** 4.8704) + 1e-12)

        elif link.link_type == "Pump":
            pump_mask[i] = True
            if getattr(link, "pump_type", "") == "HEAD":
                a, b, c = link.get_head_curve_coefficients()
                pump_a.append(float(a))
                pump_b.append(float(b))
                pump_c.append(float(c))
            else:
                pump_a.append(0.0)
                pump_b.append(0.0)
                pump_c.append(1.0)

        elif link.link_type == "Valve" and getattr(link, "valve_type", "") == "PRV":
            prv_mask[i] = True
            dst_elev = elevation[node_to_idx[link.end_node_name]]
            prv_settings.append(float(link.initial_setting) + dst_elev)

    directed_edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    bi_edge_index = torch.tensor([src_idx + dst_idx, dst_idx + src_idx], dtype=torch.long)

    forward_edge_mask = torch.zeros(2 * num_links, dtype=torch.bool)
    forward_edge_mask[:num_links] = True

    static_node = np.stack([elevation, is_junction, is_reservoir, is_tank], axis=-1)
    static_edge = np.stack([length, diameter, roughness], axis=-1)

    graph_meta = {
        "step_sec": STEP_SEC,
        "num_snapshots": NUM_SNAPSHOTS,
        "node_names": node_names,
        "link_names": link_names,
        "directed_edge_index": directed_edge_index,
        "bi_edge_index": bi_edge_index,
        "forward_edge_mask": forward_edge_mask,
        "junction_mask": torch.tensor(is_junction.astype(bool)),
        "pipe_mask": torch.tensor(pipe_mask),
        "pump_mask": torch.tensor(pump_mask),
        "prv_mask": torch.tensor(prv_mask),
        "resistance": torch.tensor(resistance, dtype=torch.float32),
        "pump_a": torch.tensor(pump_a, dtype=torch.float32),
        "pump_b": torch.tensor(pump_b, dtype=torch.float32),
        "pump_c": torch.tensor(pump_c, dtype=torch.float32),
        "prv_setting": torch.tensor(prv_settings, dtype=torch.float32),
        "head_col": 0,
        "pressure_col": 1,
        "demand_col": 2,
    }
    return static_node, static_edge, graph_meta


def generate_and_save(inp_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    wn, results = run_epanet_year(inp_path)
    static_node, static_edge, graph_meta = extract_topology_and_physics_meta(wn)

    node_names = graph_meta["node_names"]
    link_names = graph_meta["link_names"]

    print(f"Extracting {NUM_SNAPSHOTS:,} dynamic hydraulic snapshots...")
    # Slice [:NUM_SNAPSHOTS] because EPANET outputs t=0..365d inclusive (105,121 rows)
    head = results.node["head"][node_names].iloc[:NUM_SNAPSHOTS].to_numpy(dtype=np.float32)
    pressure = results.node["pressure"][node_names].iloc[:NUM_SNAPSHOTS].to_numpy(dtype=np.float32)
    demand = results.node["demand"][node_names].iloc[:NUM_SNAPSHOTS].to_numpy(dtype=np.float32)
    flow = results.link["flowrate"][link_names].iloc[:NUM_SNAPSHOTS].to_numpy(dtype=np.float32)
    status = results.link["status"][link_names].iloc[:NUM_SNAPSHOTS].to_numpy(dtype=np.float32)

    # Free pandas DataFrames immediately to keep peak RAM down
    del results

    # Shapes: [105120, 785, 3] and [105120, 909, 1]
    dyn_node = np.stack([head, pressure, demand], axis=-1)
    del head, pressure, demand
    dyn_edge = flow[..., None]
    del flow
    open_pipe_mask = (status > 0) & graph_meta["pipe_mask"].numpy()[None, :]
    del status

    # --------------------------------------------------------------
    # Train-Only Normalization (In-Place)
    # --------------------------------------------------------------
    node_mean = dyn_node[:TRAIN_END].mean(axis=(0, 1))
    node_std = dyn_node[:TRAIN_END].std(axis=(0, 1)) + 1e-8

    # Zero-centered flow scaling so normalize(-Q) == -normalize(Q) on reverse edges
    edge_mean = np.zeros((1,), dtype=np.float32)
    edge_std = np.array([dyn_edge[:TRAIN_END].std() + 1e-8], dtype=np.float32)

    dyn_node -= node_mean
    dyn_node /= node_std
    dyn_edge /= edge_std

    # Normalize static features (pipe stats computed over pipes only)
    static_node_norm = static_node.copy()
    elev_mean, elev_std = static_node[:, 0].mean(), static_node[:, 0].std() + 1e-8
    static_node_norm[:, 0] = (static_node[:, 0] - elev_mean) / elev_std

    pipe_only = graph_meta["pipe_mask"].numpy()
    se_mean = static_edge[pipe_only].mean(axis=0)
    se_std = static_edge[pipe_only].std(axis=0) + 1e-8
    static_edge_norm = np.zeros_like(static_edge)
    static_edge_norm[pipe_only] = (static_edge[pipe_only] - se_mean) / se_std

    graph_meta["source_inp"] = str(inp_path.resolve())
    graph_meta["split_indices"] = {
        "train": (0, TRAIN_END),
        "val": (TRAIN_END, VAL_END),
        "test": (VAL_END, NUM_SNAPSHOTS),
    }
    graph_meta["norm_stats"] = {
        "node_dyn_mean": torch.tensor(node_mean, dtype=torch.float32),
        "node_dyn_std": torch.tensor(node_std, dtype=torch.float32),
        "edge_dyn_mean": torch.tensor(edge_mean, dtype=torch.float32),
        "edge_dyn_std": torch.tensor(edge_std, dtype=torch.float32),
    }

    tensors_payload = {
        "dyn_node_norm": torch.from_numpy(dyn_node),              # [105120, 785, 3]
        "dyn_edge_norm": torch.from_numpy(dyn_edge),              # [105120, 909, 1]
        "open_pipe_mask": torch.from_numpy(open_pipe_mask),       # [105120, 909] bool
        "static_node_norm": torch.from_numpy(static_node_norm),   # [785, 4]
        "static_edge_norm": torch.from_numpy(static_edge_norm),   # [909, 3]
    }

    meta_path = out_dir / "graph_meta.pt"
    data_path = out_dir / "ltown_real_1yr_tensors.pt"

    print("Saving tensors and graph metadata to disk...")
    torch.save(graph_meta, meta_path)
    torch.save(tensors_payload, data_path)

    size_mb = data_path.stat().st_size / (1024 ** 2)
    print("\n--- 1-Year L-Town Real Dataset Generation Complete ---")
    print(f"Snapshots:        {NUM_SNAPSHOTS:,} (Train: {TRAIN_END:,} | Val: {VAL_END - TRAIN_END:,} | Test: {NUM_SNAPSHOTS - VAL_END:,})")
    print(f"dyn_node_norm:    {tuple(tensors_payload['dyn_node_norm'].shape)}")
    print(f"dyn_edge_norm:    {tuple(tensors_payload['dyn_edge_norm'].shape)}")
    print(f"Pump coeffs:      a={graph_meta['pump_a'].tolist()}, b={graph_meta['pump_b'].tolist()}, c={graph_meta['pump_c'].tolist()}")
    print(f"PRV settings (m): {graph_meta['prv_setting'].tolist()}")
    print(f"Tensor file size: {size_mb:.1f} MB")
    print(f"Saved to:\n  {data_path}\n  {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate 1-year 5-min L-Town Real EPANET snapshots.")
    parser.add_argument("--inp", type=Path, default=DEFAULT_INP_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    generate_and_save(args.inp, args.out)


if __name__ == "__main__":
    main()