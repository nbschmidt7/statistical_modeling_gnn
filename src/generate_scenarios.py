import argparse
import copy
import os
import numpy as np
import torch
from torch_geometric.data import Data
import wntr


def build_static_graph_structure(wn):
    """
    Extracts node/link mappings, static structural features, and bidirectional
    edge indices from a WNTR WaterNetworkModel.
    """
    node_names = list(wn.node_name_list)
    node_to_idx = {name: idx for idx, name in enumerate(node_names)}

    reservoir_set = set(wn.reservoir_name_list)
    tank_set = set(wn.tank_name_list)

    reservoir_indices = []
    non_reservoir_indices = []
    elevations = []
    node_types = []  # [is_junction, is_tank, is_reservoir]

    for idx, name in enumerate(node_names):
        node = wn.get_node(name)
        elev = getattr(node, "elevation", 0.0)
        if name in reservoir_set:
            reservoir_indices.append(idx)
            node_types.append([0.0, 0.0, 1.0])
            # Reservoirs use base_head if elevation isn't defined
            elev = getattr(node, "base_head", elev)
        elif name in tank_set:
            non_reservoir_indices.append(idx)
            node_types.append([0.0, 1.0, 0.0])
        else:
            non_reservoir_indices.append(idx)
            node_types.append([1.0, 0.0, 0.0])
        elevations.append(float(elev))

    # Build bidirectional edges for GNN message passing
    edge_src = []
    edge_dst = []
    edge_attr_list = []
    link_names_ordered = []
    edge_directions = []  # +1 for forward (u->v), -1 for reverse (v->u)

    for link_name, link in wn.links():
        u = node_to_idx[link.start_node_name]
        v = node_to_idx[link.end_node_name]

        length = float(getattr(link, "length", 0.0))
        diameter = float(getattr(link, "diameter", 0.0))
        roughness = float(getattr(link, "roughness", 0.0))
        is_pump = 1.0 if link.link_type == "Pump" else 0.0
        is_valve = 1.0 if link.link_type == "Valve" else 0.0

        attrs = [length, diameter, roughness, is_pump, is_valve]

        # Forward edge (u -> v)
        edge_src.append(u)
        edge_dst.append(v)
        edge_attr_list.append(attrs)
        link_names_ordered.append(link_name)
        edge_directions.append(1.0)

        # Reverse edge (v -> u)
        edge_src.append(v)
        edge_dst.append(u)
        edge_attr_list.append(attrs)
        link_names_ordered.append(link_name)
        edge_directions.append(-1.0)

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)

    return {
        "node_names": node_names,
        "reservoir_indices": reservoir_indices,
        "non_reservoir_indices": non_reservoir_indices,
        "elevations": np.array(elevations, dtype=np.float32),
        "node_types": np.array(node_types, dtype=np.float32),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "link_names_ordered": link_names_ordered,
        "edge_directions": np.array(edge_directions, dtype=np.float32),
    }


def perturb_network(base_wn, rng, demand_scale_range=(0.7, 1.3), roughness_scale_range=(0.9, 1.1)):
    """
    Creates a randomized operational scenario by perturbing junction base demands
    and pipe roughness coefficients.
    """
    wn = copy.deepcopy(base_wn)

    # Configure for exactly 24 hourly snapshots (t = 0h to 23h)
    wn.options.time.duration = 23 * 3600
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.report_start = 0

    # Randomize junction demands
    for _, junction in wn.junctions():
        scale = rng.uniform(*demand_scale_range)
        for ts in junction.demand_timeseries_list:
            ts.base_value *= scale

    # Slightly perturb pipe roughness to diversify head-loss regimes
    for _, pipe in wn.pipes():
        pipe.roughness *= rng.uniform(*roughness_scale_range)

    return wn


def create_node_mask(num_nodes, non_reservoir_indices, mask_ratio, rng):
    """
    Generates a boolean mask where True = observed and False = hidden.
    Reservoirs are NEVER masked (always True).
    """
    observed_mask = np.ones(num_nodes, dtype=bool)
    num_to_mask = int(round(len(non_reservoir_indices) * mask_ratio))
    num_to_mask = min(num_to_mask, len(non_reservoir_indices))

    if num_to_mask > 0:
        masked_nodes = rng.choice(non_reservoir_indices, size=num_to_mask, replace=False)
        observed_mask[masked_nodes] = False

    return observed_mask


def generate_dataset(inp_path, output_path, num_scenarios=100, mask_ratio=0.75, seed=42):
    if mask_ratio not in (0.50, 0.75, 0.90):
        print(f"Warning: mask_ratio={mask_ratio} is outside the standard (0.50, 0.75, 0.90) set.")

    rng = np.random.default_rng(seed)
    base_wn = wntr.network.WaterNetworkModel(inp_path)
    static_info = build_static_graph_structure(base_wn)

    node_names = static_info["node_names"]
    num_nodes = len(node_names)
    non_reservoir_indices = static_info["non_reservoir_indices"]
    reservoir_indices = static_info["reservoir_indices"]

    dataset = []
    successful_scenarios = 0
    attempt = 0

    print(f"Starting simulation for {num_scenarios} scenarios (mask_ratio={mask_ratio})...")
    print(f"Network: {num_nodes} nodes ({len(reservoir_indices)} reservoirs protected from masking)")

    while successful_scenarios < num_scenarios:
        attempt += 1
        wn = perturb_network(base_wn, rng)

        try:
            sim = wntr.sim.EpanetSimulator(wn)
            results = sim.run_sim()
        except Exception as e:
            print(f"Attempt {attempt} failed EPANET convergence ({e}). Retrying...")
            continue

        pressures_df = results.node["pressure"][node_names]
        heads_df = results.node["head"][node_names]
        demands_df = results.node["demand"][node_names]
        flows_df = results.link["flowrate"]

        # Ensure we have exactly 24 hourly timesteps
        timestamps = pressures_df.index[:24]
        if len(timestamps) < 24:
            print(f"Attempt {attempt} returned {len(timestamps)} timesteps (<24). Retrying...")
            continue

        for hour_idx, t in enumerate(timestamps):
            p_true = pressures_df.loc[t].to_numpy(dtype=np.float32)
            h_true = heads_df.loc[t].to_numpy(dtype=np.float32)
            d_true = demands_df.loc[t].to_numpy(dtype=np.float32)

            # Create mask for this snapshot (reservoirs are guaranteed True)
            observed_mask = create_node_mask(num_nodes, non_reservoir_indices, mask_ratio, rng)
            obs_float = observed_mask.astype(np.float32)

            # Hide measurements for masked nodes (replace with 0.0)
            p_obs = p_true * obs_float
            h_obs = h_true * obs_float
            d_obs = d_true * obs_float

            # Node feature matrix x:
            # [p_obs, h_obs, d_obs, elevation, is_junc, is_tank, is_res, is_observed]
            x = np.column_stack([
                p_obs,
                h_obs,
                d_obs,
                static_info["elevations"],
                static_info["node_types"],
                obs_float,
            ])

            # Ground-truth node targets y: [pressure, head, demand]
            y = np.column_stack([p_true, h_true, d_true])

            # Ground-truth directional edge flows
            raw_flows = flows_df.loc[t, static_info["link_names_ordered"]].to_numpy(dtype=np.float32)
            edge_y = (raw_flows * static_info["edge_directions"]).reshape(-1, 1)

            data = Data(
                x=torch.tensor(x, dtype=torch.float32),
                edge_index=static_info["edge_index"].clone(),
                edge_attr=static_info["edge_attr"].clone(),
                y=torch.tensor(y, dtype=torch.float32),
                edge_y=torch.tensor(edge_y, dtype=torch.float32),
                observed_mask=torch.tensor(observed_mask, dtype=torch.bool),
                eval_mask=torch.tensor(~observed_mask, dtype=torch.bool),
                reservoir_mask=torch.isin(
                    torch.arange(num_nodes),
                    torch.tensor(reservoir_indices, dtype=torch.long),
                ),
                scenario_id=successful_scenarios,
                hour=hour_idx,
                mask_ratio=mask_ratio,
            )
            dataset.append(data)

        successful_scenarios += 1
        if successful_scenarios % 10 == 0:
            print(f"Completed {successful_scenarios}/{num_scenarios} scenarios ({len(dataset)} graphs)")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save(dataset, output_path)
    print(f"Saved {len(dataset)} PyTorch Geometric Data objects to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate WNTR/EPANET PyG dataset with node masking.")
    parser.add_argument("--inp", type=str, required=True, help="Path to EPANET .inp file")
    parser.add_argument("--out", type=str, default="data/water_scenarios.pt", help="Output .pt file path")
    parser.add_argument("--scenarios", type=int, default=100, help="Number of 24-hour scenarios")
    parser.add_argument("--mask_ratio", type=float, default=0.75, choices=[0.50, 0.75, 0.90], help="Fraction of non-reservoir nodes to mask")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    generate_dataset(
        inp_path=args.inp,
        output_path=args.out,
        num_scenarios=args.scenarios,
        mask_ratio=args.mask_ratio,
        seed=args.seed,
    )