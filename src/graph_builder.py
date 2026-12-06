import torch
from torch_geometric.data import Data
import wntr

# 1. Load the network and run the EPANET simulation
wn = wntr.network.WaterNetworkModel("data/Net3.inp")
sim = wntr.sim.EpanetSimulator(wn)
results = sim.run_sim()

# Pick one snapshot in time (e.g., 5 hours = 18,000 seconds)
t = 5 * 3600

# 2. Give every node a number ID (0, 1, 2, ...) so PyTorch can track them
node_names = wn.node_name_list
node_to_idx = {name: i for i, name in enumerate(node_names)}

# 3. Build Node Features (x) and Node Targets (y_pressure)
node_features = []
node_pressures = []

for name in node_names:
    node = wn.get_node(name)
    # Use getattr with default 0.0 because reservoirs don't have an 'elevation' attribute
    elevation = getattr(node, "elevation", 0.0)
    demand = results.node["demand"].loc[t, name]
    pressure = results.node["pressure"].loc[t, name]

    node_features.append([elevation, demand])
    node_pressures.append([pressure])

x = torch.tensor(node_features, dtype=torch.float)
y_pressure = torch.tensor(node_pressures, dtype=torch.float)

# 4. Build Edges (edge_index), Edge Features (edge_attr), and Flow Targets (y_flow)
edge_sources = []
edge_targets = []
edge_features = []
edge_flows = []

for link_name in wn.link_name_list:
    link = wn.get_link(link_name)
    u = node_to_idx[link.start_node_name]
    v = node_to_idx[link.end_node_name]

    # Safely grab pipe specs (pumps/valves default to 0.0 if they lack these)
    length = getattr(link, "length", 0.0)
    diameter = getattr(link, "diameter", 0.0)
    roughness = getattr(link, "roughness", 0.0)
    flow = results.link["flowrate"].loc[t, link_name]

    # Forward direction: u -> v
    edge_sources.append(u)
    edge_targets.append(v)
    edge_features.append([length, diameter, roughness])
    edge_flows.append([flow])

    # Reverse direction: v -> u (flow is negative going the opposite way)
    edge_sources.append(v)
    edge_targets.append(u)
    edge_features.append([length, diameter, roughness])
    edge_flows.append([-flow])

edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
edge_attr = torch.tensor(edge_features, dtype=torch.float)
y_flow = torch.tensor(edge_flows, dtype=torch.float)

# 5. Bundle everything into one PyTorch Geometric Data object
graph = Data(
    x=x,
    edge_index=edge_index,
    edge_attr=edge_attr,
    y_pressure=y_pressure,
    y_flow=y_flow,
)

print("Successfully built PyG graph!")
print(graph)