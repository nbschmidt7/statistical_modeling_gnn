import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv


class WaterNetworkGNN(nn.Module):
    """
    Encoder-Processor-Decoder GNN tailored to generate_scenarios.py.
    Inputs:
      - x: [num_nodes, 8]
      - edge_index: [2, num_edges]
      - edge_attr: [num_edges, 5]
    Outputs:
      - pred_node: [num_nodes, 3] -> [pressure, head, demand]
      - pred_edge: [num_edges, 1] -> directional flowrate
    """

    def __init__(
        self,
        node_in_dim=8,
        edge_in_dim=5,
        node_out_dim=3,
        edge_out_dim=1,
        hidden_dim=64,
        num_layers=4,
    ):
        super().__init__()

        # 1. ENCODERS: Map raw physical features to hidden_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 2. PROCESSOR: Message passing across pipes
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # 3. DECODERS: Predict node states and pipe flows
        self.node_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, node_out_dim),
        )

        # Combines start node (64) + end node (64) + pipe features (64) = 192
        self.edge_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, edge_out_dim),
        )

    def forward(self, x, edge_index, edge_attr):
        # Step A: Encode
        h = self.node_encoder(x)
        e = self.edge_encoder(edge_attr)

        # Step B: Pass messages `num_layers` times
        for conv, norm in zip(self.convs, self.norms):
            h_update = conv(h, edge_index, e)
            h = norm(h + h_update)  # Residual connection prevents vanishing gradients
            h = torch.relu(h)

        # Step C: Decode node predictions [num_nodes, 3]
        pred_node = self.node_decoder(h)

        # Step D: Decode edge flow predictions [num_edges, 1]
        src, dst = edge_index
        edge_inputs = torch.cat([h[src], h[dst], e], dim=-1)
        pred_edge = self.edge_decoder(edge_inputs)

        return pred_node, pred_edge