import torch
import torch.nn as nn


class HydraulicPhysicsLoss(nn.Module):
    """
    Computes three hydraulic physics residuals for WaterNetworkGNN predictions:
      1. Bidirectional flow symmetry: q_{u->v} + q_{v->u} = 0
      2. Head-pressure consistency:   head - pressure - elevation = 0 (non-reservoirs)
      3. Nodal mass conservation:     net_inflow - demand = 0 (junctions)
    """

    def __init__(self, w_sym=1.0, w_head=1.0, w_mass=100.0):
        super().__init__()
        self.w_sym = w_sym
        self.w_head = w_head
        self.w_mass = w_mass

    def forward(self, pred_node, pred_edge, edge_index, raw_elevation, is_junction, is_reservoir):
        """
        Args:
            pred_node:     [N, 3] -> [pressure, head, demand]
            pred_edge:     [E, 1] -> directional pipe flows
            edge_index:    [2, E] -> [src, dst]
            raw_elevation: [N]    -> unnormalized node elevations
            is_junction:   [N]    -> boolean mask (True for junctions)
            is_reservoir:  [N]    -> boolean mask (True for reservoirs)
        """
        # 1. Flow Symmetry Loss (even edges = forward, odd edges = reverse)
        q_fwd = pred_edge[0::2]
        q_rev = pred_edge[1::2]
        loss_sym = torch.mean((q_fwd + q_rev) ** 2)

        # 2. Head-Pressure Consistency Loss (h = p + elevation)
        pred_pressure = pred_node[:, 0]
        pred_head = pred_node[:, 1]
        non_res = ~is_reservoir
        head_residual = pred_head[non_res] - pred_pressure[non_res] - raw_elevation[non_res]
        loss_head = torch.mean(head_residual ** 2)

        # 3. Nodal Mass Conservation Loss (sum of incoming flows - demand = 0)
        num_nodes = pred_node.size(0)
        dst = edge_index[1]
        net_inflow = torch.zeros(num_nodes, device=pred_edge.device, dtype=pred_edge.dtype)
        net_inflow.index_add_(0, dst, pred_edge.squeeze(-1))

        pred_demand = pred_node[:, 2]
        mass_residual = net_inflow[is_junction] - pred_demand[is_junction]
        loss_mass = torch.mean(mass_residual ** 2)

        total_physics = (
            self.w_sym * loss_sym
            + self.w_head * loss_head
            + self.w_mass * loss_mass
        )

        return total_physics, {
            "sym": loss_sym.item(),
            "head": loss_head.item(),
            "mass": loss_mass.item(),
        }


# ==========================================
# SANITY CHECK ON EPANET GROUND TRUTH
# ==========================================
if __name__ == "__main__":
    g = torch.load("data/scenarios_mask75.pt", weights_only=False)[0]
    phys_fn = HydraulicPhysicsLoss()

    raw_elev = g.x[:, 3]
    is_junc = g.x[:, 4] == 1.0
    is_res = g.reservoir_mask

    total, parts = phys_fn(g.y, g.edge_y, g.edge_index, raw_elev, is_junc, is_res)
    print("EPANET Ground-Truth Physics Check (all should be ~0.0):")
    print(f"  Symmetry residual: {parts['sym']:.8f}")
    print(f"  Head residual:     {parts['head']:.8f}")
    print(f"  Mass residual:     {parts['mass']:.8f}")