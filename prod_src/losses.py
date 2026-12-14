import torch
import torch.nn as nn


class StagnationCurriculumController:
    """
    Detects validation data-loss stagnation using relative improvement over
    best-so-far since the last curriculum trigger, with a post-trigger cooldown.

    When both physics annealing and weight climbing are enabled (Models 2 & 4),
    interventions alternate on stagnation:
      Stagnation 1 -> unlock mass_balance
      Stagnation 2 -> bump masked weights (1.0 -> 2.0)
      Stagnation 3 -> unlock hazen_williams
      Stagnation 4 -> bump masked weights (2.0 -> 3.0)
      ...and so on, falling back to the remaining active track once one finishes.
    """

    PHYSICS_STAGES = [
        "mass_balance",
        "hazen_williams",
        "pump_head_curve",
        "prv_behavior",
    ]

    def __init__(
        self,
        rel_eps: float = 0.005,          # Require >= 0.5% relative improvement over best
        patience: int = 2,               # Consecutive stagnant epochs before trigger
        cooldown_epochs: int = 2,        # Epochs to settle after each curriculum jump
        min_epoch_start: int = 5,        # Warm-up epochs before any curriculum trigger
        use_physics_annealing: bool = True,
        use_weight_climbing: bool = False,
        max_weight: float = 10.0,
    ):
        self.rel_eps = rel_eps
        self.patience = patience
        self.cooldown_epochs = cooldown_epochs
        self.min_epoch_start = min_epoch_start
        self.use_physics_annealing = use_physics_annealing
        self.use_weight_climbing = use_weight_climbing
        self.max_weight = max_weight

        # Stagnation state (reset after every curriculum jump)
        self.best_val_loss = None
        self.stagnant_epochs = 0
        self.cooldown_remaining = 0

        # Alternating turn tracker: always unlock a physics law first
        self.next_action = "physics"

        # 0 = data loss only; 1..4 = cumulative physics constraints active
        self.physics_stage = 0

        # Masked element weights start at (1.0, 1.0)
        self.w_node_masked = 1.0
        self.w_edge_masked = 1.0

    @property
    def active_physics(self):
        return self.PHYSICS_STAGES[: self.physics_stage]

    def _can_unlock_physics(self) -> bool:
        return (
            self.use_physics_annealing
            and self.physics_stage < len(self.PHYSICS_STAGES)
        )

    def _can_climb_weights(self) -> bool:
        return self.use_weight_climbing and (
            self.w_node_masked < self.max_weight
            or self.w_edge_masked < self.max_weight
        )

    def _select_action(self):
        """Pick next alternating action, falling back if one track is done/disabled."""
        can_phys = self._can_unlock_physics()
        can_weight = self._can_climb_weights()

        if not can_phys and not can_weight:
            return None
        if self.next_action == "physics":
            return "physics" if can_phys else "weight"
        return "weight" if can_weight else "physics"

    def step(self, epoch: int, val_data_loss: float):
        """
        Call once per epoch with UNWEIGHTED validation masked data loss.
        Returns an event tag string (e.g. 'physics:mass_balance', 'weight:2.0')
        if a curriculum jump occurred, otherwise None.
        """
        if epoch < self.min_epoch_start:
            return None

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None

        if self.best_val_loss is None:
            self.best_val_loss = val_data_loss
            self.stagnant_epochs = 0
            return None

        rel_improvement = (self.best_val_loss - val_data_loss) / max(
            self.best_val_loss, 1e-12
        )

        if rel_improvement >= self.rel_eps:
            self.best_val_loss = val_data_loss
            self.stagnant_epochs = 0
            return None

        self.stagnant_epochs += 1
        if self.stagnant_epochs < self.patience:
            return None

        action = self._select_action()
        if action is None:
            return None

        if action == "physics":
            self.physics_stage += 1
            unlocked = self.active_physics[-1]
            self.next_action = "weight"
            event = f"physics:{unlocked}"
            print(
                f"[Epoch {epoch:03d}] Stagnation (rel_improv < {self.rel_eps:.2%}) -> "
                f"Unlocked physics: {unlocked}"
            )
        else:
            self.w_node_masked = min(self.w_node_masked + 1.0, self.max_weight)
            self.w_edge_masked = min(self.w_edge_masked + 1.0, self.max_weight)
            self.next_action = "physics"
            event = f"weight:{self.w_node_masked:.1f}"
            print(
                f"[Epoch {epoch:03d}] Stagnation (rel_improv < {self.rel_eps:.2%}) -> "
                f"Masked weights: node={self.w_node_masked:.1f}, pipe={self.w_edge_masked:.1f}"
            )

        self.best_val_loss = None
        self.stagnant_epochs = 0
        self.cooldown_remaining = self.cooldown_epochs

        return event


class HydraulicPINNLoss(nn.Module):
    """
    Combines:
      - Weighted supervised MSE on nodes [785] and forward pipes [905]
      - Physical un-normalized hydraulic residuals (mass balance, Hazen-Williams,
        pump head curve, and PRV behavior) normalized back to O(1) scale.
    """

    def __init__(
        self,
        graph_meta: dict,
        lambda_mb: float = 1.0,
        lambda_hw: float = 1.0,
        lambda_pump: float = 1.0,
        lambda_prv: float = 1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.lambda_mb = lambda_mb
        self.lambda_hw = lambda_hw
        self.lambda_pump = lambda_pump
        self.lambda_prv = lambda_prv
        self.eps = eps

        self.head_col = graph_meta["head_col"]
        self.demand_col = graph_meta["demand_col"]
        self.node_out_cols = [self.head_col, self.demand_col]

        stats = graph_meta["norm_stats"]
        self.register_buffer("node_mean", stats["node_dyn_mean"][self.node_out_cols].float())  # [2]
        self.register_buffer("node_std", stats["node_dyn_std"][self.node_out_cols].float())    # [2]
        self.register_buffer("edge_mean", stats["edge_dyn_mean"].float())  # [1]
        self.register_buffer("edge_std", stats["edge_dyn_std"].float())    # [1]

        self.register_buffer("junction_mask_1", graph_meta["junction_mask"].bool())  # [785]
        self.register_buffer("pipe_mask_1", graph_meta["pipe_mask"].bool())          # [909]
        self.register_buffer("pump_mask_1", graph_meta["pump_mask"].bool())          # [909]
        self.register_buffer("prv_mask_1", graph_meta["prv_mask"].bool())            # [909]
        self.register_buffer("resistance_1", graph_meta["resistance"].float())       # [909]
        self.register_buffer("pump_a_1", graph_meta["pump_a"].float())               # [1]
        self.register_buffer("pump_b_1", graph_meta["pump_b"].float())               # [1]
        self.register_buffer("pump_c_1", graph_meta["pump_c"].float())               # [1]
        self.register_buffer("prv_setting_1", graph_meta["prv_setting"].float())     # [3]

    def forward(
        self,
        pred_node: torch.Tensor,
        target_node: torch.Tensor,
        pred_edge: torch.Tensor,
        target_edge: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        infer_pipe_mask: torch.Tensor,
        batch,
        controller: StagnationCurriculumController,
    ):
        # 1. Weighted Supervised Data Loss (Normalized Space: [Head, Demand])
        target_node_2 = target_node[:, self.node_out_cols]
        node_weights = torch.where(
            node_mask, controller.w_node_masked, 1.0
        ).unsqueeze(-1)
        loss_node = (node_weights * (pred_node - target_node_2) ** 2).mean()

        pipe_pred = pred_edge[infer_pipe_mask]
        pipe_target = target_edge[infer_pipe_mask]
        pipe_masked = edge_mask[infer_pipe_mask]
        pipe_weights = torch.where(
            pipe_masked, controller.w_edge_masked, 1.0
        ).unsqueeze(-1)
        loss_edge = (pipe_weights * (pipe_pred - pipe_target) ** 2).mean()

        total_loss = loss_node + loss_edge
        loss_dict = {
            "data_node": loss_node.item(),
            "data_edge": loss_edge.item(),
            "mass_balance": 0.0,
            "hazen_williams": 0.0,
            "pump_head_curve": 0.0,
            "prv_behavior": 0.0,
        }

        active = controller.active_physics
        if not active:
            return total_loss, loss_dict

        # 2. Un-normalize Predictions into Physical SI Units
        B = batch.num_graphs
        fwd_mask = batch.forward_edge_mask
        fwd_edge_index = batch.edge_index[:, fwd_mask]
        src, dst = fwd_edge_index

        pred_node_phys = pred_node * self.node_std + self.node_mean
        head_phys = pred_node_phys[:, 0]
        demand_phys = pred_node_phys[:, 1]

        pipe_mask_b = self.pipe_mask_1.repeat(B)
        pred_fwd_q = pred_edge[fwd_mask, 0] * self.edge_std[0] + self.edge_mean[0]
        true_fwd_q = target_edge[fwd_mask, 0] * self.edge_std[0] + self.edge_mean[0]
        eff_q_phys = torch.where(pipe_mask_b, pred_fwd_q, true_fwd_q)

        head_scale = self.node_std[0]
        flow_scale = self.edge_std[0]

        # 3. Annealed Physics Constraints
        if "mass_balance" in active:
            l_mb = self._mass_balance_loss(
                src, dst, eff_q_phys, demand_phys, B, flow_scale
            )
            total_loss = total_loss + self.lambda_mb * l_mb
            loss_dict["mass_balance"] = l_mb.item()

        if "hazen_williams" in active:
            l_hw = self._hazen_williams_loss(
                src, dst, head_phys, eff_q_phys, batch.open_pipe_mask, B, head_scale
            )
            total_loss = total_loss + self.lambda_hw * l_hw
            loss_dict["hazen_williams"] = l_hw.item()

        if "pump_head_curve" in active:
            l_pump = self._pump_head_loss(
                src, dst, head_phys, eff_q_phys, B, head_scale
            )
            total_loss = total_loss + self.lambda_pump * l_pump
            loss_dict["pump_head_curve"] = l_pump.item()

        if "prv_behavior" in active:
            l_prv = self._prv_loss(
                src, dst, head_phys, eff_q_phys, B, head_scale
            )
            total_loss = total_loss + self.lambda_prv * l_prv
            loss_dict["prv_behavior"] = l_prv.item()

        return total_loss, loss_dict

    def _mass_balance_loss(self, src, dst, q_phys, demand_phys, B, flow_scale):
        net_flow = torch.zeros_like(demand_phys)
        net_flow.index_add_(0, dst, q_phys)
        net_flow.index_add_(0, src, -q_phys)

        junc_mask = self.junction_mask_1.repeat(B)
        residual = (net_flow[junc_mask] - demand_phys[junc_mask]) / flow_scale
        return (residual ** 2).mean()

    def _hazen_williams_loss(self, src, dst, head_phys, q_phys, open_pipe_mask, B, head_scale):
        res_b = self.resistance_1.repeat(B)
        open_mask = open_pipe_mask.bool()
        if not open_mask.any():
            return torch.tensor(0.0, device=head_phys.device)

        dh_pred = head_phys[src[open_mask]] - head_phys[dst[open_mask]]
        q_open = q_phys[open_mask]
        dh_hw = res_b[open_mask] * (torch.abs(q_open) + self.eps).pow(0.852) * q_open

        residual = (dh_pred - dh_hw) / head_scale
        return (residual ** 2).mean()

    def _pump_head_loss(self, src, dst, head_phys, q_phys, B, head_scale):
        pump_mask = self.pump_mask_1.repeat(B)
        q_pump = q_phys[pump_mask]
        active = q_pump > 1e-6
        if not active.any():
            return torch.tensor(0.0, device=head_phys.device)

        a = self.pump_a_1.repeat(B)[active]
        b = self.pump_b_1.repeat(B)[active]
        c = self.pump_c_1.repeat(B)[active]

        head_gain_pred = head_phys[dst[pump_mask][active]] - head_phys[src[pump_mask][active]]
        head_gain_curve = a - b * q_pump[active].clamp(min=self.eps).pow(c)

        residual = (head_gain_pred - head_gain_curve) / head_scale
        return (residual ** 2).mean()

    def _prv_loss(self, src, dst, head_phys, q_phys, B, head_scale):
        prv_mask = self.prv_mask_1.repeat(B)
        q_prv = q_phys[prv_mask]
        flowing = q_prv > 1e-6
        if not flowing.any():
            return torch.tensor(0.0, device=head_phys.device)

        h_up = head_phys[src[prv_mask][flowing]]
        h_dn = head_phys[dst[prv_mask][flowing]]
        setting = self.prv_setting_1.repeat(B)[flowing]

        h_dn_target = torch.minimum(h_up, setting)
        residual = (h_dn - h_dn_target) / head_scale
        return (residual ** 2).mean()