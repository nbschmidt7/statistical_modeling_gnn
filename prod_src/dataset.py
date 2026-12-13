from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class StaticGraphBatch:
    """Lightweight drop-in replacement for a collated PyG Batch on static topology."""
    x: torch.Tensor                  # [B*785, 8]
    edge_index: torch.Tensor         # [2, B*1818]
    edge_attr: torch.Tensor          # [B*1818, 5]
    y_node: torch.Tensor             # [B*785, 3]
    y_edge: torch.Tensor             # [B*1818, 1]
    forward_edge_mask: torch.Tensor  # [B*1818]
    open_pipe_mask: torch.Tensor     # [B*909]
    num_graphs: int


class StaticGraphBatchLoader:
    """
    Direct tensor batching for fixed-topology water networks.
    Pre-tiles edge_index and static node/edge features once per batch size on
    device, slicing only the dynamic tensors each step (no PyG Data collation).
    """

    def __init__(
        self,
        tensors_payload: dict,
        graph_meta: dict,
        split: str,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        stride: int = 1,
    ):
        start_idx, end_idx = graph_meta["split_indices"][split]
        self.indices = torch.arange(start_idx, end_idx, stride, dtype=torch.long)
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.stride = stride

        # Keep full-year dynamic tensors on CPU; slice and transfer per batch
        self.dyn_node_norm = tensors_payload["dyn_node_norm"]    # [T, 785, 3]
        self.dyn_edge_norm = tensors_payload["dyn_edge_norm"]    # [T, 909, 1]
        self.open_pipe_mask = tensors_payload["open_pipe_mask"]  # [T, 909]

        self.static_node_norm = tensors_payload["static_node_norm"]        # [785, 4]
        static_e = tensors_payload["static_edge_norm"]                     # [909, 3]
        self.static_edge_bi = torch.cat([static_e, static_e], dim=0)       # [1818, 3]

        self.bi_edge_index = graph_meta["bi_edge_index"]                   # [2, 1818]
        self.forward_edge_mask = graph_meta["forward_edge_mask"]           # [1818]

        self.num_nodes = self.static_node_norm.size(0)       # 785
        self.num_links = static_e.size(0)                    # 909
        self.num_bi_edges = self.static_edge_bi.size(0)      # 1818

        # Cache pre-tiled static tensors on device (at most 2 entries: full & tail batch)
        self._static_cache = {}

    @property
    def num_snapshots(self) -> int:
        return self.indices.numel()

    def __len__(self) -> int:
        return (self.indices.numel() + self.batch_size - 1) // self.batch_size

    def _get_tiled_static(self, B: int):
        if B not in self._static_cache:
            offsets = torch.arange(B, dtype=torch.long) * self.num_nodes
            edge_index_b = (
                (self.bi_edge_index.unsqueeze(0) + offsets.view(B, 1, 1))
                .permute(1, 0, 2)
                .contiguous()
                .view(2, B * self.num_bi_edges)
                .to(self.device)
            )
            fwd_mask_b = self.forward_edge_mask.repeat(B).to(self.device)
            static_node_b = self.static_node_norm.repeat(B, 1).to(self.device)
            static_edge_b = self.static_edge_bi.repeat(B, 1).to(self.device)
            obs_node_b = torch.ones((B * self.num_nodes, 1), dtype=torch.float32, device=self.device)
            obs_edge_b = torch.ones((B * self.num_bi_edges, 1), dtype=torch.float32, device=self.device)

            self._static_cache[B] = (
                edge_index_b,
                fwd_mask_b,
                static_node_b,
                static_edge_b,
                obs_node_b,
                obs_edge_b,
            )
        return self._static_cache[B]

    def __iter__(self):
        if self.shuffle:
            perm = self.indices[torch.randperm(self.indices.numel())]
        else:
            perm = self.indices

        for start in range(0, perm.numel(), self.batch_size):
            batch_idx = perm[start : start + self.batch_size]
            B = batch_idx.numel()

            (
                edge_index_b,
                fwd_mask_b,
                static_node_b,
                static_edge_b,
                obs_node_b,
                obs_edge_b,
            ) = self._get_tiled_static(B)

            # Slice dynamic tensors and transfer to device
            yn = (
                self.dyn_node_norm[batch_idx]
                .to(self.device)
                .reshape(B * self.num_nodes, 3)
            )
            ye_fwd = self.dyn_edge_norm[batch_idx].to(self.device)  # [B, 909, 1]
            ye_bi = torch.cat([ye_fwd, -ye_fwd], dim=1).reshape(B * self.num_bi_edges, 1)
            open_pipe = (
                self.open_pipe_mask[batch_idx]
                .to(self.device)
                .reshape(B * self.num_links)
            )

            x = torch.cat([yn, static_node_b, obs_node_b], dim=-1)
            edge_attr = torch.cat([ye_bi, static_edge_b, obs_edge_b], dim=-1)

            yield StaticGraphBatch(
                x=x,
                edge_index=edge_index_b,
                edge_attr=edge_attr,
                y_node=yn,
                y_edge=ye_bi,
                forward_edge_mask=fwd_mask_b,
                open_pipe_mask=open_pipe,
                num_graphs=B,
            )


class MaskCurriculumSampler:
    """
    Samples node masks (785 nodes) and pipe-only masks (905 pipes).
    The 1 pump and 3 PRVs stay unmasked (known inputs) and are never inferred.
    Masks are mirrored onto reverse edges [909:1818] to prevent -Q leakage.
    """

    def __init__(
        self,
        pipe_mask: torch.Tensor,
        num_nodes: int = 785,
        varying: bool = False,
        max_epochs: int = 100,
        tau_start: float = 2.0,
        tau_end: float = 0.6,
    ):
        self.num_nodes = num_nodes
        self.num_links = pipe_mask.numel()             # 909
        self.pipe_indices = torch.where(pipe_mask)[0]  # 905 pipe indices
        self.num_pipes = self.pipe_indices.numel()     # 905

        # True ONLY on the 905 forward pipes; False on pump, PRVs, and all reverse edges
        self.infer_pipe_mask_1 = torch.cat(
            [pipe_mask.bool(), torch.zeros_like(pipe_mask, dtype=torch.bool)], dim=0
        )  # [1818]

        self.varying = varying
        self.max_epochs = max_epochs
        self.tau_start = tau_start
        self.tau_end = tau_end

        self.node_tiers = [0.50, 0.60, 0.70, 0.80, 0.90, 0.9578]
        self.pipe_tiers = [0.70, 0.80, 0.90, 0.95, 0.99, 0.9967]

    def _get_tier_probs(self, epoch: int):
        t = min(epoch / max(1.0, 0.85 * self.max_epochs), 1.0)
        tiers = np.arange(len(self.node_tiers), dtype=np.float64)
        mu = t * (len(self.node_tiers) - 1)
        tau = self.tau_start + t * (self.tau_end - self.tau_start)
        logits = -((tiers - mu) ** 2) / tau
        logits -= np.max(logits)
        probs = np.exp(logits)
        return probs / probs.sum()

    def sample_masks(self, epoch: int, device: torch.device, generator=None):
        if not self.varying:
            n_rate, p_rate = 0.9578, 0.9967
        else:
            tier_idx = np.random.choice(len(self.node_tiers), p=self._get_tier_probs(epoch))
            n_rate = self.node_tiers[tier_idx]
            p_rate = self.pipe_tiers[tier_idx]

        n_masked = int(round(self.num_nodes * n_rate))
        p_masked = int(round(self.num_pipes * p_rate))

        node_mask_1 = torch.zeros(self.num_nodes, dtype=torch.bool, device=device)
        node_perm = torch.randperm(self.num_nodes, device=device, generator=generator)
        node_mask_1[node_perm[:n_masked]] = True

        link_mask_909 = torch.zeros(self.num_links, dtype=torch.bool, device=device)
        pipe_perm = torch.randperm(self.num_pipes, device=device, generator=generator)
        chosen_pipes = self.pipe_indices.to(device)[pipe_perm[:p_masked]]
        link_mask_909[chosen_pipes] = True

        edge_mask_bi = torch.cat([link_mask_909, link_mask_909], dim=0)
        return node_mask_1, edge_mask_bi


def apply_sensor_masks(batch, node_mask_1, edge_mask_bi, infer_pipe_mask_1):
    B = batch.num_graphs
    node_mask = node_mask_1.repeat(B)
    edge_mask = edge_mask_bi.repeat(B)
    infer_pipe_mask = infer_pipe_mask_1.to(batch.x.device).repeat(B)

    x_in = batch.x.clone()
    e_in = batch.edge_attr.clone()

    x_in[node_mask, :3] = 0.0
    e_in[edge_mask, 0] = 0.0

    x_in[:, -1] = (~node_mask).float()
    e_in[:, -1] = (~edge_mask).float()

    return x_in, e_in, node_mask, edge_mask, infer_pipe_mask