import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Reference MOE - https://github.com/jSwords91/mixture-of-experts/blob/main/moe.py
"""

class _MaskExpert(nn.Module):
    def __init__(self, d_in: int, h: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h),
            nn.GELU(),
            nn.Linear(h, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _MaskRouter(nn.Module):
    def __init__(self, d_in: int, num_experts: int, k: int):
        super().__init__()
        assert k <= num_experts, "K must be <= N"
        self.num_experts = num_experts
        self.k = k
        self.gate = nn.Linear(d_in, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        logits = self.gate(x)  # (M, N)
        scores = F.softmax(logits, dim=-1)
        _, topk_indices = torch.topk(scores, self.k, dim=-1)  # (M, K)

        dispatch_mask = torch.zeros_like(scores)
        dispatch_mask.scatter_(1, topk_indices, 1.0)

        load = dispatch_mask.sum(dim=0)  # (N,)
        importance = scores.sum(dim=0)  # (N,)
        M, N = scores.shape
        aux_loss = (importance * load).sum() * N / (M ** 2)

        return scores, aux_loss, topk_indices


class ReferenceMoE(nn.Module):
    """Plug-and-play adaptation of the boolean-mask / ModuleList MoE variant."""

    def __init__(self, D_in: int, D_out: int, N: int, K: int, H: int):
        super().__init__()
        self.D_in = D_in
        self.D_out = D_out
        self.N = N
        self.K = K
        self.H = H

        self.router = _MaskRouter(D_in, N, K)
        self.experts = nn.ModuleList([_MaskExpert(D_in, H, D_out) for _ in range(N)])

    def forward(self, X: torch.Tensor):
        M, D_in = X.shape
        K, N, D_out = self.K, self.N, self.D_out

        scores, aux_loss, topk_indices = self.router(X)
        topk_scores = torch.gather(scores, 1, topk_indices)  # (M, K)

        flat_inputs = X.unsqueeze(1).expand(M, K, D_in).reshape(M * K, D_in)
        flat_scores = topk_scores.reshape(M * K, 1)
        flat_expert_ids = topk_indices.reshape(M * K)

        all_outputs = torch.zeros((M * K, D_out), dtype=X.dtype, device=X.device)
        expert_counts = torch.zeros(N, dtype=torch.float32, device=X.device)

        for i, expert in enumerate(self.experts):
            expert_mask = flat_expert_ids == i
            count = expert_mask.sum()
            expert_counts[i] = count.float()
            if count > 0:
                all_outputs[expert_mask] = expert(flat_inputs[expert_mask])

        weighted = (all_outputs * flat_scores).view(M, K, D_out)
        Y = weighted.sum(dim=1)  # (M, D_out)

        mean_load = expert_counts.mean()
        std_load = expert_counts.std()
        cv = (std_load / (mean_load + 1e-8)).item()

        return Y, aux_loss, cv, expert_counts