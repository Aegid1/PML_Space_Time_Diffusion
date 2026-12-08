"""Cubic spline with fixed endpoints, used to parameterize spacetime curves."""
from typing import Optional

import torch
from torch import nn


# Source: spacetime-geometry@1cbc54f (curves.py)
# Minimal fixes from upstream: fixed second-derivative row [0, 0, 2, 6*t],
# torch.linalg.svd(..., full_matrices=True), and t.device in eval_polynomials.
class CubicSpline(nn.Module):
    def __init__(
        self,
        begin: torch.Tensor,
        end: torch.Tensor,
        num_nodes: int = 5,
        requires_grad: bool = True,
        basis: Optional[torch.Tensor] = None,
        params: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._num_nodes = num_nodes
        # Convention: begin and end share shape (D,) or (B, D).
        _begin = begin.detach().view(1, -1) if begin.ndim == 1 else begin.detach()  # (1, D) or (B, D)
        _end = end.detach().view(1, -1) if end.ndim == 1 else end.detach()  # (1, D) or (B, D)

        self.register_buffer("begin", _begin)
        self.register_buffer("end", _end)
        if basis is None:
            basis = self.compute_basis(num_edges=num_nodes - 1).to(self.begin.device)
        self.register_buffer("basis", basis)

        if params is None:
            params = torch.zeros(
                self.begin.shape[0],
                self.basis.shape[1],
                self.begin.shape[1],
                dtype=self.begin.dtype,
                device=self.begin.device,
            )
        elif params.ndim == 2:
            params = params.unsqueeze(0)  # (1, num_basis, D)

        if requires_grad:
            self.register_parameter("params", nn.Parameter(params))
        else:
            self.register_buffer("params", params)

    def compute_basis(self, num_edges) -> torch.Tensor:
        with torch.no_grad():
            t = torch.linspace(0, 1, num_edges + 1, dtype=self.begin.dtype)[1:-1]
            end_points = torch.zeros(2, 4 * num_edges, dtype=self.begin.dtype)
            end_points[0, 0] = 1.0
            end_points[1, -4:] = 1.0

            zeroth = torch.zeros(num_edges - 1, 4 * num_edges, dtype=self.begin.dtype)
            first = torch.zeros_like(zeroth)
            second = torch.zeros_like(zeroth)
            for i, knot in enumerate(t):
                si = 4 * i
                rows = (
                    (zeroth, [1.0, knot, knot**2, knot**3]),
                    (first, [0.0, 1.0, 2.0 * knot, 3.0 * knot**2]),
                    (second, [0.0, 0.0, 2.0, 6.0 * knot]),
                )
                for mat, poly in rows:
                    fill = torch.tensor(poly, dtype=self.begin.dtype)
                    mat[i, si : si + 4] = fill
                    mat[i, si + 4 : si + 8] = -fill

            constraints = torch.cat((end_points, zeroth, first, second))
            _, S, Vh = torch.linalg.svd(constraints, full_matrices=True)
            return Vh[S.numel() :].T

    def get_coefficients(self) -> torch.Tensor:
        coeffs = self.basis.unsqueeze(0).expand(self.params.shape[0], -1, -1).bmm(self.params)  # (B, 4 * num_edges, D)
        B, num_coeffs, D = coeffs.shape
        return coeffs.view(B, num_coeffs // 4, 4, D)  # (B, num_edges, 4, D)

    def eval_polynomials(self, t: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        B, num_edges, degree, _ = coeffs.shape
        idx = torch.floor(t * num_edges).clamp(0, num_edges - 1).long()
        power = torch.arange(degree, dtype=t.dtype, device=t.device)
        tpow = t.unsqueeze(-1).pow(power)  # (B, T, degree)
        coeffs_idx = coeffs[torch.arange(B, device=t.device)[:, None], idx]
        return (tpow.unsqueeze(-1) * coeffs_idx).sum(dim=2)  # (B, T, D)

    def eval_straight_line(self, t: torch.Tensor) -> torch.Tensor:
        return torch.lerp(self.begin.unsqueeze(1), self.end.unsqueeze(1), t.unsqueeze(-1))  # (B, T, D)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        coeffs = self.get_coefficients()
        no_batch = t.ndim == 1
        if no_batch:
            t = t.expand(coeffs.shape[0], -1)
        retval = self.eval_polynomials(t, coeffs) + self.eval_straight_line(t)
        return retval.squeeze(0) if no_batch and retval.shape[0] == 1 else retval  # (T, D) or (B, T, D)
