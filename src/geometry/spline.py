"""Cubic spline with fixed endpoints, used to parameterize spacetime curves."""
import torch
from torch import nn


# Source: spacetime-geometry@1cbc54f (curves.py)
# Minimal fixes from upstream: fixed second-derivative row [0, 0, 2, 6*t],
# torch.linalg.svd(..., full_matrices=True), and t.device in forward.
class CubicSpline(nn.Module):
    def __init__(self, begin: torch.Tensor, end: torch.Tensor, num_nodes: int = 5) -> None:
        super().__init__()
        self.register_buffer("begin", begin.detach())
        self.register_buffer("end", end.detach())
        basis = self.compute_basis(num_nodes - 1).to(self.begin.device)
        self.register_buffer("basis", basis)
        self.params = nn.Parameter(
            torch.zeros(basis.shape[1], len(self.begin), dtype=self.begin.dtype, device=self.begin.device)
        )

    def compute_basis(self, num_edges: int) -> torch.Tensor:
        with torch.no_grad():
            dtype = self.begin.dtype
            knots = torch.linspace(0, 1, num_edges + 1, dtype=dtype)[1:-1]
            end_points = torch.zeros(2, 4 * num_edges, dtype=dtype)
            end_points[0, 0] = 1.0
            end_points[1, -4:] = 1.0

            zeroth = torch.zeros(num_edges - 1, 4 * num_edges, dtype=dtype)
            first = torch.zeros_like(zeroth)
            second = torch.zeros_like(zeroth)
            for i, knot in enumerate(knots):
                si = 4 * i
                rows = (
                    (zeroth, [1.0, knot, knot**2, knot**3]),
                    (first, [0.0, 1.0, 2.0 * knot, 3.0 * knot**2]),
                    (second, [0.0, 0.0, 2.0, 6.0 * knot]),
                )
                for mat, poly in rows:
                    fill = torch.tensor(poly, dtype=dtype)
                    mat[i, si : si + 4] = fill
                    mat[i, si + 4 : si + 8] = -fill

            constraints = torch.cat((end_points, zeroth, first, second))
            _, singular_values, vh = torch.linalg.svd(constraints, full_matrices=True)
            return vh[singular_values.numel() :].T

    def get_coefficients(self) -> torch.Tensor:
        return (self.basis @ self.params).view(-1, 4, len(self.begin))  # (num_edges, 4, D)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        coeffs = self.get_coefficients()
        num_edges = coeffs.shape[0]
        idx = torch.floor(t * num_edges).clamp(0, num_edges - 1).long()
        tpow = t.unsqueeze(-1).pow(torch.arange(4, dtype=t.dtype, device=t.device))
        poly = (tpow.unsqueeze(-1) * coeffs[idx]).sum(dim=1)
        chord = torch.lerp(self.begin.unsqueeze(0), self.end.unsqueeze(0), t.unsqueeze(-1))
        return poly + chord