import torch
import torch.nn as nn
from dataclasses import dataclass, field
from dgl.nn import GCN2Conv


@dataclass
class Args:
    """Training parameters for the standalone CAST-style feature extractor."""

    gpu: int = 0
    epochs: int = 200
    lr1: float = 1e-3
    wd1: float = 0.0
    lambd: float = 1e-3
    n_layers: int = 9
    der: float = 0.5
    dfr: float = 0.3
    encoder_dim: int = 128
    use_encoder: bool = True
    device: str = field(init=False)

    def __post_init__(self) -> None:
        if self.gpu != -1 and torch.cuda.is_available():
            self.device = f"cuda:{self.gpu}"
        else:
            self.device = "cpu"


def standardize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0).clamp(eps)


class Encoder(nn.Module):
    def __init__(self, in_dim: int, encoder_dim: int):
        super().__init__()
        self.layer = nn.Linear(in_dim, encoder_dim, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.layer(x))


class GCNII(nn.Module):
    def __init__(self, in_dim: int, encoder_dim: int, n_layers: int, use_encoder: bool = True):
        super().__init__()
        self.n_layers = n_layers
        self.use_encoder = use_encoder
        if use_encoder:
            self.encoder = Encoder(in_dim, encoder_dim)
            self.hid_dim = encoder_dim
        else:
            self.hid_dim = in_dim
        self.relu = nn.ReLU()
        self.convs = nn.ModuleList(
            [GCN2Conv(self.hid_dim, i + 1, alpha=0.1, lambda_=1.0, activation=None) for i in range(n_layers)]
        )

    def forward(self, graph, x: torch.Tensor) -> torch.Tensor:
        if self.use_encoder:
            x = self.encoder(x)
        feat0 = x
        for conv in self.convs:
            x = self.relu(conv(graph, x, feat0))
        return x


class CCA_SSG(nn.Module):
    def __init__(self, in_dim: int, encoder_dim: int, n_layers: int, use_encoder: bool = True):
        super().__init__()
        self.backbone = GCNII(in_dim, encoder_dim, n_layers, use_encoder=use_encoder)

    def get_embedding(self, graph, feat: torch.Tensor) -> torch.Tensor:
        out = self.backbone(graph, feat)
        return out.detach()

    def forward(self, graph1, feat1: torch.Tensor, graph2, feat2: torch.Tensor):
        h1 = self.backbone(graph1, feat1)
        h2 = self.backbone(graph2, feat2)
        return standardize(h1), standardize(h2)
