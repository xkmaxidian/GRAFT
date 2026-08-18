from __future__ import annotations

from pathlib import Path
from typing import Optional

import dgl
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import trange
from timeit import default_timer as timer
from collections import OrderedDict
from .GNN import Args, CCA_SSG
from .utils import random_aug, build_spatial_graph


def train_seq(graphs, args: Args, model: CCA_SSG):
    model = model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr1, weight_decay=args.wd1)
    loss_log = []
    time_now = timer()

    t = trange(args.epochs, desc="", leave=True, position=0)
    for _ in t:
        model.train()
        optimizer.zero_grad()
        loss = None

        for _, graph, feat in graphs:
            with torch.no_grad():
                n = graph.number_of_nodes()
                graph1, feat1 = random_aug(graph, feat, args.dfr, args.der)
                graph2, feat2 = random_aug(graph, feat, args.dfr, args.der)
                graph1 = dgl.add_self_loop(dgl.remove_self_loop(graph1))
                graph2 = dgl.add_self_loop(dgl.remove_self_loop(graph2))

            z1, z2 = model(graph1, feat1, graph2, feat2)
            c = torch.mm(z1.T, z2) / n
            c1 = torch.mm(z1.T, z1) / n
            c2 = torch.mm(z2.T, z2) / n
            loss_inv = -torch.diagonal(c).sum()
            identity = torch.eye(c.size(0), device=args.device)
            loss_dec1 = (identity - c1).pow(2).sum()
            loss_dec2 = (identity - c2).pow(2).sum()
            cur_loss = loss_inv + args.lambd * (loss_dec1 + loss_dec2)
            loss = cur_loss if loss is None else loss + cur_loss

        loss.backward()
        optimizer.step()
        loss_log.append(float(loss.detach().cpu()))
        time_step = timer() - time_now
        time_now += time_step
        t.set_description(f"Loss: {loss_log[-1]:.3f} step time={time_step:.3f}s")
        t.refresh()

    model.eval()
    with torch.no_grad():
        embed_dict = OrderedDict()
        for name, graph, feat in graphs:
            embed_dict[name] = model.get_embedding(graph, feat)
    return embed_dict, loss_log, model


def feature_extract(
    coords_raw: dict[str, np.ndarray],
    exp_dict: dict[str, np.ndarray],
    output_path: Optional[str | Path] = None,
    args: Optional[Args] = None,
    graph_strategy: str = "convex",
    knn_k: int = 8,
    if_plot: bool = False,
) -> dict[str, torch.Tensor]:
    """Train standalone CAST-style embeddings for multiple slices."""

    if output_path is not None:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

    if args is None:
        args = Args()

    samples = list(exp_dict.keys())
    inputs = []
    for sample in samples:
        graph = build_spatial_graph(coords_raw[sample], strategy=graph_strategy, k=knn_k, device=args.device)
        feat = torch.as_tensor(exp_dict[sample], dtype=torch.float32, device=args.device)
        inputs.append((sample, graph, feat))

        if if_plot:
            coords = np.asarray(coords_raw[sample])
            plt.figure(figsize=(5, 5))
            plt.scatter(coords[:, 0], coords[:, 1], s=1)
            plt.axis("equal")
            plt.axis("off")
            plt.tight_layout()
            # plt.savefig(output_path / f"spatial_graph_input_{sample}.png", dpi=180)
            plt.close()

    in_dim = inputs[0][-1].shape[-1]
    model = CCA_SSG(
        in_dim=in_dim,
        encoder_dim=args.encoder_dim,
        n_layers=args.n_layers,
        use_encoder=args.use_encoder,
    )
    embed_dict, loss_log, model = train_seq(inputs, args=args, model=model)
    # torch.save(embed_dict, output_path / "standalone_cast_embed_dict.pt")
    # torch.save(loss_log, output_path / "standalone_cast_loss_log.pt")
    return embed_dict
