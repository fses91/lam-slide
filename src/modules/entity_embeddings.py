from typing import Optional

import torch
import torch.nn as nn


class EntityEmbeddingV3(nn.Module):
    # TODO: make the entity ids a parameter instead of created in this module

    n_entity_embeddings: int
    embedding_dim: int
    max_norm: Optional[float] = None

    def __init__(self, n_entiy_embeddings, embedding_dim, max_norm: Optional[float] = None):
        super().__init__()
        self.n_entity_embeddings = n_entiy_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm

        self.embedding = nn.Embedding(n_entiy_embeddings, embedding_dim, max_norm=max_norm)

    def forward(self, batch_size, seq_len, device, deterministic=False):
        if seq_len > self.n_entity_embeddings:
            raise ValueError(
                f"seq_len ({seq_len}) should be less than n_entity_embeddings ({self.n_entity_embeddings})"
            )

        if deterministic:
            indices = torch.arange(seq_len, device=device)
            indices = indices.unsqueeze(0).repeat(batch_size, 1)
        else:
            indices = torch.rand(batch_size, self.n_entity_embeddings, device=device).argsort(
                dim=1
            )[:, :seq_len]
        return self.embedding(indices)
