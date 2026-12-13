import torch

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor, token_embeddings: torch.Tensor, position_embeddings: torch.Tensor, segment_embeddings: torch.Tensor) -> torch.Tensor:
  ids = token_embeddings[token_ids]
  pos_emb = position_embeddings[:token_ids.shape[1]]
  seg_emb = segment_embeddings[segment_ids]

  return ids + pos_emb + seg_emb