import torch

def apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens, mask_token_id):
    masked_ids = token_ids.clone()
    labels = torch.full_like(token_ids, -100)

    mask_condition = mask_positions & (replace_probs < 0.8)
    random_condition = mask_positions & (replace_probs >= 0.8) & (replace_probs < 0.9)

    masked_ids[mask_condition] = mask_token_id
    masked_ids[random_condition] = random_tokens[random_condition]

    labels[mask_positions] = token_ids[mask_positions]

    return {
        "masked_ids": masked_ids,
        "labels": labels
    }