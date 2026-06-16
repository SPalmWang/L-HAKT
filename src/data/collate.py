from typing import Dict, List

import torch


def kt_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("Cannot collate empty batch")
    pad_to_len = int(batch[0].get("_pad_to_len", 0) or 0)
    pad_left = str(batch[0].get("_pad_side", "right")) == "left"
    max_len = max(max(item["input_q"].numel() for item in batch), pad_to_len)
    out: Dict[str, torch.Tensor] = {}
    for key in ("input_q", "input_correct", "input_concept", "target_q", "target_concept", "target_correct", "source_id"):
        dtype = batch[0][key].dtype
        pad = torch.zeros(len(batch), max_len, dtype=dtype)
        for i, item in enumerate(batch):
            n = item[key].numel()
            offset = max_len - n if pad_left else 0
            pad[i, offset:offset + n] = item[key]
        out[key] = pad
    for key in ("history_features", "skill_state_features"):
        if key not in batch[0]:
            continue
        dtype = batch[0][key].dtype
        feat_dim = batch[0][key].size(-1)
        pad = torch.zeros(len(batch), max_len, feat_dim, dtype=dtype)
        for i, item in enumerate(batch):
            n = item[key].size(0)
            offset = max_len - n if pad_left else 0
            pad[i, offset:offset + n] = item[key]
        out[key] = pad
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["input_q"].numel()
        offset = max_len - n if pad_left else 0
        mask[i, offset:offset + n] = True
    out["mask"] = mask
    return out
