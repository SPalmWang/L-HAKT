from typing import Dict, List

import torch


def kt_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("Cannot collate empty batch")
    max_len = max(item["input_q"].numel() for item in batch)
    out: Dict[str, torch.Tensor] = {}
    for key in ("input_q", "input_correct", "input_concept", "target_q", "target_concept", "target_correct"):
        dtype = batch[0][key].dtype
        pad = torch.zeros(len(batch), max_len, dtype=dtype)
        for i, item in enumerate(batch):
            n = item[key].numel()
            pad[i, :n] = item[key]
        out[key] = pad
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, item in enumerate(batch):
        mask[i, : item["input_q"].numel()] = True
    out["mask"] = mask
    return out
