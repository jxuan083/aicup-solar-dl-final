"""Photo encoder shared by the atlas and offline upload builder."""
import torch


@torch.no_grad()
def encode(images, proc, model, device):
    tokens = model(**proc(images=images, return_tensors="pt").to(device)).last_hidden_state
    features = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1)
    return torch.nn.functional.normalize(features, dim=1).cpu().numpy()
