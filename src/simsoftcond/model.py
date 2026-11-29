"""The 4-level U-Net with a 2x PixelShuffle head used by the published checkpoints.

Module names and layer order are identical to the training code (uit-sim src/model.py,
UNetSR), so a training state_dict loads with strict=True."""
import hashlib

import torch
import torch.nn as nn

WEIGHTS_FORMAT = "sim-softcond-weights-v1"


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SRHead(nn.Module):
    def __init__(self, base, scale):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(base, base * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class UNetSR(nn.Module):
    def __init__(self, in_ch=10, base=128, scale=2):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = DoubleConv(in_ch, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.bottleneck = DoubleConv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = DoubleConv(base * 2, base)
        self.sr = SRHead(base, scale)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.d3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], dim=1))
        return self.sr(d1)


def tensor_sha256(state_dict):
    """Hash of the tensor content (sorted keys), the same rule as the training run's
    final_state_hash, so a shipped weights file can be traced to its training run."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k]
        if torch.is_tensor(v):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_weights(path, device="cpu", verify=True):
    """Load a sim-softcond weights file. Returns (model in eval mode, metadata dict).
    weights_only=True: a weights file is tensors, strings and numbers only, so a .pt file from elsewhere cannot run
    code when it is opened."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, MemoryError):
        raise                                   # missing, unreadable or a folder: the access is the problem
    except Exception as e:                      # unpickling refused, corrupt archive, not a torch file
        raise ValueError(f"{path} is not a sim-softcond weights file ({type(e).__name__})") from e
    if not isinstance(blob, dict) or blob.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"{path} is not a {WEIGHTS_FORMAT} file")
    meta = {k: v for k, v in blob.items() if k != "state_dict"}
    sd = blob["state_dict"]
    if verify and tensor_sha256(sd) != meta["tensor_sha256"]:
        raise ValueError(f"{path}: tensor hash does not match its metadata (corrupt file?)")
    if meta["arch"] != "unet":
        raise ValueError(f"unsupported arch {meta['arch']!r}")
    model = UNetSR(in_ch=meta["in_ch"], base=meta["base"], scale=meta["scale"])
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model, meta
