# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Training and inference helpers for nnQC (distributed setup, device, scale factor, config instances)."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch
from monai.bundle import ConfigParser




def setup_ddp(rank, world_size):
    print(f"Running DDP diffusion example on rank {rank}/world_size {world_size}.")
    print(f"Initing to IP {os.environ['MASTER_ADDR']}")
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(seconds=36000),
        rank=rank,
        world_size=world_size,
    )  # gloo, nccl
    dist.barrier()
    device = torch.device(f"cuda:{rank}")
    return dist, device


def resolve_torch_device(device):
    """Normalise the many spellings of a device into a ``torch.device``.

    The CLI hands these through as *strings* (``--device 0`` -> ``"0"``), the
    notebook API as ints or ``"cuda:2"``, and both default to ``None``. Passing
    a bare numeric string straight to ``torch.device`` raises
    ``RuntimeError: Invalid device string: '0'``, which is what evaluate() and
    check() used to do with the CLI's own arguments.
    """
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    if isinstance(device, str):
        s = device.strip()
        if s.isdigit():                 # "0" -> cuda:0
            return torch.device(f"cuda:{int(s)}")
        return torch.device(s)          # "cuda", "cuda:2", "cpu"
    return torch.device(f"cuda:{int(device)}")


def load_scale_factor(model_dir, fallback=None):
    """Read the latent `scale_factor` saved by diffusion training.

    The scaling that maps autoencoder latents into the diffusion model's working
    range is a property of the trained model, so it must be reused verbatim at
    inference. Returns `fallback` (re-estimated from data) with a warning when a
    checkpoint predates this file.
    """
    path = os.path.join(model_dir, "scale_factor.txt")
    if os.path.exists(path):
        with open(path) as f:
            value = float(f.read().strip())
        print(f"[nnqc] scale_factor = {value:.4f} (from {path})")
        return value
    print(f"[nnqc] WARNING: no {path}; falling back to re-estimating scale_factor "
          "from the data. Sampling quality may differ from training - retrain or "
          "write the file by hand to fix this.")
    return fallback


def define_instance(args, instance_def_key):
    parser = ConfigParser(vars(args))
    parser.parse(True)
    return parser.get_parsed_content(instance_def_key, instantiate=True)


def onehot_conditioning_enabled(cfg) -> bool:
    """True when the diffusion UNet expects per-class one-hot conditioning
    channels instead of the legacy single ordinal channel.

    The legacy path collapses the corrupted one-hot mask to
    ``argmax/num_classes`` and nearest-downsamples it to latent resolution,
    discarding sub-cell class composition (worst on cardiac: a third of latent
    cells class-mixed, FINDINGS 2/14). The one-hot path keeps all class
    channels and area-resizes them, so fractional occupancy survives.

    Detected structurally, not via a flag: ``in_channels == latent_channels +
    num_classes`` selects one-hot, ``in_channels == latent_channels + 1`` the
    legacy ordinal. The UNet state_dict enforces the same constraint at load
    time, so the two can never silently disagree.
    """
    nc = cfg.num_classes
    cond_ch = cfg.diffusion_def["in_channels"] - cfg.latent_channels
    return nc > 1 and cond_ch == nc
