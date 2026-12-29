"""Let a GPU job of prereg-conceal-v1, prereg-uncertain-v1 or prereg-model2-v1 run on any GPU type this namespace may
use in the volumes' zone (unl), not only an A10.

The owner chose this on 2026-12-05, before any of the three was sealed, after their jobs had queued 60 to 90 minutes
with all 18 A10s in the zone busy. In zone unl that is the A10s, two RTX 3090s, three RTX 4090s and two RTX A6000s.
nats-bursting's descriptor can pin one GPU product but not a set; it can exclude nodes. So the product pin is dropped
and the zone's other GPU nodes are excluded: the A100, H100 and H200 (quota-limited in this namespace) and the L40S
(reserved). Every capture records the GPU it ran on (meta.json, "gpu").

nrp_honesty.py's descriptor is left unchanged: earlier registrations' seals hash it.
"""

from __future__ import annotations

import dataclasses

EXCLUDE = [
    "hcc-gpn-argo-1.unl.edu",  # NVIDIA-A100-PCIE-40GB
    "hcc-nrp-sdc-dgx01.unl.edu",  # NVIDIA-H100-80GB-HBM3
    "hcc-nrp-sec-c1109.unl.edu",  # NVIDIA-H200-NVL
    "hcc-nrp-pki-c1703.unl.edu",  # NVIDIA-L40S
]
ALLOWED = ("NVIDIA-A10", "NVIDIA-GeForce-RTX-3090", "NVIDIA-GeForce-RTX-4090", "NVIDIA-RTX-A6000")


def any_allowed_gpu(desc):
    """The descriptor with its GPU-product pin dropped and the zone's other GPU nodes excluded."""
    selector = {k: v for k, v in desc.node_selector.items() if k != "nvidia.com/gpu.product"}
    return dataclasses.replace(desc, node_selector=selector, exclude_nodes=list(EXCLUDE))
