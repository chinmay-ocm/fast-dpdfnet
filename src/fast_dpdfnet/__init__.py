"""fast-dpdfnet: 5x-6x faster CPU inference and multi-stream audio batching for Ceva-IP/DPDFNet."""

from .batched_export import export_batched_baseline
from .graph_opt import optimize_t1_onnx
from .hub import MODEL_REGISTRY, resolve_upstream_onnx
from .streamer import FastDPDFNet, StreamState

__all__ = [
    "FastDPDFNet",
    "MODEL_REGISTRY",
    "StreamState",
    "export_batched_baseline",
    "optimize_t1_onnx",
    "resolve_upstream_onnx",
]

__version__ = "0.1.0"
