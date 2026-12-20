"""kernelexplain: Exact closed-form attribution for kernel SVMs, SVRs, KRR, and Gaussian Processes."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from kernelexplain.adapters import from_sklearn, to_kernel_model
from kernelexplain.backends import BackendName, DTypeName, cupy_available
from kernelexplain.ir import KernelEnsemble, KernelKind, KernelModel, KernelSpec
from kernelexplain.kernels import AttrSpace, ExplainMethod, KernelExplainer, explain
from kernelexplain.links import AffineTransform, LinkKind, OutputLink
from kernelexplain.sequence import (
    SequenceMode,
    dinuc_shuffle,
    encode_sequence,
    explain_sequence,
    ism_sequence,
    onehot_encode_sequence,
    uniform_sequence_baseline,
)

try:
    __version__ = version("kernelexplain")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "AffineTransform",
    "AttrSpace",
    "BackendName",
    "DTypeName",
    "ExplainMethod",
    "KernelEnsemble",
    "KernelExplainer",
    "KernelKind",
    "KernelModel",
    "KernelSpec",
    "LinkKind",
    "OutputLink",
    "SequenceMode",
    "__version__",
    "cupy_available",
    "dinuc_shuffle",
    "encode_sequence",
    "explain",
    "explain_sequence",
    "from_sklearn",
    "ism_sequence",
    "onehot_encode_sequence",
    "to_kernel_model",
    "uniform_sequence_baseline",
]
