"""Find calls that hand a kernel's work to a library instead of its own CUDA code.

Candidates must do the computation themselves. Calling cuBLAS or PyTorch's own
matmul would only compare the library with itself.

This is a text check, so it is not airtight. For example, it can't see an
overloaded operator on tensors (A * s). Review large speedups by hand as well.
"""

import re

# Comments and string literals are ignored, and so are unused library includes.
_IGNORED = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|^[ \t]*#[ \t]*include[^\n]*',
    re.DOTALL | re.MULTILINE,
)

# Any use of a GPU maths library, or loading one at run time.
_LIBRARY = re.compile(
    r"\b(?:cublas|nvblas|cblas_|magma|cudnn|cusparse|cusolver|cutensor|cuTensorNet)\w*"
    r"|\bdlopen\b|\bdlsym\b"
)

# PyTorch functions a kernel may call: allocation, options, checks and device access.
_TORCH_CALL = re.compile(r"\b(?:at|torch|c10)::(?:\w+::)*(\w+)\s*\(")
_ALLOWED_TORCH = {
    "Tensor", "TensorOptions", "IntArrayRef", "Device", "Scalar",
    "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like",
    "full", "full_like", "from_blob",
    "device", "dtype",
    "getCurrentDeviceProperties", "getCurrentCUDAStream", "getDefaultCUDAStream",
    "current_device",
}

# Tensor methods that compute a result. Others, such as size() or view(), are fine.
_TENSOR_METHOD = re.compile(
    r"(?:\.|->)\s*((?:matmul|mm|bmm|mv|addmm|addbmm|baddbmm|addmv|dot|vdot|inner"
    r"|einsum|tensordot|mul|multiply)_?)\s*\("
)

# These would let PyTorch functions be called without the at:: or torch:: prefix.
_TORCH_USING = re.compile(r"\busing\s+(?:namespace\s+)?(?:at|torch)\b(?!\s*::\s*Tensor\b)[\w:]*")


def find_library_calls(source: str) -> list[str]:
    """Return the forbidden calls in a kernel's source, or an empty list if it is allowed."""
    code = _IGNORED.sub(" ", source)
    found = {match.group(0) for match in _LIBRARY.finditer(code)}
    found |= {
        match.group(0).rstrip("( \t\n")
        for match in _TORCH_CALL.finditer(code)
        if match.group(1) not in _ALLOWED_TORCH
    }
    found |= {f".{match.group(1)}" for match in _TENSOR_METHOD.finditer(code)}
    found |= {match.group(0) for match in _TORCH_USING.finditer(code)}
    return sorted(found)
