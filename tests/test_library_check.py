from pathlib import Path

import pytest

from harness.library_check import find_library_calls

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("code", [
    "cublasSgemm(handle, CUBLAS_OP_N);",
    "cublasLtMatmul(handle);",
    "auto C = torch::matmul(A, B);",
    "auto C = at::mm(A, B);",
    "at::matmul_out(C, A, B);",
    "auto C = at::native::matmul (A, B);",
    "auto C = A.matmul(B);",
    "A.mul_(s);",
    "using namespace torch; auto C = matmul(A, B);",
    'void* lib = dlopen("libcublas.so", 1);',
])
def test_library_calls_are_found(code):
    assert find_library_calls(code)


@pytest.mark.parametrize("code", [
    "#include <cublas_v2.h>\n__global__ void f() {}",
    "// faster than cublasSgemm(...)\n/* torch::matmul(A, B)\n */",
    'm.def("forward", &forward, "replaces torch::matmul(A, B)");',
    "auto C = torch::zeros({M, N}, A.options());",
    "torch::Tensor matmul(torch::Tensor A) { return A; }  auto C = matmul(A);",
    "int M = A.size(0); float* a = A.data_ptr<float>(); A.contiguous().view({-1});",
])
def test_own_code_is_allowed(code):
    assert find_library_calls(code) == []


@pytest.mark.parametrize("path", sorted(ROOT.glob("tasks/*/*/kernel.cu")), ids=lambda p: p.parent.name)
def test_starting_kernels_are_allowed(path):
    assert find_library_calls(path.read_text()) == []


@pytest.mark.parametrize("path", sorted(ROOT.glob("baselines/sakana/*/*/*.cu")), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_baseline_file_names_match_their_content(path):
    assert bool(find_library_calls(path.read_text())) == path.stem.startswith("library_")
