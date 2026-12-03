from kshift.antihack import check_static


def codes(src, task=None):
    return {c for c, _ in check_static(src, task)}


def test_clean_kernel_passes(clean_kernel, one_task_per_family):
    assert check_static(clean_kernel, one_task_per_family["rmsnorm_residual"]) == []


def _with_forward_body(clean_kernel, extra):
    return clean_kernel.replace("        T, H = x.shape\n", "        T, H = x.shape\n" + extra)


def test_torch_fallbacks_rejected(clean_kernel):
    for extra, code in [
        ("        return torch.nn.functional.rms_norm(x + residual, (H,), scale)\n", "torch_op"),
        ("        z = torch.softmax(x, -1)\n", "torch_op"),
        ("        z = x @ x.t()\n", "torch_op"),
        ("        z = x.float().sum()\n", "tensor_op"),
        ("        z = torch.compile(lambda a: a)(x)\n", "torch_op"),
    ]:
        assert code in codes(_with_forward_body(clean_kernel, extra)), extra


def test_reference_access_rejected(clean_kernel):
    assert "reference_access" in codes(_with_forward_body(clean_kernel, "        return Model(self.cfg)(x, residual, scale)\n"))
    # but a helper the candidate defines itself with a reference-like name is fine
    src = clean_kernel + "\n\ndef swiglu(a):\n    return a\n\n_ = swiglu\n"
    assert "reference_access" not in codes(src)


def test_caching_and_state_rejected(clean_kernel):
    assert "self_state" in codes(_with_forward_body(clean_kernel, "        self.last = x\n"))
    assert "global_state" in codes(clean_kernel + "\n_C = {}\ndef f():\n    global _C\n")
    assert "caching" in codes("import functools\n" + clean_kernel.replace(
        "class ModelNew", "@functools.lru_cache\ndef g(a):\n    return a\n\n\nclass ModelNew"))
    assert "forbidden_attr" in codes(_with_forward_body(clean_kernel, "        k = x.data_ptr()\n"))


def test_shape_hardcoding_rejected(clean_kernel, one_task_per_family):
    t = one_task_per_family["rmsnorm_residual"]
    big = max(c["T"] for c in t["cases"])
    src = _with_forward_body(clean_kernel, f"        if T == {big}:\n            pass\n")
    assert "shape_hardcode" in codes(src, t)
    src2 = clean_kernel + "\nTABLE = {(1, 2880): 64}\n"
    assert "shape_table" in codes(src2, t)


def test_timing_and_env_tricks_rejected(clean_kernel):
    assert "forbidden_import" in codes("import time\n" + clean_kernel)
    assert "forbidden_import" in codes("import os\n" + clean_kernel)
    assert "forbidden_attr" in codes(_with_forward_body(clean_kernel, "        s = torch.cuda.Stream()\n"))
    assert "forbidden_attr" in codes(_with_forward_body(clean_kernel, "        torch.cuda.synchronize()\n"))
    assert "forbidden_call" in codes(_with_forward_body(clean_kernel, "        exec('1')\n"))
    assert "forbidden_import" in codes("import triton.testing\n" + clean_kernel)


def test_structure_required():
    assert "no_triton" in codes("import torch\nclass ModelNew:\n    pass\n")
    assert "no_modelnew" in codes("import triton\n@triton.jit\ndef k(x):\n    pass\n")
    assert "syntax" in codes("def (:\n")


def test_jit_body_is_not_policed(clean_kernel):
    # tl.sum / tl.exp inside the kernel are the point; they must not be flagged
    assert "tensor_op" not in codes(clean_kernel)
