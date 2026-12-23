"""Checks for analysis/step_breakdown.py. Plain Python, no pytest needed:
python3 analysis/test_step_breakdown.py
"""

from step_breakdown import name_parts_in_program_order, split_elapsed_time

NORM_BEFORE_MIXER = "_gemma_add_rms_norm_quant_kernel"
NORM_BEFORE_EXPERTS = "kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel"
EXPERTS = {
    "void marlin::Marlin<128>": "shared expert",
    "void at::native::elementwise_kernel<BinaryFunctor<MulFunctor>>": "shared expert",
    "internal::gemvx::kernel": "routed experts, routing and bookkeeping",
    "void marlin_moe_wna16::Marlin<128>": "routed experts, matmuls",
    "vectorized_elementwise_kernel<CUDAFunctor_add>": "norms and residual adds",
}


def test_same_kernel_is_named_by_its_place():
    gated_deltanet_layer = {
        NORM_BEFORE_MIXER: "norms and residual adds",
        "internal::gemvx::kernel": "Gated DeltaNet, projections",
        "fused_recurrent_gated_delta_rule_packed_decode_kernel": "Gated DeltaNet, the rest",
        NORM_BEFORE_EXPERTS: "norms and residual adds",
    }
    attention_layer = {
        NORM_BEFORE_MIXER: "norms and residual adds",
        "cudnn_generated_fort_native_sm120_matMul": "attention, projections",
        "void flash::flash_fwd_splitkv_kernel": "attention, the rest",
        NORM_BEFORE_EXPERTS: "norms and residual adds",
    }
    layers = [*gated_deltanet_layer.items(), *EXPERTS.items(), *attention_layer.items(), *EXPERTS.items()]
    names, expected_parts = zip(*layers)
    assert name_parts_in_program_order(list(names)) == list(expected_parts)


def test_overlapping_time_is_split_evenly():
    elapsed = split_elapsed_time([(0, 10, "a"), (4, 10, "b"), (20, 25, "a")])
    assert elapsed == {"a": 4 + 3 + 5, "b": 3}


def test_back_to_back_kernels_do_not_overlap():
    assert split_elapsed_time([(0, 5, "a"), (5, 9, "b")]) == {"a": 5, "b": 4}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok {name}")
