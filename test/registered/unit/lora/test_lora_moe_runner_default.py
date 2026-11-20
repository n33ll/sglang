"""Startup checks for explicit MoE LoRA runners."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.lora_hook import check_lora_moe_runner_args
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# sglang-native (quant_method fp8) config.json quantization_config forms.
NATIVE_BLOCK_FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
NATIVE_TENSOR_FP8 = {
    "quant_method": "fp8",
    "activation_scheme": "static",
    "ignored_layers": ["lm_head"],
}


def _check(
    backend,
    *,
    quantization=None,
    is_fp4_experts=False,
    hf_quant_config=None,
    experts=128,
):
    args = ServerArgs(
        model_path="dummy",
        quantization=quantization,
        lora_backend="triton_v2",
        moe_runner_backend=backend,
        enable_lora=True,
    )
    args._model_config = SimpleNamespace(
        quantization=quantization,
        is_fp4_experts=is_fp4_experts,
        hf_quant_config=hf_quant_config or {},
        hf_text_config=SimpleNamespace(num_experts=experts),
        hf_config=SimpleNamespace(),
    )
    check_lora_moe_runner_args(args)


class TestLoraMoeExplicitRunner(CustomTestCase):
    def test_explicit_runners_admit_the_served_quantizations(self):
        for kwargs in (
            dict(quantization="fp8", hf_quant_config=NATIVE_BLOCK_FP8),
            dict(quantization="fp8", is_fp4_experts=True),
            dict(quantization="mxfp8"),
            dict(quantization="w8a8_fp8"),
            dict(quantization="compressed-tensors"),
            dict(quantization="modelopt_fp4"),
            # A dense model never reaches the expert check.
            dict(quantization="fp8", experts=0),
        ):
            with self.subTest(**kwargs):
                _check("lora_cutedsl", **kwargs)
        with self.assertRaisesRegex(ValueError, "cannot run ModelOpt NVFP4"):
            _check("lora_triton", quantization="modelopt_fp4")
        with self.assertRaisesRegex(ValueError, "got --quantization awq"):
            _check("lora_cutedsl", quantization="awq")

    def test_native_fp8_needs_weight_blocks(self):
        with self.assertRaisesRegex(
            ValueError, "lora_triton does not serve per-tensor FP8 MoE experts"
        ):
            _check("lora_triton", quantization="fp8", hf_quant_config=NATIVE_TENSOR_FP8)


if __name__ == "__main__":
    unittest.main()
