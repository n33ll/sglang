"""The MoE runner --lora-backend triton_v2 picks when --moe-runner-backend is auto."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from transformers import PretrainedConfig

from sglang.srt.arg_groups.lora_hook import (
    check_lora_moe_runner_args,
    resolve_lora_moe_runner_backend,
)
from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.environ import envs
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.moe.families import family_of_config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MOE_TARGETS = ["gate_proj", "up_proj", "down_proj"]
ATTENTION_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# compressed-tensors (weights, input_activations) quantization args.
BLOCK_FP8 = (
    dict(strategy="block", block_structure=[128, 128]),
    dict(strategy="group", group_size=128, dynamic=True),
)
CHANNEL_FP8 = (dict(strategy="channel"), dict(strategy="token", dynamic=True))
TENSOR_FP8 = (dict(strategy="tensor"), dict(strategy="tensor", dynamic=False))
# sglang-native (quant_method fp8) config.json quantization_config forms.
NATIVE_BLOCK_FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
NATIVE_TENSOR_FP8 = {
    "quant_method": "fp8",
    "activation_scheme": "static",
    "ignored_layers": ["lm_head"],
}


def _compressed_tensors(*groups) -> dict:
    return {
        "quant_method": "compressed-tensors",
        "config_groups": {
            f"group_{index}": {
                "targets": ["Linear"],
                "weights": {"type": "float", "num_bits": 8, **weights},
                "input_activations": {"type": "float", "num_bits": 8, **activations},
            }
            for index, (weights, activations) in enumerate(groups)
        },
    }


def _adapter(directory: str, name: str, target_modules) -> str:
    path = Path(directory) / name
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"target_modules": target_modules})
    )
    return str(path)


def _args(
    moe_runner_backend="auto",
    lora_backend="triton_v2",
    *,
    quantization=None,
    is_fp4_experts=False,
    hf_quant_config=None,
    compression_config=None,
    experts=128,
    **fields,
) -> ServerArgs:
    args = ServerArgs(
        model_path="dummy",
        quantization=quantization,
        lora_backend=lora_backend,
        moe_runner_backend=moe_runner_backend,
        **fields,
    )
    args._model_config = SimpleNamespace(
        quantization=quantization,
        is_fp4_experts=is_fp4_experts,
        hf_quant_config=hf_quant_config or {},
        hf_text_config=SimpleNamespace(num_experts=experts),
        hf_config=PretrainedConfig(
            quantization_config=hf_quant_config, compression_config=compression_config
        ),
    )
    return args


def _resolve(**kwargs) -> dict:
    return resolve_lora_moe_runner_backend(ResolvedView(_args(**kwargs)))


def _check(backend, **kwargs):
    check_lora_moe_runner_args(_args(backend, enable_lora=True, **kwargs))


class TestLoraMoeRunnerDefault(CustomTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.moe_adapter = _adapter(directory, "moe", MOE_TARGETS)
        self.attention_adapter = _adapter(directory, "attention", ATTENTION_TARGETS)

    def assert_runner(self, backend, **kwargs):
        self.assertEqual(
            _resolve(**kwargs), {"moe_runner_backend": backend} if backend else {}
        )

    def test_family_default_vendor(self):
        cases = [
            (dict(quantization=None), "lora_cutedsl"),
            (
                dict(quantization="fp8", hf_quant_config=NATIVE_BLOCK_FP8),
                "lora_marlin",
            ),
            (dict(quantization="mxfp8"), "lora_marlin"),
            (dict(quantization="modelopt_fp4"), "lora_marlin"),
            (dict(quantization="fp8", is_fp4_experts=True), "lora_marlin"),
            (dict(quantization="w8a8_fp8"), "lora_marlin"),
            (dict(quantization="awq"), None),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                self.assert_runner(expected, lora_paths=[self.moe_adapter], **kwargs)

    def test_compressed_tensors_family_from_the_config_groups(self):
        int4 = dict(type="int", num_bits=4, strategy="group", group_size=128)
        cases = (
            (_compressed_tensors(BLOCK_FP8), "fp8"),
            (_compressed_tensors(CHANNEL_FP8), "fp8_channel"),
            (_compressed_tensors(TENSOR_FP8), "fp8_tensor"),
            (_compressed_tensors(BLOCK_FP8, CHANNEL_FP8), None),
            (_compressed_tensors((int4, {})), None),
            ({}, None),
        )
        for config, family in cases:
            with self.subTest(config=config):
                args = _args(quantization="compressed-tensors", hf_quant_config=config)
                self.assertEqual(family_of_config(args._model_config), family)

    def test_compressed_tensors_defaults_to_marlin(self):
        for field, quant_args in (
            ("hf_quant_config", BLOCK_FP8),
            ("compression_config", TENSOR_FP8),
        ):
            with self.subTest(field=field):
                self.assert_runner(
                    "lora_marlin",
                    lora_paths=[self.moe_adapter],
                    quantization="compressed-tensors",
                    **{field: _compressed_tensors(quant_args)},
                )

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
        for config in (NATIVE_TENSOR_FP8, {}):
            with (
                self.subTest(config=config),
                self.assertRaisesRegex(
                    ValueError, "triton_v2 does not serve per-tensor FP8 MoE experts"
                ),
            ):
                _resolve(
                    lora_paths=[self.moe_adapter],
                    quantization="fp8",
                    hf_quant_config=config,
                )
        with self.assertRaisesRegex(
            ValueError, "lora_triton does not serve per-tensor FP8 MoE experts"
        ):
            _check("lora_triton", quantization="fp8", hf_quant_config=NATIVE_TENSOR_FP8)

    def test_fp8_layer_exclusions_defer_to_the_layer_admission(self):
        ignored = {
            **NATIVE_TENSOR_FP8,
            "ignored_layers": ["lm_head", "model.layers.0.mlp.experts"],
        }
        not_converted = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "modules_to_not_convert": ["mlp.experts"],
        }
        for name, hf_quant_config, env in (
            ("ignored_layers", ignored, ""),
            ("modules_to_not_convert", not_converted, ""),
            ("env_experts", NATIVE_TENSOR_FP8, "lm_head, experts"),
        ):
            with self.subTest(name), envs.SGLANG_FP8_IGNORED_LAYERS.override(env):
                self.assert_runner(
                    "lora_marlin",
                    lora_paths=[self.moe_adapter],
                    quantization="fp8",
                    hf_quant_config=hf_quant_config,
                )
        # An explicit runner defers to the layer admission the same way.
        _check("lora_marlin", quantization="fp8", hf_quant_config=ignored)
        with envs.SGLANG_FP8_IGNORED_LAYERS.override("lm_head,model.embed_tokens"):
            with self.assertRaisesRegex(ValueError, "per-tensor FP8 MoE experts"):
                _resolve(lora_paths=[self.moe_adapter], quantization="fp8")

    def test_gates_targets_and_lora_paths_forms(self):
        moe, attention = [self.moe_adapter], [self.attention_adapter]
        cases = [
            (dict(lora_paths=moe, moe_runner_backend="lora_triton"), None),
            (dict(lora_paths=moe, lora_backend="triton"), None),
            (dict(lora_paths=moe, enable_lora=False), None),
            (dict(lora_paths=moe, experts=0), None),
            (dict(lora_paths=attention, quantization="fp8"), None),
            # The adapters' union decides, as the manager's target set does.
            (dict(lora_paths=attention + moe), "lora_cutedsl"),
            # --lora-target-modules wins over the adapters.
            (dict(lora_paths=moe, lora_target_modules=["q_proj", "o_proj"]), None),
            (dict(lora_paths=attention, lora_target_modules=["all"]), "lora_cutedsl"),
            (
                dict(
                    enable_lora=True, lora_target_modules=["gate_up_proj", "down_proj"]
                ),
                "lora_cutedsl",
            ),
            (dict(lora_paths=[f"moe={self.moe_adapter}"]), "lora_cutedsl"),
            (dict(lora_paths={"moe": self.moe_adapter}), "lora_cutedsl"),
            (
                dict(lora_paths=[{"lora_name": "moe", "lora_path": self.moe_adapter}]),
                "lora_cutedsl",
            ),
            (
                dict(lora_paths=[LoRARef(lora_name="moe", lora_path=self.moe_adapter)]),
                "lora_cutedsl",
            ),
        ]
        for index, (kwargs, expected) in enumerate(cases):
            with self.subTest(case=index):
                self.assert_runner(expected, **kwargs)


if __name__ == "__main__":
    unittest.main()
