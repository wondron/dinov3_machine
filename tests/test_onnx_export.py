"""固定单张 ONNX 导出、数值对齐和目录推理的回归测试。"""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from dino_finetune.device import DeviceGallery, DeviceSpec
from dino_finetune.labels import LabelSchema
from dino_finetune.metrics import default_calibration
from dino_finetune.model.oven import OUTPUT_KEYS, OvenMultiTaskModel, inference_outputs

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "script" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_script = load_script("export_onnx_test", "6-export_onnx.py")
infer_script = load_script("infer_onnx_test", "7-infer_onnx.py")


class TinyEncoder(nn.Module):
    num_features = 16

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, self.num_features, kernel_size=4, stride=4)
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.qkv = nn.Linear(self.num_features, 3 * self.num_features)
        self.blocks = nn.ModuleList([block])

    def forward_features(self, images):
        tokens = self.patch(images).flatten(2).transpose(1, 2)
        q, k, v = self.blocks[0].attn.qkv(tokens).chunk(3, dim=-1)
        tokens = tokens + torch.tanh(q + k + v)
        return {"x_norm_clstoken": tokens.mean(1), "x_norm_patchtokens": tokens}


@unittest.skipUnless(
    importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
    "需要安装 onnx 和 onnxruntime",
)
class SingleImageExportTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = OvenMultiTaskModel(
            TinyEncoder(), num_container=2, num_accessory=2, max_rack=3,
            attn_heads=2, hidden_dim=8, proj_hidden_dim=8, proj_dim=6,
            dropout=0, use_lora=True, lora_rank=2,
        ).eval()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if "linear_b_" in name:
                    param.normal_(std=0.02)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_fixed_shape_and_single_image_numerical_equivalence(self):
        import onnxruntime as ort

        images = torch.randn(3, 3, 16, 16)
        expected = export_script.single_image_outputs(self.model, images)
        self.model.merge_lora()
        model_path = self.directory / "oven.onnx"
        export_script.export_onnx(self.model, images[:1], model_path, 18)
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.assertEqual(session.get_inputs()[0].shape, [1, 3, 16, 16])
        self.assertTrue(all(output.shape[0] == 1 for output in session.get_outputs()))
        for i, image in enumerate(images):
            actual = dict(zip(OUTPUT_KEYS, session.run(None, {"image": image[None].numpy()})))
            comparison = export_script.compare({key: value[i:i + 1] for key, value in expected.items()}, actual)
            self.assertTrue(all(entry["ok"] for entry in comparison.values()), comparison)

    def test_rejects_export_with_batch_larger_than_one(self):
        model_path = self.directory / "invalid.onnx"
        with self.assertRaisesRegex(ValueError, r"\[1,3,H,W\]"):
            export_script.export_onnx(self.model, torch.randn(2, 3, 16, 16), model_path, 18)
        self.assertFalse(model_path.exists())

    def make_run(self):
        inp = {"img_dim": [16, 16], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "img_interp": "linear"}
        schema = LabelSchema(["bowl", "foil"], ["tray", "rack"], ["无"])
        profile = {"A": DeviceSpec("A", 3, True, "A", ("tray", "rack"))}
        cal = default_calibration(
            {"default_threshold": 0.5, "gallery_feature": "proj", "knn_k": 1, "tau": 0.5},
            schema.container_classes, schema.accessory_classes,
        )
        cal["fingerprint"] = "test-version"
        galleries = {key: DeviceGallery({"A": "A"}) for key in ("proj", "cls")}
        with torch.no_grad():
            output = inference_outputs(self.model(torch.zeros(1, 3, 16, 16)))
        for key, gallery in galleries.items():
            gallery.add("A", output[key])
        (self.directory / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
        (self.directory / "device_profile.json").write_text(json.dumps({k: v.to_dict() for k, v in profile.items()}), encoding="utf-8")
        images = self.directory / "images"
        images.mkdir()
        rng = np.random.default_rng(42)
        for i in range(3):
            cv2.imwrite(str(images / f"{i}.png"), rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        run = SimpleNamespace(
            model=self.model, run_dir=self.directory, cfg={"input": inp, "model": {"max_rack": 3}},
            schema=schema, profile=profile, calibration=cal, galleries=galleries,
            gallery_meta={"fingerprint": "test-version"},
        )
        return run, images

    def test_export_checks_multiple_images_then_infers_directory_one_at_a_time(self):
        run, images = self.make_run()
        argv = ["export", "--run", str(self.directory), "--check_input", str(images), "--device", "cpu"]
        batch_sizes = []
        handle = self.model.register_forward_pre_hook(lambda _, args: batch_sizes.append(args[0].shape[0]))
        try:
            with patch.object(export_script, "load_run", return_value=run), patch("sys.argv", argv):
                export_script.main()
        finally:
            handle.remove()
        self.assertTrue(batch_sizes)
        self.assertTrue(all(size == 1 for size in batch_sizes))
        bundle = self.directory / "onnx"
        check = json.loads((bundle / "export_check.json").read_text(encoding="utf-8"))
        self.assertTrue(check["passed"])
        self.assertEqual((check["batch"], check["num_images"], check["num_with_device_model"]), (1, 3, 0))
        meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["input"]["batch_size"], 1)
        result_path = self.directory / "predictions.json"
        argv = ["infer", "--onnx_dir", str(bundle), "--input", str(images), "--out", str(result_path), "--provider", "cpu"]
        with patch("sys.argv", argv):
            infer_script.main()
        predictions = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(len(predictions), 3)
        self.assertEqual([Path(p["image"]).name for p in predictions], ["0.png", "1.png", "2.png"])

    def test_export_check_passes_each_image_its_labeled_device_model(self):
        run, images = self.make_run()
        run.calibration["is_oven_threshold"] = 0.0  # 都按一体机内部处理，传入型号时走附件屏蔽和层位掩码
        label = {"is_oven": True, "food_exist": False, "container_type": ["无"], "accessory_type": ["tray"], "rack_level": 1}
        (images / "0.json").write_text(json.dumps({**label, "device_model": "A"}), encoding="utf-8")
        (images / "1.json").write_text(json.dumps({**label, "device_model": "B"}), encoding="utf-8")  # 不在 Device Profile 里

        samples = export_script.sample_images(run, str(images), 3)
        self.assertEqual(samples, [(images / "0.png", "A"), (images / "1.png", None), (images / "2.png", None)])

        argv = ["export", "--run", str(self.directory), "--check_input", str(images), "--device", "cpu"]
        with patch.object(export_script, "load_run", return_value=run), patch("sys.argv", argv):
            export_script.main()
        check = json.loads((self.directory / "onnx" / "export_check.json").read_text(encoding="utf-8"))
        self.assertTrue(check["passed"])
        self.assertEqual(check["num_with_device_model"], 1)
        self.assertEqual(
            check["images"],
            [{"image": str(images / name), "device_model": model} for name, model in (("0.png", "A"), ("1.png", None), ("2.png", None))],
        )

    def test_onnx_inference_reads_outputs_by_name(self):
        run, images = self.make_run()
        argv = ["export", "--run", str(self.directory), "--check_input", str(images), "--device", "cpu"]
        with patch.object(export_script, "load_run", return_value=run), patch("sys.argv", argv):
            export_script.main()
        bundle = self.directory / "onnx"

        def infer(name):
            out = self.directory / name
            argv = ["infer", "--onnx_dir", str(bundle), "--input", str(images), "--out", str(out), "--provider", "cpu", "--scores"]
            with patch("sys.argv", argv):
                infer_script.main()
            return json.loads(out.read_text(encoding="utf-8"))

        expected = infer("in_order.json")
        meta_path = bundle / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["outputs"] = list(reversed(meta["outputs"]))  # 与 ONNX 图中的输出顺序不同
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertEqual(infer("reordered.json"), expected)

    def test_failed_merge_check_preserves_existing_bundle(self):
        run, images = self.make_run()
        bundle = self.directory / "onnx"
        bundle.mkdir()
        previous = {"oven.onnx": b"previous valid model", "meta.json": b"previous metadata", "export_check.json": b"previous check"}
        for name, contents in previous.items():
            (bundle / name).write_bytes(contents)
        bad_comparison = {key: {"ok": False} for key in OUTPUT_KEYS}
        argv = ["export", "--run", str(self.directory), "--check_input", str(images), "--device", "cpu"]
        good_comparison = {key: {"ok": True} for key in OUTPUT_KEYS}
        with patch.object(export_script, "load_run", return_value=run), patch("sys.argv", argv), \
                patch.object(export_script, "compare", side_effect=[bad_comparison, good_comparison]):
            with self.assertRaisesRegex(RuntimeError, "导出校验未通过"):
                export_script.main()
        for name, contents in previous.items():
            self.assertEqual((bundle / name).read_bytes(), contents)
        self.assertFalse(json.loads((bundle / "export_check.failed.json").read_text(encoding="utf-8"))["passed"])
        self.assertFalse(list(bundle.glob(".export-*")))


class PostprocessCheckTests(unittest.TestCase):
    def test_check_images_rotate_through_device_models(self):
        candidates = [(Path(f"none{i}.png"), None) for i in range(5)]
        candidates += [(Path("a0.png"), "A"), (Path("a1.png"), "A"), (Path("b0.png"), "B")]
        picked = export_script.spread_over_models(candidates, 5)
        self.assertEqual([path.stem for path, _ in picked], ["none0", "a0", "b0", "none1", "a1"])
        self.assertCountEqual(export_script.spread_over_models(candidates, 100), candidates)  # 不够时全取，每张一次

    def test_decision_differences_with_the_passed_device_model_are_reported(self):
        calls = []

        def post(outputs, device_model=None):
            calls.append((device_model, len(outputs["rack_raw"])))
            # 层位只在传入型号时判定：模拟只在部署路径上才出现的判定差异；分数不同不算不一致
            return [
                {"rack_level": int(row[0] > 0.5) if device_model else None, "rack_level_score": float(row[0])}
                for row in outputs["rack_raw"]
            ]

        samples = [(Path("a.png"), "A"), (Path("b.png"), None), (Path("c.png"), "A")]
        ref = {"rack_raw": np.array([[0.4], [0.4], [0.9]])}
        got = {"rack_raw": np.array([[0.6], [0.45], [0.9]])}
        self.assertEqual(export_script.postprocess_mismatches(post, samples, ref, got), ["a.png（传入型号 A）"])
        self.assertEqual(calls, [(None, 3), (None, 3), ("A", 2), ("A", 2)])


if __name__ == "__main__":
    unittest.main()
