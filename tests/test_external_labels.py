"""外部内腔、确认无与未标注的训练语义。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dino_finetune.config import load_config, validate_config
from dino_finetune.data import OvenDataset
from dino_finetune.device import DeviceSpec
from dino_finetune.labels import LabelSchema, check_label_rules, parse_annotation, summarize_labels


class ExternalLabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "sample.json"
        self.path.with_suffix(".jpg").write_bytes(b"image-placeholder")
        self.schema = LabelSchema(["纸质容器"], ["烤盘", "遮挡"], ["无"])
        self.profile = {"公司A": DeviceSpec("公司A", 3, False, "G3", ("烤盘",))}

    def parse(self, annotations, schema=None):
        self.path.write_text(json.dumps({
            "annotation_version": "1.6", "annotations": annotations,
        }, ensure_ascii=False), encoding="utf-8")
        return parse_annotation(self.path, schema or self.schema)

    def dataset(self, labels, schema=None):
        schema = schema or self.schema
        return OvenDataset(
            labels, transform=None, container_classes=schema.container_classes,
            accessory_classes=schema.accessory_classes, profile=self.profile,
            group_names=["G3"], max_rack=8,
        )

    def test_external_annotations_keep_attributes_without_a_profile(self):
        for token in ("未知", "未知型号"):
            with self.subTest(token=token):
                label, issues = self.parse({
                    "device_model": token, "food_name": "板栗", "container_type": ["纸质容器"],
                    "accessory_type": ["烤盘"], "rack_level": ["无"],
                })
                self.assertIsNotNone(label)
                self.assertEqual(issues, [])
                self.assertTrue(label.is_oven)
                self.assertTrue(label.is_external)
                self.assertFalse(label.device_known)
                self.assertEqual(label.device_model, token)
                self.assertTrue(label.food_exist)
                self.assertEqual(label.container, ["纸质容器"])
                self.assertEqual(label.accessory, ["烤盘"])
                self.assertIsNone(label.rack_level)
                self.assertEqual(check_label_rules(label, {}), [])

    def test_external_rack_is_not_validated_against_company_specs(self):
        label, _ = self.parse({
            "device_model": "未知", "food_name": "板栗", "container_type": [],
            "accessory_type": [], "rack_level": 999,
        })
        self.assertEqual(label.rack_level, 999)
        self.assertEqual(check_label_rules(label, self.profile), [])
        self.assertFalse(self.dataset([label]).rack_known[0])

    def test_external_tokens_do_not_allow_arbitrary_misspelled_models(self):
        label, _ = self.parse({"device_model": "公司A_typo"})
        self.assertIn("unknown_device", [issue.code for issue in check_label_rules(label, self.profile)])
        label, _ = self.parse({"device_model": "未知", "is_oven": False})
        self.assertIn("device_not_oven", [issue.code for issue in check_label_rules(label, self.profile)])

    def test_explicit_nulls_are_negatives_but_missing_fields_are_unlabeled(self):
        for food_key in ("food_name", "food_exist"):
            with self.subTest(food_key=food_key):
                label, issues = self.parse({
                    "device_model": "未知", food_key: None,
                    "container_type": None, "accessory_type": None,
                })
                self.assertEqual(issues, [])
                self.assertIs(label.food_exist, False)
                self.assertEqual((label.container, label.accessory), ([], []))
                data = self.dataset([label])
                self.assertTrue(data.food_known[0])
                self.assertTrue(data.container_known[0])
                self.assertTrue(data.accessory_known[0])
                self.assertEqual(float(data.food[0]), 0.0)
                self.assertEqual(float(data.container.sum() + data.accessory.sum()), 0.0)
        label, _ = self.parse({"device_model": "未知"})
        self.assertIsNone(label.food_exist)
        self.assertIsNone(label.container)
        self.assertIsNone(label.accessory)
        data = self.dataset([label])
        self.assertFalse(data.food_known[0])
        self.assertFalse(data.container_known[0])
        self.assertFalse(data.accessory_known[0])

    OCCLUSION_SCHEMA = LabelSchema(["纸质容器", "铝箔纸"], ["烤盘", "烤架", "遮挡"], ["无"])

    def test_occlusion_keeps_listed_classes_and_masks_the_rest(self):
        schema = self.OCCLUSION_SCHEMA
        for food in ("遮挡", ["遮挡"], ["板栗", "遮挡"]):
            with self.subTest(food=food):
                label, issues = self.parse({
                    "device_model": "未知", "food_name": food,
                    "container_type": ["铝箔纸", "遮挡"], "accessory_type": ["烤架", "遮挡"],
                }, schema)
                self.assertIsNotNone(label)
                self.assertFalse(any(issue.level == "error" for issue in issues))
                self.assertIsNone(label.food_exist)  # 食物是二分类，“遮挡”仍按未标注
                # 容器类别表里没有“遮挡”，只作标记；附件类别表里有，本身也是正类别
                self.assertEqual((label.container, label.container_occluded), (["铝箔纸"], True))
                self.assertEqual((label.accessory, label.accessory_occluded), (["烤架", "遮挡"], True))
        data = self.dataset([label], schema)
        self.assertFalse(data.food_known[0])
        np.testing.assert_array_equal(data.container[0], [0, 1])
        np.testing.assert_array_equal(data.container_mask[0], [0, 1])  # 纸质容器不确定
        np.testing.assert_array_equal(data.accessory[0], [0, 1, 1])
        np.testing.assert_array_equal(data.accessory_mask[0], [0, 1, 1])  # 烤盘不确定
        self.assertTrue(data.container_known[0] and data.accessory_known[0])
        self.assertEqual(summarize_labels([label])["occluded"], {"container": 1, "accessory": 1})

    def test_occlusion_marker_alone_masks_every_unlisted_class(self):
        schema = self.OCCLUSION_SCHEMA
        label, _ = self.parse({"device_model": "未知", "container_type": "遮挡", "accessory_type": ["遮挡"]}, schema)
        self.assertEqual((label.container, label.container_occluded), ([], True))
        self.assertEqual(label.accessory, ["遮挡"])
        self.assertTrue(label.has_item)
        data = self.dataset([label], schema)
        np.testing.assert_array_equal(data.container_mask[0], [0, 0])
        self.assertFalse(data.container_known[0])  # 容器全部不确定：不参与容器训练
        np.testing.assert_array_equal(data.accessory[0], [0, 0, 1])
        np.testing.assert_array_equal(data.accessory_mask[0], [0, 0, 1])

    def test_without_occlusion_every_class_is_supervised(self):
        schema = self.OCCLUSION_SCHEMA
        label, _ = self.parse({"device_model": "未知", "container_type": ["铝箔纸"], "accessory_type": ["烤架"]}, schema)
        self.assertFalse(label.container_occluded or label.accessory_occluded)
        data = self.dataset([label], schema)
        np.testing.assert_array_equal(data.accessory[0], [0, 1, 0])  # “遮挡”类别是负样本
        np.testing.assert_array_equal(data.accessory_mask[0], [1, 1, 1])
        np.testing.assert_array_equal(data.container_mask[0], [1, 1])

    def test_occluded_accessory_counts_as_an_accessory_in_label_rules(self):
        for schema, accessory in ((self.schema, ["遮挡"]), (LabelSchema(["纸质容器"], ["烤盘"], ["无"]), ["遮挡"])):
            with self.subTest(classes=schema.accessory_classes):
                label, _ = self.parse({
                    "device_model": "公司A", "food_name": None, "container_type": [],
                    "accessory_type": accessory, "rack_level": 2,
                }, schema)
                codes = [issue.code for issue in check_label_rules(label, self.profile)]
                self.assertNotIn("accessory_unsupported", codes)
                self.assertNotIn("rack_without_accessory", codes)

    def test_rack_is_the_accessory_level(self):
        """层位指附件所在层：没有附件为 null；附件平放在底板上为 0；附件被盖住但看得出层位就标层号；
        转轴烤叉、旋转烤串只看是否出现，判定层位时不算附件。"""
        schema = LabelSchema(["纸质容器"], ["烤盘", "转轴烤叉", "旋转烤串", "遮挡"], ["无"])
        profile = {"公司B": DeviceSpec("公司B", 3, True, "G3", ("烤盘", "转轴烤叉", "旋转烤串"))}
        cases = [
            # (附件, 层位, 期望的层位警告)
            (["无"], ["无"], []),                          # 没有附件，食物直接放在底板上
            (["无"], ["0"], ["rack_without_accessory"]),   # 没有附件却标了底板层
            (["无"], ["2"], ["rack_without_accessory"]),
            (["烤盘"], ["0"], []),                         # 附件平放在底板上
            (["烤盘"], ["无"], ["rack_missing"]),          # 附件看得见却没标层位
            (["遮挡"], ["2"], []),                         # 附件被盖住，但看得出在第 2 层
            (["遮挡"], ["无"], []),                        # 附件被盖住，也看不出层位
            (["转轴烤叉"], ["无"], []),                    # 只有转轴类附件：层位为 null
            (["转轴烤叉", "旋转烤串"], ["无"], []),
            (["旋转烤串"], ["2"], ["rack_without_accessory"]),
            (["转轴烤叉", "烤盘"], ["1"], []),             # 和其他附件同时出现：层位按其他附件判定
            (["转轴烤叉", "烤盘"], ["无"], ["rack_missing"]),
            (["旋转烤串", "遮挡"], ["2"], []),
            (["旋转烤串", "遮挡"], ["无"], []),
        ]
        for accessory, rack, expected in cases:
            with self.subTest(accessory=accessory, rack=rack):
                label, issues = self.parse({
                    "device_model": "公司B", "food_name": "板栗", "container_type": ["纸质容器"],
                    "accessory_type": accessory, "rack_level": rack,
                }, schema)
                self.assertEqual(issues, [])
                self.assertEqual(label.accessory, [a for a in accessory if a != "无"])  # 转轴类附件照常作为附件标签
                codes = [issue.code for issue in check_label_rules(label, profile)]
                self.assertEqual(codes, expected)
        empty, _ = self.parse({
            "device_model": "公司B", "food_name": "无", "container_type": ["无"], "accessory_type": ["无"], "rack_level": ["1"],
        }, schema)
        self.assertEqual([issue.code for issue in check_label_rules(empty, profile)], ["rack_without_accessory"])

    def test_multiple_rack_levels_keep_the_top_layer(self):
        for value, expected in ((["1", "3"], 3), (["底板层", "2"], 2), ([0, 1], 1), ("底板层", 0), (["无", "2"], 2)):
            with self.subTest(value=value):
                label, issues = self.parse({"device_model": "公司A", "rack_level": value})
                self.assertEqual(label.rack_level, expected)
                self.assertNotIn("bad_rack_level", [issue.code for issue in issues])
        label, issues = self.parse({"device_model": "公司A", "rack_level": ["1", "错误"]})
        self.assertIsNone(label)
        self.assertIn("bad_rack_level", [issue.code for issue in issues])

    def test_invalid_multilabel_types_report_errors_instead_of_throwing(self):
        for value in (1, True, 1.5, {"遮挡": True}):
            with self.subTest(value=value):
                label, issues = self.parse({"device_model": "未知", "container_type": value})
                self.assertIsNone(label)
                self.assertIn("bad_type", [issue.code for issue in issues])

    def test_dataset_keeps_scene_target_independent_from_device_group(self):
        external, _ = self.parse({
            "device_model": "未知", "food_name": "板栗", "container_type": ["纸质容器"],
            "accessory_type": ["烤盘"], "rack_level": 999,
        })
        known, _ = self.parse({"device_model": "公司A", "rack_level": 2})
        non_oven, _ = self.parse({"is_oven": False, "device_model": None})
        data = self.dataset([external, known, non_oven])
        np.testing.assert_array_equal(data.is_oven, [1, 1, 0])
        np.testing.assert_array_equal(data.group_id, [-2, 0, -1])
        np.testing.assert_array_equal(data.rack_known, [False, True, False])
        self.assertEqual(int(data.rack_count[1]), 3)
        self.assertFalse(data.floor_usable[1])
        self.assertEqual(data.container[0].tolist(), [1.0])
        self.assertEqual(data.accessory[0].tolist(), [1.0, 0.0])

    def test_config_defaults_external_quota_and_rejects_invalid_values(self):
        config = load_config()
        config["sampler"].pop("unknown_oven_ratio")
        validate_config(config)
        self.assertEqual(config["sampler"]["unknown_oven_ratio"], 0.25)
        for value in (-0.1, 1.0, True, "invalid"):
            with self.subTest(value=value):
                config["sampler"]["unknown_oven_ratio"] = value
                with self.assertRaisesRegex(ValueError, "unknown_oven_ratio"):
                    validate_config(config)

    def test_external_tokens_cannot_be_configured_as_none(self):
        for token in ("未知", "未知型号"):
            with self.subTest(token=token):
                config = load_config()
                config["labels"]["none_tokens"].append(token)
                with self.assertRaisesRegex(ValueError, "外部设备标记"):
                    validate_config(config)


if __name__ == "__main__":
    unittest.main()
