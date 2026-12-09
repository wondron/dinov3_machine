# script/5-infer-dir.py
"""
PT 模型逐张推理一个目录，对有同名 JSON 标注的图片统计各项准确率，并按对错保存可视化。
容器另外统计每个类别的召回率和准确率；统计时珐琅锅算作金属容器（标注和预测都换）。

标注按训练时的规则解析（dino_finetune.labels.parse_annotation），标注台导出格式和原始格式都能读。
部署时都会传入设备型号，这里默认也一样：有标注型号的图片传入标注型号；DEVICE_MODEL 可以给所有图片指定同一个型号。
"""
from __future__ import annotations

import sys
import shutil
import unicodedata
from pathlib import Path
import torch
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dino_finetune.data import read_image_rgb
from dino_finetune.engine import load_run
from dino_finetune.inference import OvenPredictor, list_images
from dino_finetune.labels import RACK_EXEMPT_ACCESSORIES, OvenLabel, parse_annotation


# =========================
# 配置
# =========================
RUN_DIR = "output/oven/261204_165155"
INPUT_PATH = "/data/wangzhuo/66-newdata/00-dataset/03-多属性/save_image_filtered"

# 可视化保存目录
VIS_DIR = None
CKPT_NAME = "ckpt_best.pt"
DEVICE = "cuda"
DEVICE_MODEL = None  # 给所有图片传同一个型号；None 时按下一项
LABELED_DEVICE_MODEL = True  # DEVICE_MODEL 为 None 时：True 传入同名 JSON 的标注型号，没有可用型号的图片检索特征库；False 全部检索（只用于调试）
WITH_SCORES = False

DISPLAY_NAME = {
    "food_exist": "有无食物",
    "container_type": "容器",
    "accessory_type": "附件",
    "rack_level": "层位",
}

ignore_keys = ["rack_level_score", "device_score", "low_confidence", "is_oven", "device_model"]

def format_key(k):
    return DISPLAY_NAME.get(k, k)

# =========================
# path
# =========================
def project_path(value):
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path ).resolve()

def get_input_images(input_path):
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path], input_path.parent

    if input_path.is_dir():
        return (list_images(input_path), input_path)

    raise FileNotFoundError(input_path)


def format_value(value,) -> str:
    if value is None:
        return "无"

    if isinstance(value, list):
        if len(value) == 0:
            return "无"
        return ",".join(str(x) for x in value)
    return str(value)


# =========================
# json标注
# =========================
def load_label(img_path: Path, schema) -> OvenLabel | None:
    """读同名 JSON（xxx.jpg → xxx.json），和训练用同一套解析；没有 JSON 或有硬错误时返回 None。"""
    json_path = img_path.with_suffix(".json")
    if not json_path.is_file():
        return None
    label, issues = parse_annotation(json_path, schema)
    if label is None:
        errors = "; ".join(issue.message for issue in issues if issue.level == "error")
        tqdm.write(f"标注有错误，跳过对照: {json_path} | {errors}")
    return label


def device_model_for(label: OvenLabel | None, profile) -> str | None:
    """推理时传入的型号；None 表示检索特征库。"""
    if DEVICE_MODEL is not None:
        return DEVICE_MODEL
    if LABELED_DEVICE_MODEL and label is not None and label.device_known and label.device_model in profile:
        return label.device_model
    return None

# =========================
# 可视化
# =========================
def get_font(size=32):
    fonts = [PROJECT_ROOT / "configs" / "fonts" / "SourceHanSansCN-VF.ttf"]
    for f in fonts:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def draw_result(
    image_path: Path,
    result: dict,
    save_path: Path,
    error_keys: set[str] | None = None,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = get_font(28)

    if error_keys is None:
        error_keys = set()

    lines = []
    colors = []

    for key, value in result.items():
        if key in ("image", "image_path") or key in ignore_keys:
            continue

        name = DISPLAY_NAME.get(key, key)
        lines.append(f"{name}: {format_value(value)}")

        if key in error_keys:
            colors.append((255, 80, 80))
        else:
            colors.append((255, 255, 255))

    text = "\n".join(lines)
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=8,)
    padding = 15
    box = (0, 0, bbox[2] + padding * 2, bbox[3] + padding * 2,)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0),)
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle(box, fill=(0, 0, 0, 160),)
    img = Image.alpha_composite(img.convert("RGBA"), overlay,)
    draw = ImageDraw.Draw(img)
    y = padding
    for line, color in zip(lines, colors):
        draw.text((padding, y), line, font=font, fill=color,)
        y += font.size + 8

    save_path.parent.mkdir(parents=True, exist_ok=True,)
    img.convert("RGB").save(save_path, quality=95,)


# =========================
# 评估
# =========================
OCCLUDED_FLAG = {"container_type": "container_occluded", "accessory_type": "accessory_occluded"}
CONTAINER_ALIAS = {"珐琅锅": "金属容器"}  # 统计时珐琅锅算作金属容器：标注和预测都换


def merge_containers(names) -> list[str]:
    """容器名按 CONTAINER_ALIAS 换名后去重，保持原顺序。"""
    return list(dict.fromkeys(CONTAINER_ALIAS.get(name, name) for name in names or []))


def count_container_classes(counts: dict, gt: list[str], pred: list[str], occluded: bool) -> None:
    """逐类累计标注有、预测有、两者都有的图片数；标了“遮挡”时未列出的类别不确定，和训练一样不计。"""
    for name, count in counts.items():
        if occluded and name not in gt:
            continue
        count["gt"] += name in gt
        count["pred"] += name in pred
        count["tp"] += name in gt and name in pred


def expected_values(label: OvenLabel) -> dict:
    """把标注换成推理输出的写法；没有可比真值的项不放进结果，不计对错。"""
    expected = {}
    if not label.is_oven:
        expected["device_model"] = "无"
    elif label.is_external:
        expected["device_model"] = "未知型号"  # 推理对库外设备（含其他厂商）输出“未知型号”
    elif label.device_model is not None:
        expected["device_model"] = label.device_model  # 没有型号：待核实，没有可比的真值
    if label.container is not None:
        expected["container_type"] = merge_containers(label.container)
    if label.accessory is not None:
        expected["accessory_type"] = label.accessory
    if label.food_exist is not None:
        expected["food_exist"] = label.food_exist
    # 层位只看最上层，和训练一样只在型号已知时对照。占层位的附件看得见、层位却为 null（如被盖住、
    # 看不出在哪一层）时层位不确定，训练时也不参与层位 loss；没有附件、只有转轴烤叉 / 旋转烤串时层位应为 null
    on_rack = [name for name in label.accessory or [] if name not in RACK_EXEMPT_ACCESSORIES]
    if not label.is_oven:
        expected["rack_level"] = None
    elif label.device_known and (label.rack_level is not None or (label.accessory is not None and not on_rack)):
        expected["rack_level"] = label.rack_level
    return expected


def evaluate_results(run, results, labels):
    metrics = {
        "food_exist": [0, 0],
        "container_type": [0, 0],
        "accessory_type": [0, 0],
        "rack_level": [0, 0],
    }
    # 容器逐类计数，和上面容器整图对错用同一批图片
    container_counts = {
        name: {"gt": 0, "pred": 0, "tp": 0} for name in merge_containers(run.schema.container_classes)
    }
    if VIS_DIR:
        vis_dir = project_path(VIS_DIR)
    else:
        vis_dir = run.run_dir / "vis" / run.input_dir_name
    shutil.rmtree(vis_dir, ignore_errors=True)
    true_dir = vis_dir / "true"
    true_dir.mkdir(parents=True, exist_ok=True)
    false_dir = vis_dir / "false"
    false_dir.mkdir(parents=True, exist_ok=True)

    tqdm.write(f"开始评估，共 {len(results)} 张图片")
    for item in tqdm(results, desc="Evaluating", ncols=100):
        img = Path(item["image"])
        label = labels.get(item["image"])
        if label is None:
            tqdm.write(f"跳过无标注文件: {img}")
            continue
        err_num = 0
        error_keys = set()
        error_logs = []
        expected = expected_values(label)
        for key in metrics:
            if key not in expected:
                continue
            gt, pred = expected[key], item.get(key)
            if key == "container_type":
                pred = merge_containers(pred)
                count_container_classes(container_counts, gt, pred, label.container_occluded)
            metrics[key][1] += 1
            if key in OCCLUDED_FLAG and getattr(label, OCCLUDED_FLAG[key]):
                correct = set(gt) <= set(pred or [])
            elif isinstance(gt, list):
                correct = sorted(gt) == sorted(pred or [])
            else:
                correct = pred == gt
            if correct:
                metrics[key][0] += 1
            else:
                err_num += 1
                error_keys.add(key)
                error_logs.append(f"{key}: pred={pred}, gt={gt}")

        if err_num > 0:
            draw_result(img, item, false_dir / img.name, error_keys)
            tqdm.write(f"错误: {img.name} | {'; '.join(error_logs)}")
        else:
            draw_result(img, item, true_dir / img.name)

    result_metrics = {k: (v[0], v[1], round(v[0] / v[1], 4) if v[1] else 0) for k, v in metrics.items()}
    tqdm.write(f"评估完成: {result_metrics}")
    return result_metrics, container_counts


def display_width(text: str) -> int:
    """终端显示宽度：中文占两格。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def format_ratio(num: int, den: int) -> str:
    value = f"{num / den:.4f}" if den else "-"
    frac = f"({num}/{den})"
    return f"{value:<6} {frac:<11}"


def print_container_report(counts: dict) -> None:
    """逐类打印召回率、准确率，括号里是图片数；分母为 0 时显示 -。"""
    tqdm.write("========== 容器逐类 ==========")
    tqdm.write("召回率 = 预测对的 / 标注有该类的图片，准确率 = 预测对的 / 预测有该类的图片")
    width = max((display_width(name) for name in counts), default=0)
    for name, c in counts.items():
        pad = " " * (width - display_width(name))
        tqdm.write(
            f"{name}{pad}  召回率 {format_ratio(c['tp'], c['gt'])}  准确率 {format_ratio(c['tp'], c['pred'])}".rstrip()
        )

# =========================
# main
# =========================
def main():
    input_path = project_path(INPUT_PATH)
    paths, input_dir = get_input_images(input_path)
    tqdm.write(f"输入: {input_path}")
    tqdm.write(f"图片数量: {len(paths)}")

    device = torch.device(DEVICE)
    run = load_run(project_path(RUN_DIR), device, ckpt_name=CKPT_NAME)
    run.input_dir_name = input_dir.name

    predictor = OvenPredictor(run, device)
    tqdm.write("模型加载完成")
    labels = {str(path): load_label(path, run.schema) for path in paths}
    models = {key: device_model_for(label, run.profile) for key, label in labels.items()}
    num_passed = sum(model is not None for model in models.values())
    tqdm.write(f"型号：{num_passed} 张传入型号，{len(paths) - num_passed} 张检索特征库（部署时都会传入型号）")

    results = []
    for path in tqdm(paths, desc="推理"):  # batch=1，逐张推理
        image = read_image_rgb(str(path))
        result = predictor.predict([image], device_model=models[str(path)], with_scores=WITH_SCORES)[0]
        results.append({"image": str(path), **result})

    # =====================
    # 评估 + 可视化
    # =====================
    score, container_counts = evaluate_results(run, results, labels)
    tqdm.write("========== Accuracy ==========")

    for k,v in score.items():
        tqdm.write(f"{k}: {v[0]}/{v[1]} acc={v[2]}")

    print_container_report(container_counts)
    tqdm.write("==============================")

if __name__=="__main__":
    main()