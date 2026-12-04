# dinov3_machine

基于 DINOv3 的一体机多任务视觉识别模型。输入一张图片，输出：是否一体机内部、设备型号（部署时由业务传入；不传时按特征库检索，库外型号输出"未知型号"）、是否有食物、容器（多标签 10 类）、附件（多标签 13 类）和层位（附件所在的层，只识别最上层：0 = 平放在底板上，1～N = 导轨层；没有附件、或只有转轴烤叉/旋转烤串时为 null）。

整体方案见 [docs/oven-multitask-design.md](docs/oven-multitask-design.md)，使用方法见 [script/0-使用方法.md](script/0-使用方法.md)。

## 从标注到部署

标注和导出在标注台仓库 `ATTR_LABEL_VUE` 中做，其余在本仓库做；两个仓库放在同一级目录，各用自己的 Python 环境。首次使用先完成下面的“环境准备”。

| 步骤 | 仓库 | 做什么 | 详细说明 |
|---|---|---|---|
| 1. 标注 | ATTR_LABEL_VUE | 在标注台标注并复核 | 该仓库 README |
| 2. 导出训练数据 | ATTR_LABEL_VUE | 先加 `--dry-run` 核对汇总，再正式导出 | 该仓库 README 的“导出 dinov3_machine 训练数据” |
| 3. 预检 | 本仓库 | 把 `data.root` 改成导出目录，检查标注和划分 | [使用方法](script/0-使用方法.md)第 1 节 |
| 4. 训练 | 本仓库 | 后台训练，结束后自动建型号特征库、标定阈值、评估测试集 | 使用方法第 2、3 节 |
| 5. 看结果 | 本仓库 | `output/oven/<run>/` 中的 `test_report.json`、`training_curves.png` | 使用方法第 5 节 |
| 6. 导出 ONNX | 本仓库 | 导出部署包，并核对 PT 与 ONNX 的输出 | 使用方法第 7 节 |
| 7. 部署 | 业务项目 | 复制 `script/onnx_code/` 和部署包，不需要 PyTorch | [onnx_code/README.md](script/onnx_code/README.md) |

```bash
# 2. 导出：在标注台仓库和它的环境中运行，核对汇总后去掉 --dry-run 正式导出
cd ../ATTR_LABEL_VUE
python scripts/export_dinov3_dataset.py \
  --src /标注数据目录 \
  --dst ../dinov3_machine/data/01-train_data \
  --device-profile ../dinov3_machine/configs/device_profile.json \
  --dry-run

# 3. 预检：回到本仓库和训练环境，先把 configs/default_oven.yaml 的 data.root 改成导出时打印的目录
cd ../dinov3_machine
python script/02-checkTrainData.py --config configs/default_oven.yaml

# 4. 训练：GPU_ID 选一张空闲的卡，日志路径以打印的为准
GPU_ID=0 bash script/3-启动训练.sh

# 6. 导出 ONNX：部署包在 output/oven/<run>/onnx
python script/6-export_onnx.py --run output/oven/<run>
```

新增或删除型号时，标注台的 `config/labels.json` 和本仓库的 `configs/device_profile.json` 要一起改。只有标注台有的型号，导出时会整批跳过。

## 环境准备

正式训练使用 Linux + NVIDIA GPU，建议 Python 3.11。先创建并激活环境，安装与训练机驱动匹配的 CUDA 版 PyTorch 和 torchvision，然后在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
git submodule update --init third_party/dinov3

# 确认预训练权重已复制到该位置；权重和训练数据都不在 Git 中
test -f data/model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth && echo 权重已就位
```

## 数据与训练说明

训练数据由标注台的导出脚本生成：按型号分层划分 train / val / test，内容相同的图片绑定到同一划分，同日重跑另建目录。旧版标注工具的原始数据改用本仓库的 `script/01-genTrainData.py`，输出格式相同，见使用方法第 1 节。训练时标注硬错误默认报错。

`02-checkTrainData.py` 使用真实训练解析器和 Dataset 入库校验，读取首个训练 batch，并检查跨划分的相同图片内容；报告默认写到 `output/preflight/data_check.json`。数据预检通过后再启动 GPU 训练。训练结束自动用最佳权重建库、标定阈值并评估测试集，输出在 `output/oven/<YYMMDD_HHMMSS>/`。同秒启动另建后缀目录；指定 `--output_dir` 时要求目录不存在或为空，续训用 `--resume <run>/ckpt_last.pt`。

需要逐型号重新训练验证时，可在阶段 2 完成后运行 `python script/4-留一型号验证.py --run output/oven/<run> --device cuda`。这是可选步骤，每个内腔组都要重训，耗时约为多次训练。

`device_model="未知"` / `"未知型号"` 表示明确非本司的设备内腔：保留 `is_oven=true`，参与可靠的食物、容器和附件训练，不参与公司型号和层位训练、不进入型号特征库。PK 采样使用独立的 `sampler.unknown_oven_ratio` 配额；`non_oven_ratio` 仍只表示非内腔图片。图片标注中显式出现的 `null` 表示确认没有（食物为 false，容器/附件为空列表）；缺失字段和食物的“遮挡”不监督。容器、附件里的“遮挡”是部分标注：列出的类别为正样本，未列出的类别不参与训练；附件的“遮挡”本身也是一个类别，表示有附件被盖住、认不出类型，不限哪一层，可以和看得清的附件同时标（如 `["烤架", "遮挡"]`）。层位的 `null` / `["无"]` 不训练，数字 `0` 才是底板层。层位指附件所在的层：没有附件时为 `null`，包括食物直接放在底板上；推理时也只在检测到附件（含“遮挡”）时输出层位。转轴烤叉、旋转烤串只看是否出现，判定层位时不算附件：只有它们时层位为 `null`，和其他附件同时出现时按其他附件判定。设备配置表中的 `accessories:null` 仍表示支持列表尚未配置。

层位只识别最上层：多层位图片在生成时取最上层（层号最大的一层）作为层位标签，原层位保存在训练 JSON 的 `source.rack_levels`（`01-genTrainData.py` 生成的为 `training_preparation.multi_rack_level`）。`device_profile.json` 的部分底板可用性、内腔分组、附件支持仍是占位值，正式训练前应核实。

各型号的张数看导出目录中的 `split_summary.json`。某个型号或外部未知设备在验证集、测试集里只有一两张时，相关指标及拒识阈值不足以证明泛化效果。图片分层随机划分仍可能将同一视频的相邻帧分到不同集合；应另做按拍摄场次或视频分组的独立测试。`20261017` 批次的统计和局限见 [training-readiness-20261017.md](docs/training-readiness-20261017.md)。

加载预训练骨干时，所有参数和持久缓冲区必须完整且形状匹配；缺失或不匹配会直接报错，停止训练。支持自动移除常见 checkpoint 前缀；额外的训练头权重不加载。

## 推理与导出

训练完成后的推理与导出均使用固定 `batch_size=1`，输入目录中的图片逐张处理：

```bash
# 先修改 5-infer-dir.py 顶部 RUN_DIR、INPUT_PATH、DEVICE，再运行（无命令行参数）
python script/5-infer-dir.py
python script/6-export_onnx.py --run output/oven/<run> --check_input <导出的数据目录>
python script/7-infer_onnx.py --onnx_dir output/oven/<run>/onnx --input <图片或目录> --device_model <型号>
```

`5-infer-dir.py` 是带标注对照的目录评估工具，按训练时的规则读同名 JSON，并像部署一样给有标注型号的图片传入标注型号；默认把可视化写到 `<run>/vis/<输入目录名>/`，无同名 JSON 的图片不保存对照图。ONNX 推理支持图片或目录输入，`--device_model` 传入实际型号（不传时检索特征库，只用于调试），结果保存为 JSON。

ONNX 输入固定为 `[1, 3, H, W]`，导出时使用传统 PyTorch ONNX 导出器，无需 `onnxscript`。`--check_images` 控制检查图片数量，每张均以 batch=1 验证；后处理结果先不传型号比较一遍，有标注型号的图片再传入型号比较一遍。合并或输出对齐检查失败时会报错停止。训练和验证的 batch size 仍由训练配置决定。

## 目录结构
```text
├── configs
│   ├── default_oven.yaml        # 训练配置（模型、类别表、数据、增强、采样、loss、训练、评估）
│   └── device_profile.json      # 设备配置表：rack_count / floor_usable / cavity_group / accessories
├── dino_finetune
│   ├── config.py                # 配置读取、校验与默认值
│   ├── labels.py                # 标注解析（1.x 导出格式 / 规范格式）与入库校验
│   ├── device.py                # Device Profile、检索特征库 DeviceGallery、tau 标定
│   ├── data.py                  # 预处理与增强、Dataset、PK 采样
│   ├── losses.py                # 掩码 loss、SupCon / ArcFace、层位 CE（邻层软标签）、多任务加权
│   ├── metrics.py               # 各头指标、型号检索、级联误差、阶段 2 阈值标定
│   ├── model
│   │   ├── oven.py              # AttnPool、各任务头、层数掩码、OvenMultiTaskModel
│   │   └── lora.py              # Q/V LoRA 注入与权重合并（默认开启）
│   └── utils
│       ├── ckpt.py              # 加载 DINOv3 骨干与预训练权重
│       └── training_monitor.py  # 指标 JSON 与训练曲线
├── script                       # 启动脚本与工具
└── train.py                     # 训练入口：阶段 1 联合训练 + 阶段 2 建库、标定与测试
```

## 与设计文档的对应

- 已实现：各任务头联合训练、可选 Q/V LoRA（默认开启）、建特征库、标定 tau / 逐类阈值 / 层位置信度阈值，以及 PT 推理、固定 batch=1 的 ONNX 导出和推理。`model.use_lora: false` 可训练冻结骨干基线，再用 `--init` 加载基线并开启 LoRA；`model.lora_last_n_blocks` 控制注入范围。
- tau 优先用验证集中的库内公司设备和真实外部设备标定；没有外部样本时，用“把该型号所在 cavity_group 临时移出特征库”近似留一型号验证，Proj Head 不重训。两种标定均不可用时，使用配置默认值。
- `script/4-留一型号验证.py` 实现了逐 cavity_group 留出重训、拒识与入库后识别评估。
- 尚未实现：阶段 3（原型条件 Rack Head 对比实验）、直接解冻骨干原始权重；不支持 `model.unfreeze_last_n_blocks`。
