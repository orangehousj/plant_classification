# 图像分类训练脚本README
## 一、项目概述
本项目基于PyTorch框架搭建，构建了一套完整的流程，涵盖数据加载、预处理、模型训练以及结果可视化。

## 二、文件结构
```
项目根目录
├── train.py                        # 主训练脚本
├── helper
│   └── models.py                   # 模型获取模块
│   └── resnet.py                   # resnet模型定义文件
├── tools
│   └── dataset_preprocess.py     # 生成标签文件工具
│   └── readme.md                 # 生成标签文件工具 说明文档
├── dataset
│   ├── images                      # 图像数据存储目录
│   └── label_file
│       ├── train.txt   # 训练集标签文件
│       ├── val.txt     # 验证集标签文件
│       └── test.txt    # 测试集标签文件
```

## 三、环境配置
### 工具使用说明
- **数据集预处理工具**：运行以下命令，可按指定比例划分数据集并生成标签文件。
```bash
python3 tools/dataset_preprocess.py
```

## 四、参数说明
运行脚本时，可通过命令行参数对训练过程进行灵活配置：

你希望我为这段图像分类训练脚本的参数配置代码，详细解释其中每个超参数的具体含义，并以 Markdown 格式呈现。以下是按类别整理的超参数说明：

| 参数名 | 类型 | 默认值 | 详细含义 |
|--------|------|--------|----------|
| **数据参数** | - | - | - |
| `--base_path` | str | `./dataset/images` | 图像数据的根目录路径，训练/验证/测试集的图像文件都会从该目录下读取 |
| `--label_file_train` | str | `./dataset/label_file/train.txt` | 训练集标签文件的路径，文件中通常包含图像文件名与对应类别标签的映射关系 |
| `--label_file_val` | str | `./dataset/label_file/val.txt` | 验证集标签文件的路径，用于训练过程中评估模型性能，调整训练策略 |
| `--label_file_test` | str | `./dataset/label_file/test.txt` | 测试集标签文件的路径（注：代码注释误写为“验证集”），用于训练完成后最终评估模型泛化能力 |
| **模型参数** | - | - | - |
| `--model_name` | str | `custom` | 选用的模型架构名称，可选值为 `custom`（自定义模型）、`resnet18`、`resnet34`，决定模型的网络结构 |
| `--load_pretrained` | bool | `False` | 是否加载预训练权重（通过 `action="store_true"` 实现，不加该参数时为 `False`，添加则为 `True`），是迁移学习的核心参数，能提升小数据集上的训练效果 |
| `--num_classes` | int | `4` | 图像分类的类别数量，需与数据集的实际类别数一致，决定模型最后一层输出维度 |
| **训练参数** | - | - | - |
| `--batch_size` | int | `32` | 每次迭代输入模型的样本数量，需根据 GPU 显存大小调整：显存不足时减小该值，显存充足时增大以提升训练效率 |
| `--learning_rate` | float | `0.001` | 优化器的初始学习率，是核心超参数：过大易导致训练不收敛，过小则训练速度慢、易陷入局部最优 |
| `--epochs` | int | `300` | 训练的总轮次，即整个训练集被模型学习的次数：轮次过少易欠拟合，过多易过拟合，需结合验证集性能调整 |
| **实验管理参数** | - | - | - |
| `--save_fig_name` | str | `exp2` | 训练结果图表（如损失曲线、准确率曲线）的保存名称，用于区分不同实验的结果，方便后续对比分析 |

## 六、模型训练使用方法
1. 在命令行中运行脚本，并根据实际需求调整参数。例如：
```bash
python3 train.py  --model_name custom --batch_size 512  --learning_rate 0.001 --epochs 300 --save_fig_name custom_512_1e3_300
```
经常调整的参数就下面几个，不写就按照默认的
```bash

python3 train.py  --model_name resnet18  --load_pretrained --batch_size 256  --learning_rate 0.001 --epochs 300 --save_fig_name resnet18_256_1e3_300
```
2. 训练结束后，项目根目录下会生成训练结果图表文件，文件名由`--save_fig_name`参数指定。 
