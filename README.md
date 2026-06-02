# Project 2：CIFAR-10 图像分类与 Batch Normalization 分析

本仓库为 **Neural Network and Deep Learning** 课程 Project 2 的代码与实验记录。项目主要包含两个任务：

- **Task 1：** 在 CIFAR-10 上构建、训练并优化图像分类网络。
- **Task 2：** 比较 VGG-A 与 VGG-A-BatchNorm，分析 Batch Normalization 对训练稳定性和优化过程的影响。

## 目录结构

```text
codes/VGG_BatchNorm/
  train_cifar.py             # Task 1 训练入口
  run_ablation.py            # Task 1 消融实验脚本
  eval_cifar.py              # CIFAR-10 checkpoint 评估脚本
  VGG_Loss_Landscape.py      # Task 2 BN 对比与 loss landscape 实验
  train_utils.py             # 通用训练工具
  metrics.py                 # accuracy 与参数量统计
  data/loaders.py            # CIFAR-10 DataLoader 与数据增强
  models/vgg.py              # VGG-A、VGG-A-BN、CIFAR residual model
  utils/nn.py                # 权重初始化工具

reports/                     # 实验日志和图像
pic/                         # 作业说明中的参考图片
scripts/build_project2_report.py
Project2_CIFAR10_BatchNorm_Report.docx
project_2_2026.pdf           # 作业说明
```

注意：CIFAR-10 数据集压缩包、解压后的数据集、模型权重 checkpoint 不建议上传到 GitHub。训练好的模型权重应上传到 Google Drive、网盘或其它文件托管服务，并在最终 PDF 报告中给出链接。

## 环境配置

安装依赖：

```bash
pip install -r requirements.txt
```

如果需要使用 CUDA 训练，请根据自己的 CUDA 版本安装对应的 PyTorch GPU 版本。可以参考 PyTorch 官网安装命令。

## 数据集

实验使用 `torchvision.datasets.CIFAR10`。默认数据目录为：

```text
codes/VGG_BatchNorm/data/
```

如果本地没有 CIFAR-10，脚本会自动下载。数据集目录和压缩包已在 `.gitignore` 中排除，不应提交到 GitHub。

## Task 1：CIFAR-10 分类实验

### Recommended baseline

```bash
cd codes/VGG_BatchNorm

python train_cifar.py \
  --run-name recommended \
  --epochs 120 \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda \
  --output-dir ../../reports/task1_cifar \
  --model residual \
  --base-channels 64 \
  --depth 3 \
  --activation relu \
  --loss label_smoothing \
  --label-smoothing 0.1 \
  --optimizer adamw \
  --lr 0.001 \
  --weight-decay 0.0005 \
  --dropout 0.1 \
  --scheduler cosine \
  --cutout 16
```

### 消融实验

`run_ablation.py` 以 recommended 配置为基线，在大多数实验中保持相同的数据增强和正则化设置，只改变一个主要变量，方便比较不同工程部件的影响。

```bash
cd codes/VGG_BatchNorm

python run_ablation.py \
  --epochs 120 \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda \
  --output-dir ../../reports/task1_cifar_ablation \
  --only cutout_0,cutout_4,filters_32,filters_48,activation_gelu,activation_silu,loss_ce,loss_focal,optimizer_sgd,no_residual,plain_convnet
```

消融实验覆盖：

- 不同 filters / 模型宽度
- 不同 activation functions
- 不同 loss functions
- 不同 optimizer
- residual connection
- cutout 数据增强
- 普通 ConvNet 与 residual model 对比

### 最佳模型

最终最佳配置为 `SGD + GELU + label smoothing + residual connection + cutout`：

```bash
cd codes/VGG_BatchNorm

python train_cifar.py \
  --run-name best_sgd_gelu_e300 \
  --epochs 300 \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda \
  --output-dir ../../reports/task1_cifar_best \
  --model residual \
  --base-channels 64 \
  --depth 3 \
  --activation gelu \
  --loss label_smoothing \
  --label-smoothing 0.1 \
  --optimizer sgd \
  --lr 0.1 \
  --momentum 0.9 \
  --weight-decay 0.0005 \
  --dropout 0.1 \
  --scheduler cosine \
  --cutout 16
```

最佳实验结果：

| Run | 参数量 | Best epoch | Accuracy | Error |
|---|---:|---:|---:|---:|
| `best_sgd_gelu_e300` | 4.33M | 296 | 96.04% | 3.96% |

## Task 2：Batch Normalization 分析

Task 2 比较 VGG-A 与 VGG-A-BatchNorm，并使用多个 learning rate 观察训练稳定性、loss landscape 和梯度变化。

```bash
cd codes/VGG_BatchNorm

python VGG_Loss_Landscape.py \
  --models both \
  --epochs 30 \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda \
  --lrs 0.001,0.002,0.0001,0.0005 \
  --compare-lr 0.001 \
  --output-dir ../../reports/task2_batchnorm
```

主要输出文件：

```text
reports/task2_batchnorm/summary.csv
reports/task2_batchnorm/loss_landscape_envelope.csv
reports/task2_batchnorm/figures/bn_vs_no_bn_curves.png
reports/task2_batchnorm/figures/loss_landscape_bn_vs_no_bn.png
reports/task2_batchnorm/figures/gradient_stability_summary.png
```

说明：当前脚本默认对不同 learning rate 使用相同随机种子，以保证学习率比较更公平。如果想显式测试随机种子敏感性，可以添加：

```bash
--vary-seed-by-lr
```

## 实验报告

报告草稿文件为：

```text
Project2_CIFAR10_BatchNorm_Report.docx
```

在转换为 PDF 并提交前，需要补全：

- 姓名
- 学号
- GitHub 代码链接
- 数据集链接
- 训练好的模型权重链接

作业说明要求最终 PDF 中必须包含代码链接、数据集链接和模型权重链接。

## 复现实验结果

如果需要评估训练好的 checkpoint，可以使用：

```bash
cd codes/VGG_BatchNorm

python eval_cifar.py \
  --checkpoint ../../reports/task1_cifar_best/models/best_sgd_gelu_e300/best.pth \
  --device cuda
```

如果 checkpoint 存放在网盘下载后的其它目录，请替换 `--checkpoint` 后的路径。

## GitHub 上传注意事项

请不要提交以下内容：

- CIFAR-10 数据集压缩包和解压目录
- `.pth` / `.pt` / `.ckpt` 模型权重
- `__pycache__`
- 嵌套重复解压目录 `PJ2_2026/`
- 临时渲染目录和 Word 临时文件

建议将模型权重单独上传到网盘，并在报告中提供链接。

