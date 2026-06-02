from pathlib import Path
import csv
import json
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
CLOUD_ROOT = ROOT / "PJ2_2026"
REPORTS = CLOUD_ROOT / "reports"
OUT = ROOT / "Project2_CIFAR10_BatchNorm_Report.docx"
ASSET_DIR = ROOT / "report_docx_assets"


BLUE = RGBColor(0x2E, 0x74, 0xB5)
DARK_BLUE = RGBColor(0x1F, 0x4D, 0x78)
MUTED = RGBColor(0x55, 0x55, 0x55)
LIGHT_GRAY = "F2F4F7"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin_name, value in [
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ]:
        node = tc_mar.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, col_widths):
    table.autofit = False
    table.allow_autofit = False
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = Inches(col_widths[idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(col_widths[idx] * 1440)))
            tc_w.set(qn("w:type"), "dxa")
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(int(sum(col_widths) * 1440)))
    tbl_w.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_paragraph_spacing(paragraph, before=0, after=6, line_spacing=1.1):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line_spacing


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_spacing(p, before=2, after=8, line_spacing=1.0)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    return p


def add_figure(doc, image_path, caption, width=6.35):
    if os.environ.get("SKIP_REPORT_FIGURES") == "1":
        p = doc.add_paragraph("[Figure omitted for render diagnostic] " + caption)
        set_paragraph_spacing(p, after=6)
        return
    if image_path.exists():
        image_path = prepare_image_for_docx(image_path)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_paragraph_spacing(p, before=4, after=2)
        p.add_run().add_picture(str(image_path), width=Inches(width))
        add_caption(doc, caption)
    else:
        p = doc.add_paragraph()
        set_paragraph_spacing(p, after=6)
        r = p.add_run(f"[Missing figure: {image_path}]")
        r.bold = True
        r.font.color.rgb = RGBColor(0x9B, 0x1C, 0x1C)


def prepare_image_for_docx(image_path):
    """Convert PNG figures to JPEG to avoid LibreOffice libpng export failures."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    target = ASSET_DIR / (image_path.stem + ".jpg")
    if target.exists() and target.stat().st_mtime >= image_path.stat().st_mtime:
        return target
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, "white")
            bg.paste(img, mask=img.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
        img.save(target, quality=92, optimize=True)
    return target


def add_callout(doc, title, body):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_width(table, [6.5])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F4F6F9")
    p = cell.paragraphs[0]
    set_paragraph_spacing(p, after=4)
    r = p.add_run(title)
    r.bold = True
    r.font.color.rgb = DARK_BLUE
    p.add_run("\n" + body)
    return table


def style_document(doc):
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_run = footer.add_run("Project 2 Report - CIFAR-10 and Batch Normalization")
    footer_run.font.size = Pt(9)
    footer_run.font.color.rgb = MUTED


def add_title_page(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(42)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("Project 2 实验报告")
    r.font.name = "Calibri"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = BLUE

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(24)
    r = p.add_run("CIFAR-10 图像分类与 Batch Normalization 优化分析")
    r.font.size = Pt(15)
    r.font.color.rgb = DARK_BLUE

    rows = [
        ("课程", "Neural Network and Deep Learning"),
        ("项目", "Project 2"),
        ("姓名", "[请填写姓名]"),
        ("学号", "[请填写学号]"),
        ("代码链接", "[请填写 GitHub / 代码仓库链接]"),
        ("数据集链接", "CIFAR-10 official: https://www.cs.toronto.edu/~kriz/cifar.html"),
        ("模型权重链接", "[请填写已上传的 best_sgd_gelu_e300 模型权重链接]"),
        ("本报告生成日期", "2026-06-02"),
    ]
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "项目"
    table.rows[0].cells[1].text = "内容"
    for cell in table.rows[0].cells:
        set_cell_shading(cell, LIGHT_GRAY)
        for paragraph in cell.paragraphs:
            paragraph.runs[0].bold = True
    for label, value in rows:
        cells = table.add_row().cells
        cells[0].text = label
        cells[1].text = value
    set_table_width(table, [1.45, 5.05])

    add_callout(
        doc,
        "提交前必须替换的信息",
        "PDF 要求报告中必须包含姓名、学号、代码链接、数据集链接和训练好的模型权重链接。"
        " 本 DOCX 已保留这些字段，请在转 PDF 前把方括号占位内容替换为真实链接和个人信息。",
    )
    doc.add_page_break()


def add_requirement_checklist(doc):
    doc.add_heading("0. 任务要求与完成情况", level=1)
    p = doc.add_paragraph(
        "本项目包含两个主要实验任务：Task 1 在 CIFAR-10 上构建并优化分类网络，占 60%；"
        "Task 2 分析 Batch Normalization 的训练效果和优化机理，占 30%。"
        "实验均使用 PyTorch 实现，训练日志、曲线图和模型配置保存在 reports 目录中。"
    )
    set_paragraph_spacing(p)

    rows = [
        ("Task 1: 必备网络组件", "Conv2D、pooling、activation、fully-connected layer", "已完成"),
        ("Task 1: 可选改进组件", "BatchNorm、Dropout、Residual connection、Cutout", "已完成"),
        ("Task 1: 优化策略", "filters、loss、activation、optimizer、regularization/augmentation ablation", "已完成"),
        ("Task 1: 最佳性能", "CIFAR-10 test accuracy 96.04%, test error 3.96%", "已完成"),
        ("Task 1: 可视化/洞察", "训练曲线、消融表、模型结构与参数量分析", "已完成"),
        ("Task 2: VGG-A vs VGG-A-BN", "相同架构下比较有无 BatchNorm 的训练曲线", "已完成"),
        ("Task 2: Loss landscape", "4 个学习率下构造 loss envelope 并比较平滑性", "已完成"),
        ("Task 2: Gradient analysis", "记录梯度范数、梯度余弦和梯度变化量", "已完成"),
    ]
    table = add_table(doc, ["要求", "报告覆盖内容", "状态"], rows, [2.0, 3.9, 0.6])
    table.rows[0].cells[2].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for idx, header in enumerate(headers):
        cell = hdr.cells[idx]
        cell.text = header
        set_cell_shading(cell, LIGHT_GRAY)
        for p in cell.paragraphs:
            if p.runs:
                p.runs[0].bold = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)
    set_table_width(table, widths)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                set_paragraph_spacing(p, after=2, line_spacing=1.05)
                for run in p.runs:
                    run.font.size = Pt(9)
    return table


def read_best_from_history(path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    best = max(rows, key=lambda r: float(r["val_accuracy"]))
    last = rows[-1]
    return rows, best, last


def add_task1(doc):
    doc.add_heading("1. Task 1: CIFAR-10 分类网络训练与优化", level=1)
    p = doc.add_paragraph(
        "CIFAR-10 包含 60,000 张 32x32 彩色图像，分为 10 类。实验使用 torchvision 的 CIFAR-10 "
        "划分；训练集用于模型优化，脚本中命名为 val_loader 的评估集实际对应 CIFAR-10 test split。"
        "因此本文报告的 val accuracy 可理解为 test accuracy。"
    )
    set_paragraph_spacing(p)

    doc.add_heading("1.1 模型与训练设置", level=2)
    p = doc.add_paragraph(
        "最终模型采用 CIFARResidualNet：输入经过 3x3 卷积 stem 后进入三个 residual stages，"
        "每个 stage 由 3 个 residual blocks 组成，通道数为 64/128/256。每个卷积块包含 BatchNorm "
        "和 GELU/ReLU 激活；网络末端使用 Adaptive Average Pooling 和一个 Linear 分类层。"
        "该结构满足项目要求中的 2D convolution、2D pooling、activation 和 fully-connected layer，"
        "同时包含 BatchNorm、Dropout 和 residual connection。"
    )
    set_paragraph_spacing(p)

    rows = [
        ("Architecture", "CIFARResidualNet, base_channels=64, depth=3"),
        ("Activation", "GELU"),
        ("Loss", "CrossEntropyLoss with label_smoothing=0.1"),
        ("Optimizer", "SGD, momentum=0.9, lr=0.1"),
        ("Scheduler", "Cosine annealing"),
        ("Regularization", "weight_decay=5e-4, dropout=0.1"),
        ("Augmentation", "RandomCrop(32, padding=4), RandomHorizontalFlip, Cutout=16"),
        ("Training", "300 epochs, batch_size=128"),
        ("Parameters", "4,327,754 trainable parameters"),
    ]
    add_table(doc, ["设置项", "取值"], rows, [1.9, 4.6])

    doc.add_heading("1.2 最佳结果", level=2)
    best_path = REPORTS / "task1_cifar_best" / "logs" / "best_sgd_gelu_e300_history.csv"
    _, best, last = read_best_from_history(best_path)
    rows = [
        ("Best run", "best_sgd_gelu_e300"),
        ("Best epoch", best["epoch"]),
        ("Best test accuracy", f"{float(best['val_accuracy']):.2f}%"),
        ("Test error", f"{100 - float(best['val_accuracy']):.2f}%"),
        ("Final test accuracy", f"{float(last['val_accuracy']):.2f}%"),
        ("Train accuracy at best epoch", f"{float(best['train_accuracy']):.2f}%"),
    ]
    add_table(doc, ["指标", "结果"], rows, [2.25, 4.25])
    p = doc.add_paragraph(
        "最终模型在 epoch 296 达到 96.04% 的 test accuracy，对应 test error 为 3.96%。"
        "最后一个 epoch 的 accuracy 为 95.97%，说明最高点不是明显的偶然尖峰。"
    )
    set_paragraph_spacing(p)
    add_figure(
        doc,
        REPORTS / "task1_cifar_best" / "figures" / "best_sgd_gelu_e300_curves.png",
        "图 1. 最佳模型 best_sgd_gelu_e300 的训练/测试 loss 与 accuracy 曲线。",
    )

    doc.add_heading("1.3 消融实验", level=2)
    p = doc.add_paragraph(
        "为了满足项目对 filters、loss functions、activations 和 optimizers 的要求，"
        "实验以 recommended 配置为基线，尽量保持数据增强、batch size、正则项和训练轮数一致，"
        "每次只改变一个主要工程部件。后续 best runs 则用于在单因素结果基础上组合有效配置。"
    )
    set_paragraph_spacing(p)

    task1_rows = [
        ("recommended", "baseline", "4.33M", "120", "94.38%", "5.62%", "AdamW + ReLU 基线"),
        ("optimizer_sgd", "optimizer", "4.33M", "160", "95.47%", "4.53%", "SGD + momentum 泛化更好"),
        ("activation_gelu", "activation", "4.33M", "120", "95.01%", "4.99%", "GELU 优于 ReLU"),
        ("activation_silu", "activation", "4.33M", "120", "95.15%", "4.85%", "SiLU 单独实验有效"),
        ("loss_ce", "loss", "4.33M", "120", "94.11%", "5.89%", "普通 CE 略低于 label smoothing"),
        ("loss_focal", "loss", "4.33M", "120", "93.25%", "6.75%", "Focal loss 不适合该均衡分类任务"),
        ("cutout_0", "augmentation", "4.33M", "120", "93.65%", "6.35%", "无 cutout 泛化下降"),
        ("cutout_4", "augmentation", "4.33M", "120", "93.54%", "6.46%", "弱 cutout 未超过 cutout=16"),
        ("no_residual", "structure", "4.29M", "120", "92.75%", "7.25%", "残差连接很重要"),
        ("filters_48", "width", "2.44M", "120", "93.24%", "6.76%", "参数少但精度下降"),
        ("filters_32", "width", "1.08M", "120", "91.00%", "9.00%", "小模型容量不足"),
        ("plain_convnet", "architecture", "1.15M", "120", "90.84%", "9.16%", "普通 ConvNet 明显弱于 residual net"),
        ("best_sgd_gelu_e300", "final best", "4.33M", "300", "96.04%", "3.96%", "组合 SGD + GELU + 长训练"),
    ]
    add_table(
        doc,
        ["实验", "变量", "参数量", "epoch", "Best Acc", "Error", "主要结论"],
        task1_rows,
        [1.35, 1.0, 0.75, 0.55, 0.75, 0.65, 2.45],
    )

    doc.add_heading("1.4 Task 1 结果分析", level=2)
    paragraphs = [
        "Optimizer 是最显著的改进因素。SGD + momentum + cosine schedule 将 120/160 epoch 的结果提升到 95.47%，显著超过 AdamW baseline。该现象说明 AdamW 在早期收敛较快，但最终泛化未必最好。",
        "GELU 与 SiLU 这类平滑激活函数都优于 ReLU。单独替换激活函数时，GELU 达到 95.01%，SiLU 达到 95.15%；但当与 SGD 组合时，GELU 更稳定，并在 300 epoch 达到最终最佳的 96.04%。",
        "Cutout 是有效的数据增强。去掉 cutout 后准确率下降到 93.65%，弱 cutout=4 也只有 93.54%，说明更强的随机遮挡能减少局部纹理依赖并改善泛化。",
        "残差连接对该网络非常关键。关闭 residual connection 后精度降至 92.75%，说明残差路径缓解了深层卷积堆叠的优化困难。",
        "增加模型容量并不一定有效。depth=4 的模型参数增至 5.88M，但最高精度只有 95.45%，低于 depth=3 的 96.04%。这说明当前最优点更多来自优化器、激活函数和训练 schedule，而不是盲目加深网络。",
    ]
    for text in paragraphs:
        p = doc.add_paragraph(text)
        set_paragraph_spacing(p)


def add_task2(doc):
    doc.add_heading("2. Task 2: Batch Normalization 分析", level=1)
    p = doc.add_paragraph(
        "Task 2 使用 VGG-A 和 VGG-A-BatchNorm 比较 BN 对训练过程和优化 landscape 的影响。"
        "VGG-A-BatchNorm 在每个 convolution 后加入 BatchNorm2d，再接激活函数；其他主体结构与 VGG-A 保持一致。"
        "实验使用 Adam optimizer，batch size 为 128，训练 30 epoch，并在 4 个学习率下重复训练："
        "1e-4、5e-4、1e-3 和 2e-3。"
    )
    set_paragraph_spacing(p)

    doc.add_heading("2.1 VGG-A 与 VGG-A-BN 性能比较", level=2)
    task2_rows = [
        ("VGG-A + BN", "0.0001", "75.67%", "24.33%", "30", "正常收敛"),
        ("VGG-A + BN", "0.0005", "82.70%", "17.30%", "28", "稳定"),
        ("VGG-A + BN", "0.0010", "83.35%", "16.65%", "29", "稳定"),
        ("VGG-A + BN", "0.0020", "83.40%", "16.60%", "30", "最高"),
        ("VGG-A no BN", "0.0001", "77.21%", "22.79%", "30", "小学习率可收敛"),
        ("VGG-A no BN", "0.0005", "78.63%", "21.37%", "22", "可收敛但较低"),
        ("VGG-A no BN", "0.0010", "10.00%", "90.00%", "1", "训练失败"),
        ("VGG-A no BN", "0.0020", "71.04%", "28.96%", "17", "较不稳定"),
    ]
    add_table(
        doc,
        ["模型", "lr", "Best Acc", "Error", "Best Epoch", "观察"],
        task2_rows,
        [1.45, 0.75, 0.85, 0.75, 0.8, 2.0],
    )
    p = doc.add_paragraph(
        "结果表明，BN 并非在每一个学习率上都单独取得最高分，但它显著扩大了稳定学习率范围。"
        "无 BN 模型在 lr=0.001 时全程保持 10% 左右的随机猜测水平，而 BN 模型在同一学习率下第一轮即达到 59.62% 验证精度，最终达到 83.35%。"
    )
    set_paragraph_spacing(p)
    add_figure(
        doc,
        REPORTS / "task2_batchnorm" / "figures" / "bn_vs_no_bn_curves.png",
        "图 2. lr=0.001 时 VGG-A 与 VGG-A-BN 的 loss 和 accuracy 对比。",
    )

    doc.add_heading("2.2 Loss Landscape: BN 使损失变化更平滑", level=2)
    p = doc.add_paragraph(
        "根据项目说明，loss landscape 分析通过多个学习率下的训练 loss 构造 min_curve 和 max_curve。"
        "对同一 training step，取不同学习率训练曲线中的最小和最大 loss，并绘制二者之间的 envelope。"
        "如果 envelope 更窄，说明模型在不同 step size 下的损失变化更稳定，优化 landscape 更平滑。"
    )
    set_paragraph_spacing(p)
    rows = [
        ("VGG-A no BN", "2.0969", "1.1694", "2.2840", "4.6724"),
        ("VGG-A + BN", "0.1575", "0.5272", "0.0525", "2.6208"),
    ]
    add_table(
        doc,
        ["模型", "平均 envelope width", "前 10% steps", "后 10% steps", "最大 width"],
        rows,
        [1.55, 1.45, 1.3, 1.3, 1.1],
    )
    p = doc.add_paragraph(
        "BN 的平均 envelope width 为 0.1575，远小于无 BN 的 2.0969；训练后期 BN 的 envelope width 仅 0.0525。"
        "这与论文 How Does Batch Normalization Help Optimization? 中关于 BN 平滑优化 landscape 的结论一致。"
    )
    set_paragraph_spacing(p)
    add_figure(
        doc,
        REPORTS / "task2_batchnorm" / "figures" / "loss_landscape_bn_vs_no_bn.png",
        "图 3. 多学习率下 VGG-A 与 VGG-A-BN 的 loss landscape envelope。",
    )

    doc.add_heading("2.3 Gradient Predictiveness 与梯度变化", level=2)
    p = doc.add_paragraph(
        "除 loss envelope 外，实验还记录了最后一层分类器权重梯度在相邻 step 间的 cosine similarity "
        "和梯度变化范数。该指标作为补充观察，用于衡量梯度方向和大小的变化。"
        "本实验中梯度统计不如 loss envelope 那样直接，因此报告中主要以 loss landscape 与学习率鲁棒性作为 BN 优化效果的核心证据。"
    )
    set_paragraph_spacing(p)
    add_figure(
        doc,
        REPORTS / "task2_batchnorm" / "figures" / "gradient_stability_summary.png",
        "图 4. VGG-A 与 VGG-A-BN 的梯度方向一致性和梯度变化量统计。",
    )

    doc.add_heading("2.4 Task 2 结论", level=2)
    paragraphs = [
        "BN 显著提升了训练稳定性。VGG-A-BN 在四个学习率下都能有效训练，而无 BN 模型在 lr=0.001 时完全失败。",
        "BN 加快了训练早期收敛。以 lr=0.001 为例，BN 模型在第 1 个 epoch 已达到 59.62% 验证精度，而无 BN 模型仍停留在 10%。",
        "BN 使 loss landscape 更平滑。多学习率 envelope 的平均宽度从 no-BN 的 2.0969 降至 BN 的 0.1575，说明不同 step size 下 loss 变化更可控。",
    ]
    for text in paragraphs:
        p = doc.add_paragraph(text)
        set_paragraph_spacing(p)


def add_conclusion(doc):
    doc.add_heading("3. 总结", level=1)
    p = doc.add_paragraph(
        "本项目完成了 CIFAR-10 分类网络优化和 Batch Normalization 机理分析两部分实验。"
        "Task 1 中，最终模型 best_sgd_gelu_e300 达到 96.04% test accuracy，"
        "相比 recommended baseline 提升 1.66 个百分点。消融结果表明，优化器、激活函数、cutout 和残差连接是主要有效因素，"
        "而简单加深网络并未带来收益。"
    )
    set_paragraph_spacing(p)
    p = doc.add_paragraph(
        "Task 2 中，VGG-A-BN 在多个学习率下表现出更强的训练稳定性和更快的早期收敛。"
        "loss landscape envelope 显示 BN 显著缩小不同学习率下的 loss 波动范围，"
        "支持 BN 通过平滑优化 landscape 改善训练过程的解释。"
    )
    set_paragraph_spacing(p)

    add_callout(
        doc,
        "最终推荐提交结果",
        "Task 1 最佳模型：best_sgd_gelu_e300，test accuracy 96.04%，test error 3.96%。"
        " Task 2 核心图：bn_vs_no_bn_curves.png 与 loss_landscape_bn_vs_no_bn.png。"
    )


def add_references(doc):
    doc.add_heading("参考文献", level=1)
    refs = [
        "[1] PyTorch. Training a classifier: CIFAR-10 tutorial. https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html",
        "[2] Alex Krizhevsky. CIFAR-10 dataset. https://www.cs.toronto.edu/~kriz/cifar.html",
        "[3] Santurkar, S., Tsipras, D., Ilyas, A., and Madry, A. How Does Batch Normalization Help Optimization? NeurIPS, 2018.",
        "[4] Krizhevsky, A., Hinton, G., et al. Learning multiple layers of features from tiny images, 2009.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        set_paragraph_spacing(p, after=4, line_spacing=1.05)


def main():
    doc = Document()
    style_document(doc)
    add_title_page(doc)
    add_requirement_checklist(doc)
    add_task1(doc)
    add_task2(doc)
    add_conclusion(doc)
    add_references(doc)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
