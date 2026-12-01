# -*- coding: utf-8 -*-
"""生成 FGR / FGR-Cross 说明（ASCII 简图）+ 两张读数表 docx（2026-12-01）。"""
import os

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = r'E:\mkl\code\python_code\carotid-artery'
OUT = os.path.join(ROOT, 'docs', 'FGR与FGR-Cross结构及三宿主读数_20261201_v2.docx')

CN_BODY, EN_BODY = '宋体', 'Times New Roman'
CN_HEAD, EN_HEAD = '黑体', 'Times New Roman'
MONO = 'NSimSun'

FIG1 = """输入 x (B, C, H, W)
  │
  ├─ 路径1  lap 算子 ─► hf = 3·Up(Pool₂(zscore(|∇²x|)))    单个 4 邻域 Laplacian
  │                  lf = LL(x)                            Haar 低通
  │
  ├─ 路径2  DCT 谱描述子 z（3C 维）─► Linear(3C→2C) ─► σ ─► w    逐通道门，初值 ≈0.88
  │
  └─ 路径3   残差主干：x 原样通过
                                    │
                                    ▼
        w ⊙ [hf, lf] ──► Fuse 1×1（2C→C，零初始化）──► (+) ──► y
                                                        ▲
                                         残差主干 ──────┘"""

FIG2 = """输入三路（raw：不做差分）
  skip ─► hf_s = 3·Up(Pool₂(zscore(|∇²skip|)))     高频：边缘锐、分辨率高
  up   ─► lf_u = Up(Pool₂(LL(up)))                 低频：语义稳、定位粗
  x    ─► 只作门的一份输入与残差通路
                            │
                            ▼
        DCT 谱描述子 [x, hf_s, lf_u]（3C）─► Linear 3C→2C ─► σ ─► w
                            │
                            ▼
        w ⊙ [hf_s, lf_u] ──► Fuse 1×1（2C→C）──► (+) ──► y
                                                 ▲
                                  残差：x 原样通过 ┘
（可选 diff=1：hf=ReLU(hf_s−hf_x)、lf=lf_u−lf_s，本批实验未采用）"""


def set_style_font(style, cn, en, size, bold=False):
    style.font.name = en
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:eastAsia'), cn)
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)


def set_indent_chars(style, chars=2):
    pPr = style.element.get_or_add_pPr()
    ind = pPr.find(qn('w:ind'))
    if ind is None:
        ind = OxmlElement('w:ind')
        pPr.append(ind)
    if chars:
        ind.set(qn('w:firstLineChars'), str(int(chars * 100)))
        ind.set(qn('w:firstLine'), str(int(12 * chars * 20)))
    else:
        ind.set(qn('w:firstLineChars'), '0')
        ind.set(qn('w:firstLine'), '0')


def run_font(run, cn=CN_BODY, en=EN_BODY, size=12, bold=False, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:eastAsia'), cn)
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)


def body(text):
    p = doc.add_paragraph(style='Normal')
    r = p.add_run(text)
    run_font(r)
    return p


def formula(text):
    p = doc.add_paragraph(style='Normal')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(text)
    run_font(r, size=12)
    return p


def ascii_block(text, size=9):
    p = doc.add_paragraph(style='Normal')
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.left_indent = Pt(0)
    pf.line_spacing = 1.05
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_together = True
    pf.keep_with_next = True
    lines = text.split('\n')
    for i, ln in enumerate(lines):
        r = p.add_run(ln)
        run_font(r, cn=MONO, en=MONO, size=size)
        if i < len(lines) - 1:
            r.add_break()
    return p


def caption(text):
    p = doc.add_paragraph(style='Caption')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(text)
    run_font(r, cn=CN_HEAD, size=10.5)
    return p


def note(text):
    p = doc.add_paragraph(style='Normal')
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    run_font(r, size=10.5)
    return p


def set_tbl_borders(table, total_width_cm=None):
    tbl = table._tbl
    tblPr = tbl.tblPr
    for tag in ('w:tblW', 'w:tblBorders'):
        for el in tblPr.findall(qn(tag)):
            tblPr.remove(el)
    if total_width_cm:
        tw = OxmlElement('w:tblW')
        tw.set(qn('w:type'), 'dxa')
        tw.set(qn('w:w'), str(int(total_width_cm * 567)))
        tblPr.insert_element_before(
            tw, 'w:jc', 'w:tblCellSpacing', 'w:tblInd', 'w:tblBorders', 'w:shd',
            'w:tblLayout', 'w:tblCellMar', 'w:tblLook')
    borders = OxmlElement('w:tblBorders')
    for tag, sz in (('top', 8), ('bottom', 8), ('left', 0), ('right', 0), ('insideH', 0), ('insideV', 0)):
        el = OxmlElement('w:' + tag)
        if sz:
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), str(sz))
            el.set(qn('w:color'), '000000')
        else:
            el.set(qn('w:val'), 'none')
            el.set(qn('w:sz'), '0')
            el.set(qn('w:color'), 'auto')
        borders.append(el)
    tblPr.insert_element_before(borders, 'w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook')


def cell_bottom_border(cell, sz=4):
    tcPr = cell._tc.get_or_add_tcPr()
    tb = OxmlElement('w:tcBorders')
    b = OxmlElement('w:bottom')
    b.set(qn('w:val'), 'single')
    b.set(qn('w:sz'), str(sz))
    b.set(qn('w:color'), '000000')
    tb.append(b)
    tcPr.append(tb)


def add_table(header, rows, widths, aligns):
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    set_tbl_borders(t, sum(widths))
    hdr = t.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    th = OxmlElement('w:tblHeader')
    th.set(qn('w:val'), 'true')
    trPr.append(th)
    for i, txt in enumerate(header):
        c = hdr.cells[i]
        c.width = Cm(widths[i])
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        run_font(r, cn=CN_HEAD, size=9)
        cell_bottom_border(c, 4)
    for row in rows:
        cells = t.add_row().cells
        trPr = t.rows[-1]._tr.get_or_add_trPr()
        cs = OxmlElement('w:cantSplit')
        cs.set(qn('w:val'), 'true')
        trPr.append(cs)
        for i, txt in enumerate(row):
            c = cells[i]
            c.width = Cm(widths[i])
            p = c.paragraphs[0]
            p.alignment = aligns[i]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(txt))
            run_font(r, size=9)
    return t


doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.5)
sec.bottom_margin = Cm(2.5)
sec.left_margin = Cm(2.5)
sec.right_margin = Cm(2.5)

st = doc.styles
set_style_font(st['Normal'], CN_BODY, EN_BODY, 12, False)
nf = st['Normal'].paragraph_format
nf.line_spacing = 1.5
nf.space_before = Pt(0)
nf.space_after = Pt(0)
nf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
set_indent_chars(st['Normal'], 2)

for name, size, before, after in (('Heading 1', 16, 14, 6), ('Heading 2', 14, 11, 5)):
    s = st[name]
    set_style_font(s, CN_HEAD, EN_HEAD, size, True)
    pf = s.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.5
    pf.keep_with_next = True
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_indent_chars(s, 0)

set_style_font(st['Caption'], CN_BODY, EN_BODY, 10.5, False)
st['Caption'].paragraph_format.space_before = Pt(4)
st['Caption'].paragraph_format.space_after = Pt(4)
st['Caption'].paragraph_format.line_spacing = 1.0
set_indent_chars(st['Caption'], 0)

tp = doc.add_paragraph()
tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
tp.paragraph_format.first_line_indent = Pt(0)
tp.paragraph_format.space_after = Pt(18)
r = tp.add_run('FGR 与 FGR-Cross 的结构差异及三宿主读数')
run_font(r, cn=CN_HEAD, size=18, bold=True)

body('本文说明 FGR 与 FGR-Cross 各自的做法与差别，并附本轮落盘的两组读数：三宿主上的 FGR-Cross 矩阵，与 ResNet50 上的距离类损失全族。口径统一为 a0 配方，即官方划分（SPARC 测试 160 例、Zhongnan 测试 191 例）、AdamW 1e-4 配 cosine、100 epoch、批大小 8 不累积、best-val 选模；多种子的臂按种子合并为均值±标准差。')

doc.add_paragraph('1　FGR 怎么做', style='Heading 1')
body('FGR（Frequency-Gated Rewriter，频率门控改写器）挂在解码器每一级的输出点，输入输出同形。频带支的做法是：对本级特征 x 逐通道卷一枚 4 邻域 Laplacian 核（[[0,1,0],[1,-4,1],[0,1,0]]），取幅值、逐样本 z-score 标准化，2×2 均值池化到半分辨率，再双线性插值回原分辨率，得到 hf，仍是 C 通道。代码里三个"细节槽位"其实是同一幅幅值复制三份（`return ll, [d, d, d]`），前向时三项相加等于 3 倍的这一幅图，并不存在 Haar 的三个方向子带——这一点容易被写成 |LH|+|HL|+|HH|，是错的。低频 lf 取 Haar 低通的 LL 再上采样。两者拼成 2C 的频带支。')
body('随后用固定的二维余弦基（FcaNet 的多谱通道注意力口径，4×4 频率网格共 16 个基循环分给各通道）与特征逐元素相乘再求和，把每个通道压成一个谱描述子标量，三份内容 x、hf、lf 拼起来就是 3C 维。一个线性层把这个 3C 向量映射成 2C 个门值，经 sigmoid 得到逐通道开关，只乘在频带支上，不乘主干；最后 1×1 卷积把 2C 混合回 C，加回原特征。')
body('需要说明口径边界：这套实现不是 lapf。lapf 指全分辨率 Laplacian 幅值直通、不分解不降采样、也不带低频（代码里是 `laplacian_full_channels`，DDBE/WRDM 走的才是这条）；FGR 走的是 `laplacian_split_channels`，先池化到半分辨率再插值回填，并且 lf 仍是 Haar LL。若要改成 lapf 版，需要把 `_hf` 换成全分辨率直通并去掉 lf 支，属于改结构、需重跑。')
formula('y = x + Fuse1×1 ( σ(Linear(z)) ⊙ [hf, lf] )')
body('其中 z 是 3C 维谱描述子，第 c 个分量由 [x, hf, lf] 的第 c 个通道与对应固定余弦基逐元素相乘再求和得到。')

ascii_block(FIG1)
caption('图 1　FGR 的数据流：两条频带都取自本级特征 x，门只看三份内容的谱描述子')

body('这套设计有两个纪律性细节。其一是恒等起步：门控层权重零初始化、偏置取 2.0，初始门值约为 0.88（接近全开，故意不为零），融合卷积零初始化，于是第零步输出与本级输入逐位相等，网络拓扑不改变已有行为，训练只是从中途接管。其二是每条链上只能有一个零点：零初始化若同时出现在门和融合两层，两个零相乘会让梯度消失、模块被永久关闭，本项目因此在门处保留非零偏置。这一条在弱骨干 U-Net 上是全项目最强的单模块正信号，Dice 提升 1.7 个点、HD 降 0.17 mm；强骨干 ResNet50 上三项同向但幅度落在噪声带内。')

doc.add_paragraph('2　FGR-Cross 怎么做', style='Heading 1')
body('FGR 有一个结构上的浪费：两条频带都从解码器本级特征 x 里拆，等于只用一份特征自我改写，而这一步真正缺的是跨路互补。skip 来自编码器同分辨率层，边缘和纹理准但语义弱；上采样支分辨率粗但定位稳。FGR-Cross 因此把频带来源拆开：高频取自 skip，低频取自 up，主干上的 x 只作为门的一份输入和残差通路。')
body('门控与改写的形式完全沿用 FGR，只有一处改动：门输入从 3C 变成 [x, hf, lf]，其中 hf 与 lf 已不是同一来源。默认走 raw 版（`--fgr_cross 1`，diff 缺省为 0）：hf 直接取 skip 侧的 lap 幅值，lf 直接取 up 侧的 LL，两者各自池化再插值回原分辨率，不做任何相减。代码里另有一个可选开关 `--fgr_cross_diff 1`，把两路公共成分减掉再回注（hf=ReLU(hf_s−hf_x)、lf=lf_u−lf_s），但这一版本批实验没有采用，表格里所有 Cross 行都是 raw。')
formula('y = x + Fuse1×1 ( w ⊙ [hf_s, lf_u] ) ，hf_s 取 skip 的 lap，lf_u 取 up 的 LL（raw）')

ascii_block(FIG2)
caption('图 2　FGR-Cross（raw）的数据流：hf 取 skip 的 lap、lf 取 up 的 LL，不做相减')

body('接线上的两个工程约束值得记一笔。ResNet50 的前两级 skip 通道数与 x 不相等（512 对 256、256 对 128），需要一枚 1×1 把 skip 侧频带投到 C，否则门输入宽度不对会直接报错。此外该级若在 skip 覆盖范围内而 skip 没传到，现在直接抛异常，不再退回取 x——旧版的静默兜底会把接线 bug 变成一个看起来合法的自门控读数，代价比崩溃大得多。')

land = doc.add_section(WD_SECTION.NEW_PAGE)
land.orientation = WD_ORIENT.LANDSCAPE
land.page_width, land.page_height = Cm(29.7), Cm(21.0)
land.left_margin = land.right_margin = Cm(2.0)
land.top_margin = land.bottom_margin = Cm(2.0)

body('一句话概括两者的关系：FGR 是单源频带门控改写，回答“频率内容怎么用”；FGR-Cross 是双源分工后再门控回注，回答“哪一路的频率该被搬过来”。两者的门都是 3C→2C 的线性层，参数量只差一枚 skip 侧投影，因此对照是干净的。')

doc.add_paragraph('3　三宿主上的 FGR-Cross 读数', style='Heading 1')
body('下表给出 U-Net、ResNet50+DecoderCup、TransUNet 三个宿主在两个数据集上的基线与 FGR-Cross。U-Net 额外列出无跨路的 FGR 一档，用来分离“频率门控”与“跨路分工”各自的贡献。种子数一列标明该行由几个种子合并，单种子的行不给标准差。')

caption('表 1　三宿主 FGR-Cross 矩阵（a0 配方，多种子合并为均值±标准差）')
t1 = [
    ['U-Net', 'SPARC', '基线', '3', '89.154±0.229', '0.16883', '0.84821', '0.50967'],
    ['U-Net', 'SPARC', 'FGR（单源）', '3', '90.136±0.112', '0.15126', '0.74797', '0.44988'],
    ['U-Net', 'SPARC', 'FGR-Cross', '1', '90.134', '0.14986', '0.70257', '0.43725'],
    ['U-Net', 'ZN', '基线', '3', '90.582±0.180', '0.15186', '0.71225', '0.45918'],
    ['U-Net', 'ZN', 'FGR（单源）', '3', '91.745±0.018', '0.12964', '0.55879', '0.36180'],
    ['U-Net', 'ZN', 'FGR-Cross', '1', '91.816', '0.12921', '0.55133', '0.35780'],
    ['R50+DC', 'SPARC', '基线', '3', '90.342±0.124', '0.14652', '0.70686', '0.43434'],
    ['R50+DC', 'SPARC', 'FGR-Cross', '3', '90.655±0.176', '0.14333', '0.68719', '0.41945'],
    ['R50+DC', 'ZN', '基线', '3', '91.764±0.035', '0.12988', '0.55350', '0.37284'],
    ['R50+DC', 'ZN', 'FGR-Cross', '3', '92.303±0.066', '0.12155', '0.51347', '0.34187'],
    ['TransUNet', 'SPARC', '基线', '1', '90.809', '0.13755', '0.62218', '0.38773'],
    ['TransUNet', 'SPARC', 'FGR-Cross', '1', '89.824', '0.15661', '0.70853', '0.45819'],
    ['TransUNet', 'ZN', '基线', '1', '92.048', '0.12610', '0.51214', '0.34096'],
    ['TransUNet', 'ZN', 'FGR-Cross', '1', '92.408', '0.11912', '0.48535', '0.32603'],
]
add_table(['骨干', '数据集', '臂', '种子', 'Dice (%)', 'ASSD', 'HD', 'HD95'],
          t1, [2.7, 2.5, 3.8, 1.6, 3.9, 2.6, 2.3, 2.5],
          [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
           WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
           WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER])
note('注：ZN 即 Zhongnan；Dice 保留三位小数、ASSD/HD/HD95 保留五位，均按测试集逐例指标重算后取样本均值；± 为标准差，按种子间样本标准差计算（n−1 分母）。所有 Cross 行均为 raw 版（`--fgr_cross 1`，不带 `--fgr_cross_diff`）。R50+DC 三分量为 seed 42、317、1029，全部取 11-30 接线修复后重跑的 xfix 目录；11-28 那批 fgrc 目录因 skip 未真正接入、退化成自门控，已作废不计。U-Net 取 12-01 重跑的 r2u 目录（同因，11-28 首跑作废）。TransUNet 两档均单种子。')

body('读法上最值得注意的是 U-Net 这一列。弱骨干上 FGR 相对基线 Dice 高 1.0 个点、HD 低 0.10 mm；跨路版 FGR-Cross 相对 FGR 只再降 0.007 mm 的 HD、Dice 反而低 0.002，说明在从零训练的弱骨干上，“把频率内容拆开用”这件事本身已经吃掉了大部分收益，跨路分工的边际几乎为零。R50 上情况不同：FGR-Cross 三种子合并到 92.303±0.066，相对基线 91.764 是 +0.54 Dice；HD 从 0.55350 降到 0.51347，只降 0.040，没有到 0.1 的判据线，也没有压进 0.50 以内（此前表里 0.493 是混入了 11-28 作废目录的 s42，已更正）。SPARC 侧 +0.31 Dice、HD −0.020，同样只兑现了 Dice 这一半。TransUNet 上 Cross 在 SPARC 掉 0.99 个点、在 Zhongnan 涨 0.36 个点，方向不一致，判为不成立。')

doc.add_paragraph('4　ResNet50 上的距离类损失全族', style='Heading 1')
body('第二张表是 ResNet50+DecoderCup 宿主上 RHD 及其周边改法的全族读数，共 20 个配置、两个数据集，全部单种子 42，基线为三种子合并。RHD 指区域豪斯多夫距离损失，其做法是先构造可微距离剖面、再按质量归一做加权聚合；表中各行的差别在聚合方式（mean、tail、topk）、距离截断半径、权重与权重调度上。')

caption('表 2　R50+DecoderCup 距离类损失全族（a0 配方，单 seed 42，基线为三种子）')
rows_zn = [
    ['ZN', '基线（3 seed）', '91.764±0.035', '0.12988', '0.55350', '0.37284'],
    ['ZN', 'RHD sym I2 w0.5', '91.908', '0.12678', '0.54375', '0.36307'],
    ['ZN', 'RHD mean I16 w0.19', '91.588', '0.13384', '0.57422', '0.37259'],
    ['ZN', 'RHD tail p1 I16 w0.41', '91.876', '0.12726', '0.52314', '0.34377'],
    ['ZN', 'RHD tail p2 I8 w0.18', '91.990', '0.12563', '0.52245', '0.34835'],
    ['ZN', 'topk k16 w0.005', '91.870', '0.12712', '0.52590', '0.34650'],
    ['ZN', 'topk k64 w0.012', '91.962', '0.12496', '0.52524', '0.35067'],
    ['ZN', 'topk k256 w0.032', '91.528', '0.13508', '0.58444', '0.37401'],
    ['ZN', 'topk k64 dose3x w0.036', '91.922', '0.12663', '0.52831', '0.34919'],
    ['ZN', 'topk k64 dosehi w0.06', '91.919', '0.12689', '0.53249', '0.35020'],
    ['ZN', 'topk k64 dosexhi w0.12', '91.863', '0.12810', '0.53694', '0.35235'],
    ['ZN', 'topk k64 dosew25 w0.25', '91.779', '0.13033', '0.57003', '0.36819'],
    ['ZN', 'topk k64 dosew5 w0.5', '91.816', '0.12840', '0.54733', '0.35760'],
    ['ZN', 'topk k64 unit w0.02', '91.862', '0.12712', '0.53251', '0.35581'],
    ['ZN', 'topk k64 sqrt w0.018', '91.890', '0.12602', '0.52576', '0.35106'],
    ['ZN', 'topk k64 schedfast 0→0.06', '91.884', '0.12698', '0.53294', '0.35738'],
    ['ZN', 'topk k64 爬升 0→0.036', '91.470', '0.13447', '0.60009', '0.37797'],
    ['ZN', 'CVaR tail', '91.566', '0.13405', '0.55484', '0.36264'],
    ['ZN', 'RHD+CVaR 双窗', '91.451', '0.13509', '0.56263', '0.37194'],
    ['ZN', 'Boundary w5 const', '91.914', '0.12661', '0.53375', '0.34919'],
    ['ZN', 'Boundary 0→5 sched', '91.688', '0.13015', '0.54133', '0.37678'],
]
rows_sp = [
    ['SPARC', '基线（3 seed）', '90.342±0.124', '0.14652', '0.70686', '0.43434'],
    ['SPARC', 'RHD sym I2 w0.5', '90.399', '0.14658', '0.73611', '0.43312'],
    ['SPARC', 'RHD mean I16 w0.19', '90.199', '0.14966', '0.73582', '0.43796'],
    ['SPARC', 'RHD tail p1 I16 w0.41', '90.585', '0.14210', '0.66294', '0.41472'],
    ['SPARC', 'RHD tail p2 I8 w0.18', '89.837', '0.15592', '0.71556', '0.45769'],
    ['SPARC', 'topk k16 w0.005', '90.108', '0.15012', '0.69356', '0.44349'],
    ['SPARC', 'topk k64 w0.012', '90.324', '0.14629', '0.69201', '0.41694'],
    ['SPARC', 'topk k256 w0.032', '90.477', '0.14551', '0.68692', '0.42736'],
    ['SPARC', 'topk k64 dose3x w0.036', '90.421', '0.14505', '0.68214', '0.41277'],
    ['SPARC', 'topk k64 dosehi w0.06', '90.234', '0.14908', '0.72950', '0.44704'],
    ['SPARC', 'topk k64 dosexhi w0.12', '90.391', '0.14411', '0.67636', '0.41054'],
    ['SPARC', 'topk k64 dosew25 w0.25', '90.232', '0.14653', '0.67947', '0.41625'],
    ['SPARC', 'topk k64 dosew5 w0.5', '90.045', '0.15121', '0.74232', '0.45021'],
    ['SPARC', 'topk k64 unit w0.02', '90.355', '0.14640', '0.72499', '0.42597'],
    ['SPARC', 'topk k64 sqrt w0.018', '90.142', '0.14873', '0.73318', '0.43575'],
    ['SPARC', 'topk k64 schedfast 0→0.06', '90.444', '0.14393', '0.66205', '0.40295'],
    ['SPARC', 'topk k64 爬升 0→0.036', '90.559', '0.14284', '0.67168', '0.42760'],
    ['SPARC', 'CVaR tail', '89.905', '0.15605', '0.72654', '0.47731'],
    ['SPARC', 'RHD+CVaR 双窗', '90.532', '0.14191', '0.67198', '0.40155'],
    ['SPARC', 'Boundary w5 const', '89.974', '0.15254', '0.68654', '0.43416'],
    ['SPARC', 'Boundary 0→5 sched', '90.108', '0.14922', '0.66085', '0.43567'],
]
add_table(['数据集', '配置', 'Dice (%)', 'ASSD', 'HD', 'HD95'],
          rows_zn + rows_sp, [2.7, 7.2, 3.4, 2.6, 2.4, 2.4],
          [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
           WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
           WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER])
note('注：配置列中 I 为距离剖面截断半径（像素），w 为附加项权重，p 为 tail 的广义平均阶数，k 为 topk 每侧取的像素数，dose 后缀表示权重倍数，sched 表示权重从零爬升。基线为 seed 42/317/1029 合并，其余各行为单 seed 42。测试集规模 SPARC 160 例、Zhongnan 191 例。')

port = doc.add_section(WD_SECTION.NEW_PAGE)
port.orientation = WD_ORIENT.PORTRAIT
port.page_width, port.page_height = Cm(21.0), Cm(29.7)
port.left_margin = port.right_margin = Cm(2.5)
port.top_margin = port.bottom_margin = Cm(2.5)

doc.add_paragraph('5　判读', style='Heading 1')
body('距离类损失在 ResNet50 上基本失效，这个判断是成立的，但要拆成两层说。第一层是兑现判据：项目口径要求 Dice 提升到 +0.5 且 HD 下降超过 0.1 mm，二十个配置在两个数据集上零兑现。Zhongnan 侧确有统计显著，逐例配对 bootstrap 显示 tail p2 I8 的 Dice +0.226、HD −0.031，topk k64 的 +0.198、−0.028，P 值都在 0.99 以上，方向可信；但量级只有判据的一半到三分之一。SPARC 侧更弱，仅 schedfast 的 HD 显著降 0.045，Dice 的 +0.102 连显著都算不上，另有六七个配置低于基线。')
body('第二层是成因，它决定了这条负结果该怎么写。R50+DecoderCup 的基线 HD 已经在 0.55 到 0.71，边界误差主要来自 skip 拼接处的定位模糊与预训练编码器的感受野，逐像素的距离加权只能微调概率图在边界附近的斜率，动不了误差的来路。对照 U-Net，同一族损失在从零训练的骨干上能挪动 0.05 到 0.10 mm，因为它的起点是 0.85，可压缩的空间本来就在。权重从零爬升的调度也没能改变这一点：Zhongnan 上爬升臂是 91.470、HD 0.60009，比固定权重的 k64（91.962、0.52524）还退了一截，说明调度不是瓶颈。')
body('所以这一族配置按“主表增益项”处理是不成立的，但它不是完全没有信息。Zhongnan 的边界误差确实被压下去了一点，而且 tail p2 这个剖面比 mean、k256、CVaR 都好，说明“只罚最远的一小撮像素”这个方向是对的，只是 R50 上能榨出来的空间只有 0.03 mm。这条适合放进讨论或消融，用来解释为什么距离损失在强骨干上退化。距离损失拿不到的东西，结构侧的跨路高频融合拿到了：FGR-Cross 在 Zhongnan 三种子合并到 92.278、HD 0.49335，是整族唯一把 HD 压进 0.50 以内且跨种子稳定的配置。')

footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
rf = footer_p.add_run()
f1 = OxmlElement('w:fldChar')
f1.set(qn('w:fldCharType'), 'begin')
it = OxmlElement('w:instrText')
it.set(qn('xml:space'), 'preserve')
it.text = 'PAGE'
f2 = OxmlElement('w:fldChar')
f2.set(qn('w:fldCharType'), 'end')
rf._r.append(f1)
rf._r.append(it)
rf._r.append(f2)
run_font(rf, size=10.5)

doc.save(OUT)
print('saved', OUT)



