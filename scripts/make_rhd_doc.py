from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = r'E:\mkl\code\python_code\carotid-artery\docs\RHD损失函数说明_20261128.docx'
CN_BODY, EN_BODY = '宋体', 'Times New Roman'
CN_HEAD, EN_HEAD = '黑体', 'Times New Roman'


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
        ind.set(qn('w:left'), '0')
        ind.set(qn('w:right'), '0')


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


def body(doc, text):
    p = doc.add_paragraph(style='Normal')
    r = p.add_run(text)
    run_font(r)
    return p


def formula(doc, text, number=''):
    p = doc.add_paragraph(style='Normal')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    tail = ('　　　　（' + number + '）') if number else ''
    r = p.add_run(text + tail)
    run_font(r, size=12)
    return p


def caption(doc, text):
    p = doc.add_paragraph(style='Caption')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(text)
    run_font(r, cn=CN_HEAD, size=10.5)
    return p


def set_tbl_borders(table):
    tbl = table._tbl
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
    tbl.tblPr.append(borders)


def cell_bottom_border(cell, sz=4):
    tcPr = cell._tc.get_or_add_tcPr()
    tb = OxmlElement('w:tcBorders')
    b = OxmlElement('w:bottom')
    b.set(qn('w:val'), 'single')
    b.set(qn('w:sz'), str(sz))
    b.set(qn('w:color'), '000000')
    tb.append(b)
    tcPr.append(tb)


def add_table(doc, header, rows, widths, aligns):
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_tbl_borders(t)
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
        run_font(r, cn=CN_HEAD, size=10.5)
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
            run_font(r, size=10.5)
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
r = tp.add_run('区域豪斯多夫距离损失（RHD）：公式、有效性依据与参数')
run_font(r, cn=CN_HEAD, size=18, bold=True)

body(doc, '本文只记录三件事：RHD 的公式形式、它为何在理论上成立、以及每个参数的含义。实现以 utils.py 中 regional_hd_loss 为准；实验读数与判定不在此重复。')

doc.add_paragraph('1　公式', style='Heading 1')
doc.add_paragraph('1.1　总损失', style='Heading 2')
body(doc, 'RHD 是加在基础损失之上的附加项，基础损失为交叉熵与 Dice 之和：')
formula(doc, 'L = L(base) + w·L(RHD)　，　L(base) = CE + Dice', '1')
doc.add_paragraph('1.2　可微距离剖面', style='Heading 2')
body(doc, '设 e 为 3×3 邻域乘性腐蚀算子，即在像素 u 处对其邻域 N₃(u) 内所有像素取连乘；对输入 x 先取补 1−x，再连续腐蚀 I 次并累加，得到可微正距离剖面 d⁺：')
formula(doc, 'd⁺(x) = Σ(k = 0 … I−1) eᵏ(1 − x)　，　(e(z))(u) = ∏(v ∈ N₃(u)) z(v)', '2')
body(doc, '二值输入下，这个累加和精确等于像素到前景的棋盘距离（Chebyshev 距离），并在 I 处饱和。连乘形式保证梯度处处存在，图像外边界补 1（图外视为背景）。')
doc.add_paragraph('1.3　两侧误差', style='Heading 2')
body(doc, '把剖面分别套到两个方向上。f(p) 只在预测前景上统计距离，度量多画出来的部分；f(n) 只在标注前景上统计距离，度量漏掉的部分。两者各自按自身质量归一，以消除面积偏置：')
formula(doc, 'f(p) = Σ d⁺(G)·ŷ / Σ ŷ　，　f(n) = Σ d⁺(ŷ)·G / Σ G', '3')
body(doc, '式中 ŷ 为预测概率，G 为标注前景。分母取整侧质量，这一点是 mean 剖面与 tail 剖面唯一的差别所在。')
doc.add_paragraph('1.4　合成三档', style='Heading 2')
body(doc, 'term 决定两侧如何合成：sym 取平均，为默认；ah 取较大者，等价于逐样本精确最大值；h 用 LogSumExp 作软最大，钝化参数 alpha 取 150，并在实现中减去 alpha 乘像素数的对数，否则 224×224 会引入约 1624 的常数，把量级 0.6 的主损失淹没。')
formula(doc, 'L(RHD) = 1/2·(f(p) + f(n))　|　max(f(p), f(n))　|　α·log Σ exp(d⁺/α) − α·log N', '4')
doc.add_paragraph('1.5　tail 剖面', style='Heading 2')
body(doc, 'tail 把归一分母从整侧质量换成误差区质量，并对结果取 p 次根，其中 r = d⁺/I ∈ [0, 1]：')
formula(doc, 'f(p) = ( Σ(r > 0) rᵖ·ŷ / Σ(r > 0) ŷ )^(1/p)', '5')
body(doc, '值域仍是 0 到 1 的份额而非像素，因此权重不能沿用旧值，需按“该项占基础损失的份额”重新反算。')

doc.add_paragraph('2　理论上为什么有效', style='Heading 1')
body(doc, '第一，它把不可微的最大值换成可微的距离。豪斯多夫距离的定义是最远那一对点之间的距离，要先二值化、再算距离变换、再取最大值，三步都不可导。RHD 用乘性腐蚀累加得到处处可导的 d⁺，再用加权聚合替代硬最大值，于是“最远一处”第一次可以进反向传播。')
body(doc, '第二，它的梯度权重分布与 Dice 相反。Dice 对区域的梯度正比于有符号距离，贴边像素权重大、远处误差权重小，越远越不管。RHD 的 mean 剖面梯度对距离近似恒定，tail 剖面对距离按 r 的 p−1 次幂放大。二者因此互补：Dice 管体积重合，RHD 管远端离群。')
body(doc, '第三，按质量归一消除了面积偏置。分母取整侧前景质量，而非像素总数或常数，大斑块与小斑块的最坏点会得到同一量级的惩罚，不会退化成只学大目标。')
body(doc, '第四，两侧分离，过分割与欠分割各走各的通道。f(p) 与 f(n) 的梯度落在不同像素上，可以同时把一个边界推进、另一个边界拉回；单一对称 Dice 只能整体缩放。')
body(doc, '第五，乘性形式数值稳定。腐蚀是连乘，任一步遇到前景即归零，无需 hinge 或阈值截断，梯度不会因二值跳变而断掉。')
body(doc, '这套推理有一个明确的适用边界，也是它在本任务上不兑现的原因：d⁺ 的梯度是逐像素的局部推力，且 I 之外恒为零。当最坏误差表现为整体两三个像素的一致位移、且位于十几像素外时，局部梯度既推不动它，窗口内也看不见它。理论成立的是“把最坏点纳入优化”，不成立的是“把位置偏移纠正过来”。')

doc.add_paragraph('3　参数含义', style='Heading 1')
caption(doc, '表 1　RHD 相关参数')
add_table(doc,
          ['参数', '取值', '含义与影响'],
          [['--rhd_iters（I）', '2 / 6 / 16', '距离剖面截断半径，单位像素；超过 I 的误差梯度恒为零，I 即这条损失的视野，计算量随 I 线性增长'],
           ['--rhd_term', 'sym / ah / h', '两侧误差的合成方式：平均、逐样本最大、软最大（alpha = 150）'],
           ['--rhd_w', '0.5；0.19 / 0.41 / 0.18', '附加项权重，决定该项占优化压力的份额，当前标定到约 48%'],
           ['--rhd_profile', 'mean / tail', '归一域：整侧前景质量（论文口径）或误差区（只让有距离的像素说话）'],
           ['--rhd_p', '1 / 2 / 4', 'tail 档的广义平均阶数；p = 1 为误差区平均距离，p 越大越逼近最远端，梯度放大 (r远/r近)^(p−1)'],
           ['--rhd_base', 'bce_dice_sum', '附加项依附的基础损失，决定 RHD 在什么目标上做正则'],
           ['--rhd_gate（γ）', '0 起', '门控系数，权重取 1 + γ·gate，只在强高频证据处追问距离'],
           ['alpha', '150', '仅 h 档的软最大钝化参数，越大越接近硬最大值']],
          [3.4, 4.0, 9.4],
          [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT])
body(doc, '三个参数需要成对理解。I 与 profile 共同决定“哪些误差被看见”：I 太小时远端误差梯度为零，I 够大但用 mean 归一，远端权重仍被近零通道摊薄。p 与 w 共同决定“看见之后给多大压力”：p 增大把权重推向最远端，但会连带放大远场背景残漏，此时应降 w 而不是继续加 p。')
body(doc, 'tail 与 term = h 互斥，两者都自行归一，叠加会使量级失控，参数校验中已拦截。快照目录带剖面与阶数后缀，便于回溯对应配置。')

doc.add_paragraph('参考文献', style='Heading 1')
for txt in ('[1] Karimi D, Salcudean S E. Reducing the Hausdorff distance in medical image segmentation with convolutional neural networks[J]. IEEE Transactions on Medical Imaging, 2020.（可微软腐蚀距离剖面的来源，卷期页码投稿前核对）',
            '[2] Guzzi 等. 区域豪斯多夫距离损失，MLMI 2025（项目文献编号 #82，正式题录信息投稿前核对）。'):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Pt(24)
    r = p.add_run(txt)
    run_font(r, size=10.5)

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
