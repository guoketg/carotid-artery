# 队列互斥与优先级（2026-11-15 新增；2026-11-17 修掉互锁，被各 queue_*.ps1 dot-source）
#
# 背景（两次事故）：
#   ① 2026-11-15：旧 Get-OtherQueue 语义是「只要还有别的队列进程活着就等」，
#      queue_c2d_distloss_unet.ps1 与 queue_c2d_fgr_cvartail_3seed.ps1 在首 job 收口后互相等待，
#      00:24 起空转 8 h 20 m，GPU 全空。
#   ② 2026-11-17：改成「严格全序」后仍互锁一次，原因不是排序规则，而是**优先级有两个来源**：
#      「自身优先级」由脚本手写 Set-QueuePriority 给，「对方优先级」由下面这张表给。
#      queue_c2d_resnet_loss.ps1 手写 3、表里登记 8，于是
#        resnet(self=3) 看 stack(表=5) → 认为对方更高 → 等；
#        stack (self=5) 看 resnet(表=8) → 认为对方更高 → 等。
#      结果 2026-11-16 17:38 起空转 20.8 h，ResNet 损失批的 11 臂一条都没开跑。
#
# 现在的规则（唯一优先级来源）：
#   **本进程自己的优先级也从这张表查**——拿本进程 CommandLine 去匹配表里的脚本名，
#   而不是信任脚本手写的数字。这样「我眼中的我」与「别人眼中的我」永远是同一个值，
#   等待关系是 (优先级, PID) 上的严格全序 ⇒ 不可能成环。
#   未登记的队列一律按 UnknownQueuePriority 处理，同样对所有人一致。
#
#   ③ 2026-11-17 16:30 又互锁一次（15 min，靠杀队列解开），两个叠加缺陷：
#      a) **表是进程启动时读进内存的**：resnet 队列 14:25 启动时表里还没有
#         cluster_weight_v2（15:24 才新增 p=7），它于是把对方当成「未登记」；
#      b) **UnknownQueuePriority=10 数值上高于 8 和 5**，注释写「最低」但比较器是「数字大者先跑」，
#         未登记队列实际是**最高**优先级。于是 cluster(self=7) 等 resnet(8)、resnet(自己 8) 等
#         cluster(未登记=10)，再次成环。
#      修法：Get-QueuePriorityTable 每次按文件 mtime 重读表（后补的表项对已启动队列也可见）；
#             UnknownQueuePriority 降到 1（低于表中最小登记值 5），未登记队列永远只等、不抢。
#
#   ④ 2026-12-08 第五次互锁（空转 3h20m，04:26 收口后一直不开下一臂）：
#      queue_four_freq_a0_3seed 与 queue_add3seed 都**没登记**，同为 p=1，
#      同级按 PID 分先后 → add3（PID 更小）压住 four_freq；而 add3 又手写等待 four_freq 收口。
#      两个缺陷叠加：①未登记是静默降级；②手写等待绕过了全序。
#      修法（结构性，不再逐次补登记）：
#        1) 载入即自检：参与互斥却没登记的队列，启动第一秒就报错并给出要粘贴的表行；
#        2) 显式等待统一走 Wait-ForScriptAhead，启动时校验「只能等优先级更高的一方」；
#        3) 于是两类等待边都严格指向全序更高的一方 ⇒ 等待图无环，互锁在结构上不可能。
#
# 用法（队列脚本里）：
#   . (Join-Path $PSScriptRoot "queue_priority.ps1")
#   while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
#       Write-Host "[job] busy, waiting 60s... blocked by: $(Get-BlockReason)"
#       Start-Sleep -Seconds 60
#   }
#   Set-QueuePriority <n> 仍可调用，但只做一致性自检（数值以本表为准）。

$script:QueuePriorityTable = @(
    @{ pat = "queue_four_freq_a0_3seed.ps1";     p = 9 },   # 频域四方法 3-seed 补齐（BDFR/FDFUNet/XNet/Goblet × SPARC/ZN × 42/317/1029）；2026-12-08 登记：此前与 add3seed 都未登记，同为 Unknown=1 靠 PID 分先后 → 互锁空转 3.3 h
    @{ pat = "queue_fill3seed.ps1";              p = 5 },   # fill missing seeds: UNet++(317/1029) + R50-FCCF(42)
    @{ pat = "queue_fill3seed_extra.ps1";        p = 4 },   # extra: U-Net-FCCF(split) seed 42 x SPARC/ZN
    @{ pat = "queue_add3seed.ps1";               p = 8 },   # ResNet-50 / DeepLabv3+ 的 seed 317/1029 补齐；必须低于四方法队列（它自己已显式等待四方法收口）
    @{ pat = "queue_attr_a0_3sw.ps1";            p = 7 },   # 单一归因臂：标准 U-Net + a0 配方 + 三个旧开关叠加（0.5CE+0.5Dice / bs4+ga2 / 末轮）；低于 add3seed（2026-12-09 用户指派）
    @{ pat = "queue_bdou.ps1";                   p = 6 },   # B-DoU 损失（Sun et al., MICCAI 2023）单 seed 快速筛选：R50 FGR-Cross split × SPARC × seed42；低于用户已登记队列（2026-12-09 用户指派「先做单 seed 快速验证」）
    @{ pat = "queue_unc_gate.ps1";               p = 0 },   # 不确定性门控叠加臂（2026-12-07 用户指派「加上来试一下」）；p=0 表示让出所有已登记/未登记队列，最后接卡
    @{ pat = "queue_attr_stack.ps1";             p = 3 },   # 旧协议去掉 legacy 预处理后的叠加归因臂（2026-12-07 用户指派「现在要叠加了」）；高于不确定性门控，先接卡
    @{ pat = "queue_a0_topk_dose.ps1";           p = 13 },  # topk 剂量/时程/形状八臂（用户 2026-11-30「权重起始小末段大」+「远端梯度对比」+「SPARC 也验证」）；排在 topk 六臂之后
    @{ pat = "queue_fgr_v3_r50.ps1";             p = 12 },  # FGR-Cross v3 的 R50 版；2026-11-30 13:45 由 13 降为 12，排在 topk(14)/dose(13) 之后（重启后生效）
    @{ pat = "queue_a0_rhd_topk.ps1";            p = 14 },  # RHD topk 剖面六臂（两侧各取最远 k 个、分母固定 k）。2026-11-30 曾提到 58 想让六臂连贯跑完，反而触发互锁（运行中进程自值钉死在 14），已回退为 14，改用「其他队列一律低于 14」来保证顺序
    @{ pat = "queue_fgr_v3_unet.ps1";            p = 16 },  # （已停）U-Net v3 六臂；2026-11-30 用户改验证网格为 R50，由 queue_fgr_v3_r50 取代
    @{ pat = "queue_a0_rhdcvar.ps1";             p = 13 },  # rhdcvar（RHD × CVaR 按距离轴分工）四臂；用户 2026-11-29 提出「结合两者特征改损失」，排在 cvar 四臂之后
        @{ pat = "queue_rost_r50.ps1";             p = 12 },  # ROST 冻结档六臂（阶段一基线权重 + 只训改写器/头/解码器三档 × ZN/SPARC；用户 2026-11-29 指派「先都试一下」，排在 rhdcvar 之后接卡）
    @{ pat = "queue_a0_cvar.ps1";               p = 11 },  # CVaR 尾部损失的 A0 口径四臂（U-Net/R50 × SPARC/ZN，--tl_base bce_dice_sum；用户 2026-11-29 指派「a0 下没有就补上」，卡空即跑）
    @{ pat = "queue_fgr_cross_unet.ps1";         p = 10 },  # U-Net 上 FGR-Cross 四臂（2026-11-28 用户指派「扩展到 UNet 上」；已收口。2026-11-29 由 1 改为 10：p=1 与 UnknownQueuePriority 同值，自检脚本会把它误判成「未登记」，info 见 check_queue_priority.ps1 的注册判据）
    @{ pat = "queue_lit_loss.ps1";               p = 9 },  # 三项文献族附加损失六臂（Poly-1 / 软周长 / 边缘梯度对齐；用户 2026-11-28 指令「先尝试一下这些方案」，排在 U-Net FGR-Cross 之后接卡）
    @{ pat = "queue_fgr_cross.ps1";              p = 20 },  # FGR-Cross 四臂（skip 高频 + 上采样支低频的分工回注；用户 2026-11-28 指派，排在 RHD v3 之后）
    @{ pat = "queue_rhd_v3.ps1";                 p = 52 },  # RHD 第三代剖面六臂（窗口 16 / 误差区均值 / 温和尾部；导师要求「ResNet 上找稳定增益」，2026-11-28 指派；卡空即跑）
    @{ pat = "queue_a0_boundary_matrix.ps1";     p = 50 },  # Boundary Loss 三臂 × 四格 12 run（用户 2026-11-27 指派，A0 口径；卡空即跑）
    @{ pat = "queue_a0_boundary_sched.ps1";      p = 45 },  # Boundary 动态权重四臂（导师要求「起始小、末段大」，排在固定权重矩阵之后）
    @{ pat = "queue_unet32_ours.ps1";           p = 65 },  # U-Net 严格按研究生配置(base32/bs16)的 Ours(FCCF+SFT) 3seed×2（2026-12-09 用户指派，最高）
    @{ pat = "queue_a0_base_3seed.ps1";          p = 60 },  # 基线（U-Net/R50）3-seed 补齐八臂（2026-11-26 用户指派："基线的3seed都要补上"；主表配对检验要用，最高）
    @{ pat = "queue_a0_fgr_3seed.ps1";           p = 33 },  # FGR 跨中心主线的 3-seed（U-Net×SPARC/ZN，seed 317/1029）+ DDBE(lapf)+FGR 叠加两臂（2026-11-25 用户指派，最高）
    @{ pat = "queue_a0_fgr_rhd_gate.ps1";        p = 3 },   # 门控加权区域 HD 损失两臂（FGR 门控高频图作掩码；用户 2026-11-25 指派，明确"排在队尾"，单进程独占）
    @{ pat = "queue_a0_wrmm.ps1";                p = 32 },  # A0 配方 + 新划分 + best-val，跑解码器 WRMM 八臂（用户 2026-11-21 直接指派，最高）
    @{ pat = "queue_repro_a0.ps1";               p = 31 },  # 复现同组研究生 A0（主表 U-Net 行；老师要求一致）
    @{ pat = "queue_align_unet.ps1";             p = 30 },  # UNet 复现口径对齐（同组研究生配置；老师要求结果一致，用户 2026-11-20 直接指派）
    @{ pat = "queue_a0_wrdm_rhd.ps1";           p = 31 },  # 解码器 WRDM(lap，不含 MLKM) + RHD 联合四臂（{UNet,R50}×{SPARC,ZN}；用户 2026-11-21 指派，等卡先跑）
    @{ pat = "queue_a0_nolf_r50.ps1";            p = 30 },  # 解码器 WRDM 丢低频 LL 在 R50+DecoderCup 宿主的两臂（补 nolf 的 2x2 缺格；用户 2026-11-21 指派）
    @{ pat = "queue_a0_matrix.ps1";              p = 29 },  # A0 配方 + 研究生划分 + best-val：2x2 消融重跑 16 臂（DDBE+lap / RHD / 叠加 / FGR），基线由 a0_wrmm 提供（用户 2026-11-21 指派）
    @{ pat = "queue_a0_fgr_rhd.ps1";             p = 28 },  # FGR(解码器四级)+RHD 组合四臂，补齐 FGR 版 2x2 表的「组合」行（用户 2026-11-21 指派，排在 matrix 之后）
    @{ pat = "queue_a0_nolf.ps1";                p = 31 },  # 解码器 WRDM 丢低频 LL 的两分支臂（高频细节 + MLKM），单变量对 wrmmlap；不抢在跑的训练，等 wrmm 收口后接卡（用户 2026-11-21 指派）
    @{ pat = "queue_a0_nolf_all.ps1";            p = 30 },  # 低频一律去掉（2026-11-24 用户定案）：WRDM(lap)+nolf 四臂 + DDBE v1/v2 去 LF 八臂，共 12 臂
    @{ pat = "queue_a0_lf_rerun.ps1";            p = 29 },  # DDBE+lap 原口径（保留 LF）重跑八臂，跟在 nolf_all 之后（同格成对，tag=lf 另立目录）
    @{ pat = "queue_c2d_ddbe_ref_fill.ps1";      p = 23 },  # DDBE+lap+RHD 2×2 矩阵的两条缺失参照（U-Net×ZN 结构单挂、R50×ZN RHD I2 单挂）；用户 2026-11-20 指派「很关键」
    @{ pat = "queue_c2d_dec_wrmm.ps1";           p = 22 },  # 解码器 WRMM 四臂（Zhongnan/SPARC × R50+DecoderCup / U-Net）+ 重跑 R50 FGR+RHD I6（用户 2026-11-20 直接指派，最高）
    @{ pat = "queue_c2d_edge_bigate.ps1";        p = 21 },  # 双向逐级门控边缘支单臂（用户 2026-11-20 直接指派，最高；待当前训练收口后立刻起跑）
    @{ pat = "queue_c2d_wrmm_dec.ps1";           p = 19 },  # 解码器 WRMM+lap（R50 编码器 + U-Net 解码器，SPARC/ZN 各一臂；用户 2026-11-20 直接指派，先跑）
    @{ pat = "queue_c2d_fgr_rhd_r50.ps1";        p = 19 },  # R50 + DecoderCup 上 FGR(解码器) + RHD sym 融合两臂 I6/I2（用户 2026-11-20 直接指派；与 wrmm_dec 同级，按 PID 全序排在它之后）
    @{ pat = "queue_c2d_rhd.ps1";                p = 50 },  # #82 主判：R50 上 RHD I6 / I2
    @{ pat = "queue_c2d_cvar_lambda_r50.ps1";    p = 48 },  # cvartail 剂量消融（用户 2026-11-15 直接指派）
    @{ pat = "queue_c2d_lossv2_unet.ps1";        p = 45 },  # 损失设计 v2 第一段：U-Net 三个新角度 + 逐级叠加
    @{ pat = "queue_c2d_lossv2_r50.ps1";         p = 40 },  # 损失设计 v2 第二段：R50 迁移验证
    @{ pat = "queue_c2d_fgr_cvartail_3seed.ps1"; p = 30 },  # 用户指定的 3-seed 集合 42/317/1029
    @{ pat = "queue_c2d_brp_r50.ps1";            p = 26 },  # R50 编码器分带重投影位置消融（用户 2026-11-18 直接指派，先排上队）
    @{ pat = "queue_c2d_ddbe_lap_hosts.ps1";     p = 18 },  # DDBE+拉普拉斯结构 / RHD 融合：U-Net 单挂 + U-Net 融合(I6) + R50 融合(I2)（用户 2026-11-19 直接指派）
    @{ pat = "queue_c2d_wrmm_lap_rhd.ps1";       p = 17 },  # WRMM 编码器 + lap + RHD（U-Net 侧 I6 / ResNet 侧 I2，SPARC 与 Zhongnan 各两臂）（用户 2026-11-19 直接指派）
    @{ pat = "queue_c2d_edge_dist.ps1";          p = 3 },   # 边缘头距离项两臂快速筛查（老师 2026-11-24 要求；**2026-11-24 19:40 用户指令改排到队尾**：它 19:14 抢卡与 A0 队列并行，两 trainer 同卡、10.9/12 GB，极易 OOM，故降到 p=3，跑完 A0 队列（p=30）后才接卡）
    @{ pat = "queue_c2d_edge_dtpen.ps1";         p = 3 },
    @{ pat = "queue_c2d_edge_attrib.ps1";        p = 3 },   # 2026-11-25 三档归因（基线/边缘/边缘+距离，SPARC+ZN 各两条），排尾串行   # 2026-11-25 恢复 11-24 19:05 未跑成的 ED-PUNET-SPARC-EB-DTPEN-SGD200；同样排尾，单进程独占
    @{ pat = "queue_a0_wrdm_rhd_lapf.ps1";       p = 3 },   # 2026-11-25 表4 四格空白：WRDM(lapf, 无低频)+RHD 四臂；与 edge_attrib 同级，靠 PID 排其后，仍是单进程独占
    @{ pat = "queue_c2d_ddbe_lap_rhd_zn.ps1";    p = 15 },  # DDBE+lap+RHD 的 Zhongnan 训练版两臂（用户 2026-11-19 直接指派）
    @{ pat = "queue_c2d_tu_lap_rhd.ps1";         p = 14 },  # 完整 TransUNet 上的 DDBE+lap(+RHD I2)（用户 2026-11-19 显式授权解封）
    @{ pat = "queue_c2d_tu_ddbe_fgr_rhd.ps1";    p = 13 },  # 完整 TransUNet 上 DDBE(lapf)+FGR+RHD 九臂（用户 2026-11-27 指派；两库全归因）
    @{ pat = "queue_c2d_cross_center_matrix.ps1"; p = 2 },  # 跨中心矩阵（纯推理）；刻意最低，永不阻塞训练
    @{ pat = "queue_a0_fd_cbam.ps1";             p = 2 },   # 历史队列（FD-CBAM 消融，已收口）；2026-12-08 补登记，避免未登记 p=1 与其它未登记队列成环
    @{ pat = "queue_repro_zn.ps1";               p = 2 },   # 历史队列（Zhongnan 复现，已收口）；2026-12-08 补登记，同上
    @{ pat = "queue_c2d_rhd_r50_term.ps1";       p = 16 },  # RHD term 补齐：h / ah 在默认 ResNet50（R50+DecoderCup）上（用户 2026-11-19 直接指派）
    @{ pat = "queue_c2d_distloss_unet.ps1";      p = 20 },  # U-Net 距离类损失机制筛选（剩余两臂）
    @{ pat = "queue_c2d_cvartail_r50_3seed_zn.ps1"; p = 15 },  # R50 cvartail 补 seed / 中南（最低一档，排链末）
    @{ pat = "queue_c2d_edge_label_ops.ps1";      p = 12 },  # 标签侧边缘算子四臂：sobel_orig + morph k=7（用户 2026-11-18 直接指派，先 R50 后 U-Net）
    @{ pat = "queue_c2d_resnet_loss.ps1";        p = 8 },  # 纯 ResNet50 骨干（R50 直连 unet_dec）上的损失横评 12 臂
    @{ pat = "queue_c2d_cluster_weight_v2.ps1";  p = 7 },  # 聚类样本加权在 U-Net / 纯 R50 上的验证 4 臂（老师要求补跑）
    @{ pat = "queue_c2d_cvar_unet_w02.ps1";      p = 6 },  # U-Net 上 cvartail λ=0.2 单臂（用户 2026-11-18 直接指派，等聚类批之后）
    @{ pat = "queue_c2d_rhd_zn.ps1";             p = 6 },  # RHD sym I6 补 Zhongnan 两格（用户 2026-11-18 直接指派，等聚类批之后）
    @{ pat = "queue_old_ddbe_lapf.ps1";          p = 7 },   # 旧口径（86% U-Net 那代）DDBE 只挂 lapf 四臂；2026-11-26 用户指派，已被下方矩阵脚本取代（保留登记避免当成未登记队列）
    @{ pat = "queue_old_matrix_ddbe_rhd.ps1";    p = 6 },   # 旧口径 DDBE(lapf)×RHD 矩阵十臂（UNet I6 / R50 I2，无低频）；用户 2026-11-26 指派，单卡串行
    @{ pat = "queue_r50_loss_tail.ps1";           p = 4 },   # R50+DecoderCup 三条非贴边损失筛选（mom/bdice/farfp；用户 2026-11-27 指派「排到队伍尾部」）
    @{ pat = "queue_c2d_stack.ps1";              p = 5 }   # 叠加批（结构+损失）：等当日全部队列收口后再跑
)
# 未登记的队列按最低优先级处理：它自己等所有登记队列，登记队列只等比自己高的。
# 注意：比较器是「数字大者先跑」，所以这里必须比表中**最小**登记值还小（当前最小 5，取 1）；
# 曾经写成 10（看似「低」实则高于 8 和 5），导致 2026-11-17 16:30 的第二次互锁。
$script:UnknownQueuePriority = 1
$script:SelfPriorityCache = $null
$script:QueuePriorityPath = Join-Path $PSScriptRoot "queue_priority.ps1"
$script:TableCache = $null
$script:TableCacheStamp = $null
$script:SelfPriorityStamp = $null

# 优先级表按文件 mtime 重读：队列进程先启动、表项后补时（2026-11-17 16:30 事故），
# 已启动的进程也必须能看到新增条目，否则「我眼中的别人」与「别人眼中的自己」不一致 → 成环。
function Get-QueuePriorityTable {
    if (-not (Test-Path -LiteralPath $script:QueuePriorityPath)) { return $script:QueuePriorityTable }
    $stamp = (Get-Item -LiteralPath $script:QueuePriorityPath).LastWriteTimeUtc.Ticks
    if ($null -ne $script:TableCache -and $script:TableCacheStamp -eq $stamp) { return $script:TableCache }
    $txt = Get-Content -LiteralPath $script:QueuePriorityPath -Raw -Encoding UTF8
    $ms = [regex]::Matches($txt, '@\{\s*pat\s*=\s*"([^"]+)"\s*[;,]?\s*p\s*=\s*(\d+)\s*\}')
    if ($ms.Count -eq 0) { return $script:QueuePriorityTable }
    $script:TableCache = @($ms | ForEach-Object { @{ pat = $_.Groups[1].Value; p = [int]$_.Groups[2].Value } })
    $script:TableCacheStamp = $stamp
    return $script:TableCache
}

function Get-QueuePriorityOf {
    param([string]$CommandLine)
    if (-not $CommandLine) { return [int]$script:UnknownQueuePriority }
    foreach ($e in (Get-QueuePriorityTable)) {
        if ($CommandLine -like "*$($e.pat)*") { return [int]$e.p }
    }
    return [int]$script:UnknownQueuePriority
}

# 本进程的优先级：只从「本进程 CommandLine 查表」得到。
# WMI 偶发读不到（2026-11-17 干跑时出现过一次，返回了未登记值 1）：重试 3 次；
# 若始终拿不到 CommandLine，则**不写缓存**，让后续调用还能纠正，避免把错误值钉死。
#
# 2026-11-30 13:40 第四次互锁（空转 1h53m）：自优先级缓存**只算一次、永不刷新**，
# 而「别人的优先级」是按表 mtime 实时重读的。运行中把 queue_a0_rhd_topk 的表值 14→58 后，
# 该进程仍自认 14、看 dose=57 于是等；dose 自认 27、看 topk=58 也等 → 成环。
# 修法：自优先级缓存与表 mtime 绑定，表一变就重算，保证「我眼中的我」恒等于「别人眼中的我」。
function Get-SelfQueuePriority {
    $stampNow = $null
    if (Test-Path -LiteralPath $script:QueuePriorityPath) {
        $stampNow = (Get-Item -LiteralPath $script:QueuePriorityPath).LastWriteTimeUtc.Ticks
    }
    if ($null -ne $script:SelfPriorityCache -and $script:SelfPriorityStamp -eq $stampNow) {
        return [int]$script:SelfPriorityCache
    }
    $cl = $null
    for ($i = 0; $i -lt 3 -and -not $cl; $i++) {
        try {
            $me = Get-CimInstance Win32_Process -Filter "ProcessId=$PID" -ErrorAction Stop
            if ($me) { $cl = $me.CommandLine }
        } catch { $cl = $null }
        if (-not $cl) { Start-Sleep -Milliseconds 200 }
    }
    if (-not $cl) { $cl = [Environment]::CommandLine }
    $val = [int](Get-QueuePriorityOf $cl)
    if ($cl) {
        $script:SelfPriorityCache = $val
        $script:SelfPriorityStamp = $stampNow
    }
    return $val
}

# 兼容旧脚本：不再参与比较，只做一致性自检（不匹配时提示，实际仍以表为准）。
function Set-QueuePriority {
    param([int]$Priority)
    $real = Get-SelfQueuePriority
    if ($Priority -ne $real) {
        Write-Host "[queue] 警告：脚本手写优先级 $Priority 与优先级表推出的 $real 不一致；实际以表为准（$real）。"
    }
}

# 全序比较的唯一定义：先比优先级（大者优先），同级比 PID（小者优先）。
# A 优先于 B 时返回 $true。所有判断（含自检脚本）都走这里，避免各处各写一套。
function Test-QueueOrderBefore {
    param([int]$PriorityA, [int]$PidA, [int]$PriorityB, [int]$PidB)
    if ($PriorityA -ne $PriorityB) { return ($PriorityA -gt $PriorityB) }
    return ($PidA -lt $PidB)
}

function Test-QueuePreempts {
    param([int]$OtherPriority, [int]$OtherPid)
    return (Test-QueueOrderBefore -PriorityA $OtherPriority -PidA $OtherPid `
                                  -PriorityB (Get-SelfQueuePriority) -PidB $PID)
}

function Get-TrainingProcess {
    # WMI 的 CommandLine 偶发读空：2026-11-24 19:14 两个队同时起了 trainer（SGD 与 A0 并行抢卡、
    # 显存顶到 10.9/12 GB、ZN 臂 epoch 从 33 s 拖到 80 s），根因之一就是这里单次读不到 python 却当成空卡。
    # 改为重试 3 次，任一次读到就返回。
    for ($i = 0; $i -lt 3; $i++) {
        $procs = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" |
            Where-Object { $_.CommandLine -like "*train.py*" })
        if ($procs.Count -gt 0) { return $procs }
        Start-Sleep -Milliseconds 400
    }
    return @()
}

# 「卡上是不是真空」的稳定判定：连续 QuietSec 秒都读不到 train.py 才放行。
# 用于堵住「A 队刚起 python、B 队恰好在同一毫秒看到空卡」的并行竞态（Enter-LaunchLock 只保护启动瞬间，
# 不保护运行期，所以必须在启动前再确认一次静默窗口）。
function Wait-GpuQuiet {
    param([int]$QuietSec = 10, [int]$PollSec = 5)
    while (@(Get-TrainingProcess).Count -gt 0) { Start-Sleep -Seconds $PollSec }
    Start-Sleep -Seconds $QuietSec
    if (@(Get-TrainingProcess).Count -gt 0) { return $false }
    return $true
}

# 返回「严格优先于本队列」的其它队列进程（默认实现；需要额外开关的脚本可自行包装本函数）
function Get-PreemptingQueue {
    Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
        Where-Object {
            $_.ProcessId -ne $PID -and
            $_.CommandLine -and
            (Test-IsQueueInvocation $_.CommandLine) -and
            # 自检脚本名里也带 queue_，必须排除，否则跑自检会让队列误以为有更高优先级的队列在等
            ($_.CommandLine -notlike "*check_queue_priority.ps1*") -and
            (Test-QueuePreempts -OtherPriority (Get-QueuePriorityOf $_.CommandLine) -OtherPid $_.ProcessId)
        }
}

# 「是不是真在跑队列脚本」的判据（2026-11-19 收紧）：
# 旧写法只要求命令行里出现 queue_*.ps1 字样，于是 `Select-String ... queue_xxx.ps1`、
# `Get-Content queue_xxx.ps1`、编辑器/日志查看器这类只是「提到」文件名的进程也会被当成队列，
# 优先级还会被算成 Unregistered=1 —— 一旦这种进程长期挂着，所有队列都会永远等它（假死锁）。
# 新判据要求命令行既出现 queue_*.ps1、又出现真正的调用形式（-File 或 & 调用）。
function Test-IsQueueInvocation {
    param([string]$CommandLine)
    if ($CommandLine -notmatch 'queue_[^\s''"]*\.ps1') { return $false }
    if ($CommandLine -match '-File\s') { return $true }
    if ($CommandLine -match '&\s') { return $true }
    return $false
}

# 全局启动锁（2026-11-19 新增）：同优先级多实例（例如同一脚本按 -Only 挂了三次）靠 PID 全序排队，
# 判断与启动之间仍存在毫秒级竞态窗口 —— 两个实例可能同时看到「无 trainer、无更高优先级队列」而双开，
# 造成两张卡同时被占 / OOM。用一次性文件创建（CreateNew 原子）做互斥，只有拿到锁的实例才允许起 python。
# 锁只在「一次训练真正在跑」期间持有；进程被强杀会留下残锁，超时后带警告放行，不会永久锁死。
function Enter-LaunchLock {
    param([int]$TimeoutSec = 180)
    # 2026-11-24 19:14 事故：锁文件存在但旧实现不认持有者，等 180 s 后当「残锁」放行，
    # 于是第二个队直接起 trainer，与正在跑的那条并行抢卡（10.9/12 GB）。现在把持有者 PID 写进锁里：
    # 持有者进程活着 -> 无限期等；持有者已死且卡上无 trainer -> 清锁重抢；只有「已死且无 trainer」才放行。
    $lockPath = Join-Path $env:TEMP 'carotid_gpu_launch.lock'
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ($true) {
        try {
            $fs = [System.IO.File]::Open($lockPath, 'CreateNew', 'Write', 'None')
            $writer = New-Object System.IO.StreamWriter($fs)
            $writer.Write("$PID")
            $writer.Close()
            return $lockPath
        } catch {
            $holder = $null
            if (Test-Path -LiteralPath $lockPath) {
                try { $holder = (Get-Content -LiteralPath $lockPath -Raw -ErrorAction Stop).Trim() } catch { $holder = $null }
            }
            $holderAlive = $false
            if ($holder -and ($holder -match '^\d+$')) {
                $holderAlive = [bool](Get-Process -Id ([int]$holder) -ErrorAction SilentlyContinue)
            }
            $hasTrainer = (@(Get-TrainingProcess).Count -gt 0)
            if (-not $holderAlive -and -not $hasTrainer) {
                Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
                continue
            }
            if (-not $holderAlive -and ((Get-Date) -ge $deadline)) {
                Write-Host "[lock] 警告：等锁 ${TimeoutSec}s，持有者进程已消失（无 trainer），按残锁处理并放行"
                return $null
            }
            Start-Sleep -Milliseconds 500
        }
    }
}

function Exit-LaunchLock {
    param([string]$LockPath)
    if ($LockPath -and (Test-Path $LockPath)) {
        Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
    }
}

function Get-OtherQueue { Get-PreemptingQueue }

# 诊断用：把「到底在等谁」打成一行，写进队列日志，避免下次只能靠猜。
function Get-BlockReason {
    $parts = @()
    $tp = @(Get-TrainingProcess)
    if ($tp.Count -gt 0) {
        $parts += "python train.py PID " + (($tp | ForEach-Object { $_.ProcessId }) -join ',')
    }
    $pq = @(Get-PreemptingQueue)
    if ($pq.Count -gt 0) {
        $items = $pq | ForEach-Object {
            $name = ""
            foreach ($e in (Get-QueuePriorityTable)) {
                if ($_.CommandLine -like "*$($e.pat)*") { $name = $e.pat; break }
            }
            if (-not $name) { $name = "(未登记队列)" }
            "PID $($_.ProcessId) $name p=$(Get-QueuePriorityOf $_.CommandLine)"
        }
        $parts += "queue " + ($items -join ' ; ')
    }
    if ($parts.Count -eq 0) { return "none" }
    return ($parts -join ' | ')
}

# ---------------------------------------------------------------------------
# 显式等待（等另一个队列 / 看门狗收口）的唯一入口。
# 规则：只允许「低优先级的等高优先级的」。通用的 Get-PreemptingQueue 本来就只让低等高的，
# 所以只要显式等待也满足同一方向，等待边全部严格指向全序更高的一方 ⇒ 等待图不可能有环。
# 违反方向时立刻抛错（启动第一秒暴露），而不是静默等上几个小时（2026-12-08 事故）。
# ---------------------------------------------------------------------------
function Wait-ForScriptAhead {
    param(
        [Parameter(Mandatory = $true)][string]$Pattern,   # 正则：被等进程的 CommandLine 特征
        [string]$PrioritySource = $Pattern,               # 用谁的优先级衡量被等者（看门狗填其主队列）
        [int]$PollSeconds = 60,
        [string]$Label = ""
    )
    $other = [int](Get-QueuePriorityOf $PrioritySource)
    $self = [int](Get-SelfQueuePriority)
    if ($other -le $self) {
        Write-Host ("[queue] 致命：本队列 p=$self 显式等待了 $PrioritySource（p=$other）。")
        Write-Host "[queue] 显式等待只允许指向优先级更高的一方，否则等待图成环（2026-12-08 互锁即此因）。"
        Write-Host "[queue] 修法：把本队列在 queue_priority.ps1 里的 p 调低，或删掉手写等待改用全序。"
        throw "wait-order violation: self p=$self waits for p=$other ($PrioritySource)"
    }
    if (-not $Label) { $Label = $Pattern }
    while ($true) {
        $p = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
               Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -and ($_.CommandLine -match $Pattern) })
        if ($p.Count -eq 0) { return }
        Write-Host ("[{0}] 仍在运行（PID {1}），等待 {2}s..." -f $Label, (($p | ForEach-Object { $_.ProcessId }) -join ','), $PollSeconds)
        Start-Sleep -Seconds $PollSeconds
    }
}

# ---------------------------------------------------------------------------
# 载入即自检：本进程若是 queue_*.ps1（-File 调用），却没有登记优先级 → 直接失败。
# 未登记只会静默拿 p=1，与另一个未登记队列靠 PID 分先后，是 2026-11-15 / 2026-12-08 两次互锁的成因。
# 这里宁可启动即报错并给出可粘贴的表行，也不允许它带着不确定的顺序跑一夜。
# ---------------------------------------------------------------------------
function Get-SelfQueueScriptName {
    $cl = $null
    for ($i = 0; $i -lt 3 -and -not $cl; $i++) {
        try {
            $me = Get-CimInstance Win32_Process -Filter "ProcessId=$PID" -ErrorAction Stop
            if ($me) { $cl = $me.CommandLine }
        } catch { }
        if (-not $cl) { Start-Sleep -Milliseconds 200 }
    }
    if (-not $cl) { return $null }
    if ($cl -like "*check_queue_*") { return $null }   # 自检 / 健康检查工具，不参与互斥
    if ($cl -notmatch '-File\s') { return $null }      # 编辑器、交互式 dot-source 等
    $m = [regex]::Match($cl, '(?i)queue_[^\s''"]*\.ps1')
    if (-not $m.Success) { return $null }
    if ($m.Value -match 'queue_priority\.ps1$') { return $null }
    return $m.Value
}

$script:SelfScriptName = Get-SelfQueueScriptName
if ($script:SelfScriptName -and ((Get-SelfQueuePriority) -eq [int]$script:UnknownQueuePriority)) {
    Write-Host ("[queue] 致命：{0} 参与了互斥（dot-source queue_priority.ps1），但没登记优先级。" -f $script:SelfScriptName)
    Write-Host ("[queue] 未登记 = 静默 p={0}，只能靠 PID 与其它未登记队列分先后，随时可能成环空转。" -f $script:UnknownQueuePriority)
    Write-Host "[queue] 请在 scripts\queue_priority.ps1 的表里加一行（数字越大越先跑）："
    Write-Host ("    @{{ pat = `"{0}`"; p = <n> }}," -f $script:SelfScriptName)
    throw "未登记优先级的队列：$($script:SelfScriptName)"
}


