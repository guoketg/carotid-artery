# GPU 队列调度：从「N 个抢卡轮询」到「单消费者 + 状态落盘」

2026-11-22。适用范围：本仓 `scripts/queue_*.ps1` 那一套 `train.py` 串行排队；单卡（RTX 3060 12 GB）、一次只允许一个训练进程。

这份文档回答两个问题：为什么这一年里反复出现「挂了一晚上，早上一看什么都没跑」；以及换成 `scripts/queue_gpu_supervisor.ps1` 之后，为什么这件事在结构上不会再发生。

---

## 1. 反复发生的故障，按根因分类

| 时间 | 现象 | 根因类别 |
|---|---|---|
| 11-15 | `distloss_unet` 与 `fgr_cvartail_3seed` 各自收口首臂后互相等待，00:24 起空转 8 h 20 m，GPU 全空 | 等待语义写成「只要还有别的队列活着就等」，两者互等成环 |
| 11-16 | ResNet 损失批 11 臂一条都没开跑，17:38 起空转 20.8 h | 优先级有两个来源：脚本手写 3、表里登记 8，于是 A 认为 B 更高、B 认为 A 更高 |
| 11-17 | `cluster_weight_v2` 与 `resnet_loss` 互等 15 min，靠杀进程解开 | 表在进程启动时读进内存，后补条目对已启动队列不可见；且 `UnknownQueuePriority=10` 数值上实为最高 |
| 11-21 20:21 / 20:42 | `queue_a0_nolf`、`queue_a0_nolf_r50` 停在 `busy, waiting 60s`，状态 CSV 只有表头 | 不是死锁：进程被人工停掉（`docs/experiments.md` 记为「20:42 停止，低频口径待裁决」） |
| 11-22 07:24 | `queue_a0_fgr_rhd` 同样的 `busy, waiting`，末次心跳后进程消失，无记录、无报错 | 等待者随终端会话消失，且没有任何落盘状态 |
| 11-22 10:01→10:22 | 唯一跑完的队列释放 GPU，三个等待者早已不在，GPU 空转约 20 min | 没有常驻调度者，释放的卡无人接手 |
| 11-30 11:47→13:42 | `rhd_topk` / `topk_dose` / `fgr_v3_r50` 三条队列全活着，一条臂都没开，显存只剩 637 MiB，空转 **115.6 min** | **第四次互锁**：自优先级缓存只算一次永不刷新，而他人优先级按表 mtime 实时重读；运行中改表值 14→58 后两者互相认为对方更高。详见 §10 |
| 12-08 09:26→12:45 | `queue_four_freq_a0_3seed` 第 12 臂收口后不再开下一臂，`XNet-Zhongnan` 一臂没跑，GPU 空转 **199 min** | **第五次互锁**：两条队列都没登记（静默 p=1），同级按 PID 分先后；`queue_add3seed` 又手写等待 four_freq 收口，绕过全序。详见 §11 |

一句话概括：**卡死的不是训练代码，是「谁该用卡」这件事只存在某个 powershell 进程的内存里**。进程一没，真相应声消失，而且和「正在排队」从外部看不出区别。

顺带纠正一处容易记错的因果：11-21 那两批 nolf 并不是脚本逻辑自己转死的，是被人有意停下的；11-22 的 fgr 队列也没有留下人工记录。两类事故的共同点不是「算法错」，而是**状态没落盘、没有守护、没有续跑入口**——这也是为什么每次都表现为「一晚上白跑」，而不是「报了个错」。

## 2. 旧机制的结构性缺陷

旧机制的三个支柱全部依赖不可靠信号：

**等待者的寿命挂在交互终端上。** 队列是前台 `while` 循环，宿主窗口或会话结束就被一起终止，`status.csv` 只在 job 结束时追加一行，所以「从未执行」在文件里没有任何痕迹。

**判据是进程名，不是资源。** `Get-TrainingProcess` 只看 `python.exe` 且命令行含 `train.py`；`Get-PreemptingQueue` 只看 `powershell.exe` 且命令行含 `queue_*.ps1`。于是三种完全不同的现实在全序里长得一样：python 卡在 dataloader 不退出、残留锁没人清、队列进程自己没了。判据看不出区别，自愈就不可能发生。另外用 `pwsh` 启动的队列对别人不可见，可能两个队列同时抢卡。

**优先级是弱一致的全序，能成环。** 优先级表按文件 mtime 重读、`Unknown=1` 只是把已知的环堵住了；同级只按 PID 排、没有抢占也没有时间片，后启动者永远排在后面——合法但无限等。

**没有状态，就没有续跑。** 重启之后没有任何文件告诉你「哪几臂跑过、跑到第几个 epoch」。这是「一晚上什么都没跑」的直接机制：第二天只能靠翻 900 KB 的日志猜。

## 3. 新结构：一个消费者，状态在磁盘上

`scripts/queue_gpu_supervisor.ps1` 把 N 个竞争进程换成一个所有者。

**任务来源是清单，不是脚本。** 每个批次一个 CSV（`priority,name,args`），队列顺序就是清单顺序。新增批次只追加行，不再新写一份 `queue_*.ps1`，也不再让两个脚本互相判断优先级——环在结构上消失了。

> `priority` 列是旧 schema 的遗留字段：调度器只把它读进状态、打印在 `-DryRun` 里，**从不据此排序**（选任务是 `status -eq 'queued'` 里的第一行，即行序）。它长得像排序依据，正是 11-16 / 11-30 两次优先级互锁的病根，所以 2026-11-30 起新清单该列统一填 0；要调顺序就挪行，不要改数字。

**状态机落盘。** `logs/queue/supervisor_state.json` 记录每个 job 的 `queued / running / done / failed`、尝试次数、起止时间、退出码、日志路径。启动时按 job 名对上旧状态：`done` 跳过，`running`（说明上次半路死了）重新排回 `queued` 并注明原因。所以无论进程怎么没的，重启即续跑。

**心跳每 30 s 刷一次，job 运行期间也刷。** `logs/queue/supervisor_heartbeat.txt` 固定四行：pid / phase / heartbeat / note。原地等待时 note 写明在等谁，比如 `A0-R50DC-SPARC-wrmmlap-nolf: trainer running: PID 47244,29976`。这让「活着在排队」和「已经死了」第一次变得可区分。

**四道门禁，缺一不可。** 起 job 之前依次检查：现役 `train.py` 进程（含别人的）→ 任何遗留 `queue_*.ps1` 进程 → 残留的 `carotid_gpu_launch.lock`（无训练进程时直接清掉）→ `nvidia-smi` 可用显存 ≥ 1500 MiB。任何一条不满足就继续等，并把原因写进心跳。

**失败不阻塞后续。** 非零退出先扫日志判断是不是 `CUDA out of memory`，记进 note；重试 1 次，仍失败标 `failed` 后继续下一臂。不自动降 batch size——那会悄悄改掉实验口径，属于科学问题，不该由调度器决定。

**单实例。** `logs/queue/supervisor.lock` 存 PID，启动时若 PID 还活着就拒绝再起一个，避免「重挂一次变两个调度器」。

**脱离会话启动。** 入口是 `scripts/start_queue_bg.ps1`，用 `WMI Win32_Process.Create`（父进程是 WmiPrvSE，不是你的终端），stdout 重定向到文件，返回前校验四条：队列进程活着、心跳文件有值、训练进程状态、显存占用。用 `powershell.exe`（5.1）而不是 `pwsh` 启动，因为遗留互斥代码只认 `powershell.exe`。

## 4. 文件与用法

| 文件 | 作用 |
|---|---|
| `scripts/queue_gpu_supervisor.ps1` | 调度器本体；`-DryRun` 只校验清单并打印将要跑的命令 |
| `scripts/start_queue_bg.ps1` | 脱离会话启动 + 四条校验；`-Manifest` 起调度器，`-QueueScript` 起旧式队列脚本 |
| `scripts/queue_status.ps1` | 一次调用读出：调度器存活/心跳新鲜度、每个 job 状态、现役 trainer、遗留队列、锁、GPU |
| `scripts/manifests/*.csv` | 批次任务清单 |
| `logs/queue/supervisor_state.json` | 权威状态（可续跑） |
| `logs/queue/supervisor_heartbeat.txt` | 心跳四行 |
| `logs/queue/supervisor_status.csv` | 人读台账：`job,start,end,minutes,exit_code,log` |

```powershell
# 1) 先空跑校验清单（不占卡）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\queue_gpu_supervisor.ps1 `
  -Manifest scripts\manifests\a0_remaining_20261122.csv -DryRun

# 2) 脱离会话启动，返回前自带四条校验
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_queue_bg.ps1 `
  -Manifest scripts\manifests\a0_remaining_20261122.csv

# 3) 任何时候查状态（这是唯一该看的入口，不要去扫日志）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\queue_status.ps1
```

清单格式（逗号分隔，args 整串是用空格分隔的命令行，参数值里不要带空格）：

```
priority,name,args
30,A0-R50DC-SPARC-wrmmlap-nolf,train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --seed 42 --batch_size 8 --grad_accum 1 --max_epochs 100 --eval_test_every 0 --arch baseline --vit_layers 0 --subset SPARC --dec_wrmm 1 --dec_wrmm_op lap --dec_wrmm_mlkm 1 --dec_wrmm_nolf 1
```

## 5. 迁移与替换关系

旧的 `scripts/queue_*.ps1` 不再以进程方式挂载，保留作为「这一批跑什么、判定口径是什么」的文档与历史。要跑新批次，做法是写一份清单 CSV，而不是再写一份 ps1。

迁移时必须先清空遗留队列进程：调度器的门禁会等所有 `queue_*.ps1` 退出，这是为了防止它和旧队列在同一毫秒各自认为卡是空的。遗留队列如果永远等不到卡，调度器也会永远等它——此时 `queue_status.ps1` 的 `legacy q` 一行会直接告诉你是谁，杀掉即可，不需要再翻日志猜。

原先「人工暂停某一批」的正确姿势也变了：改 `supervisor_state.json` 里对应 job 的 `status` 为 `done`（或从清单里删掉该行）然后重启调度器，而不是杀进程。杀进程只会在文件里留一个 `running`，下次启动被要求重跑。

## 6. 2026-11-22 的实测记录

10:36 `-DryRun` 通过，清单 6 臂解析正确（2 条 nolf_r50 + 4 条 FGR+RHD）。

10:37 交付启动，cmd PID 48944，调度器 PID 8336：

```
[verify] ok: queue PID 8336 alive
[verify] heartbeat: pid=8336 | phase=waiting | heartbeat=2026-11-22T10:37:49
         note=A0-R50DC-SPARC-wrmmlap-nolf: trainer running: PID 47244,29976
[verify] trainer PID: 47244,29976
[verify] gpu used: 11079 MiB
```

`queue_status.ps1` 输出：心跳 0.4 min fresh，`phase=waiting`，6 臂全部 `queued`，GPU 100% / 11089 MiB。也就是说调度器没有抢卡，而是正确识别出「旧队列正在跑、要等它」，并把等谁写在了磁盘上。

当前编排：遗留的 `queue_a0_nolf` 先跑完它自己的 2 臂（已按你的指令重启，注意它原先是「低频口径待裁决」被暂停的，这一批读数按筛选口径看）；它退出后调度器接手清单里的 6 臂（nolf_r50 两格 → FGR+RHD 组合四格），预估 4–5 h。

## 7. 运维约定

判断「到底跑没跑」只有一个入口：`queue_status.ps1`。看三样——`supervisor: alive`、`heartbeat ... fresh`、`trainer` 是否有 PID。三样都有就是真在跑；`heartbeat` 标 `STALE`（超过 5 min 没刷）说明调度器自己卡住了；`phase=waiting` 且 note 里写着 `trainer running` 是正常等待，不是故障。

GPU 空闲但 `phase=waiting` 且 note 不是 trainer 时，按 note 里的原因处理：`legacy queue alive` 就清遗留进程，`gpu free N MiB < 1500` 就等显存释放，`stale launch lock cleared` 属于自愈中，下一轮就会起。

## 8. 守护与自愈（2026-11-22 追加）

这台机器默认常开，唯一的意外是实验室断电，所以补的不是「人盯着」，而是「不需要人盯着」。

**看门狗 + 计划任务。** `scripts/watch_queue.ps1` 单次执行三分类判定：调度器进程不在 → 重启；进程在但心跳超过 10 分钟没刷且没有 trainer → 杀掉重挂；一切正常 → 只在 `logs/queue/watchdog.log` 写一行 `ok: supervisor PID …, heartbeat …min, trainers=…, pending=…`。重启走的是同一个 `Win32_Process.Create` 脱离路径，并且从 `supervisor_state.json` 续跑，不会从零开始。已注册计划任务 `carotid-gpu-queue-watch`，每 5 分钟一次（`schtasks /SC MINUTE /MO 5`），当前状态 Ready。

断电重启之后的恢复就靠这一个任务。因为这台机器重启后不会自动进桌面（无人登录），任务**已改为以 SYSTEM 账户运行**（`schtasks /RU SYSTEM /RL HIGHEST`），不再依赖任何人登录，也不需要保存账号密码。

改之前先验了一件事：SYSTEM 账户能不能真的用上 GPU。探针结果（`logs/queue/sys_probe.log`）是 `whoami: NT AUTHORITY\SYSTEM`、`cuda_available True`、`device NVIDIA GeForce RTX 3060`，说明无人值守时训练起得来。任务本身也实测跑过：`Last Run Time 11:01:32`、`Last Result 0`、`watchdog.log` 在 11:01:33 写出 `ok: supervisor PID 36588`。

代价要说清楚：断电重启后由 SYSTEM 拉起的调度器和训练进程，其产出的日志与权重文件属主是 SYSTEM。目录 ACL 继承仍然给了本账号访问权，日常读写没问题，但如果以后要对这些文件做很细的权限操作，需要知道它们不是以你自己的身份创建的。

**休眠抑制。** 调度器一启动就调 `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`，任务结束或退出时释放，避免「人走了、显示器黑了、机器跟着睡了」这类隐蔽丢帧。

**磁盘门禁。** 起 job 前额外检查 `E:` 剩余空间，低于 15 GB 就暂停并写进心跳。整夜每 epoch 存两套权重（`epoch_N.pth` 与 best），磁盘吃满是另一种「早上一看什么都没跑」。

**孤儿训练进程接管。** 这是今天补的最实质的一条：如果调度器自己被杀，而 `python train.py` 还活着，重启后的调度器会用命令行匹配把那个进程认领下来（状态 `running` + `adopted orphan trainer PID x`），等它自然结束，再按日志里有没有 `test summary` 决定标 `done` 还是重排。有了这条，「调度器死一次」不再等于「那一臂白跑 100 epoch」。

**活儿干到哪了，写在心跳里。** 跑 job 期间每 30 秒读一次日志尾部，把 `ep 62 val 91.34%` 或 `iter 2180` 写进心跳 note，`queue_status.ps1` 直接显示。不必再开日志找进度。

**晨间汇总。** `scripts/queue_report.ps1` 从 `supervisor_state.json` 取当前批次的臂，加 `-Scan` 则扫最近 N 小时所有日志，抽出 `select_val` 与 `test summary`，输出一张 `arm / best_ep_val / dice / assd / hd / hd95` 表。10:56 实跑一次，昨夜 20 臂全部落表，其中 R50×ZN 的 `ddbeLap+RHD I2` 最高 92.10，U-Net×SPARC 的 `wrdmlap+RHD I6` 最低 88.35。

## 9. 已知限制

调度器只管「串行、不丢、可续」，不管科学口径：不会改 batch size、不会跳过失败的臂、不会自己判断某一臂是否该重跑。清单是手写的，priority 目前只作记录与排序参考（单消费者下真正决定顺序的就是清单行序）。`nvidia-smi` 假定单卡；多卡要改显存门禁与进程占用判定。旧队列脚本的优先级互斥代码保留未删，是为了在迁移期还能用 `-QueueScript` 起单个旧脚本。

## 10. 第四次互锁（2026-11-30）：自优先级缓存永不刷新

**这是本文档 §3 已经解决过的问题，因为绕过调度器走旧路径而复发。事故本身不是新根因，是旧根因的第四个变种。**

### 10.1 时间线

| 时刻 | 事件 |
|---|---|
| 10:52 | `queue_a0_rhd_topk.ps1` 六臂挂载，表值 p=14，进程把自值 14 写进缓存 |
| 11:12 / 11:27 | ZN-k64、SPARC-k64 收口，exit 0 |
| 11:41 | `queue_a0_topk_dose.ps1` 八臂挂载，当时表值 27，自值缓存 27 |
| 11:42 | `queue_fgr_v3_r50.ps1` 六臂挂载，自值缓存 13 |
| 11:45 | **为了让 topk 六臂连贯跑完，把表里 topk 由 14 改成 58、dose 由 27 改成 57** |
| 11:47:17 | ZN-k16 收口，exit 0。此后 GPU 全空 |
| 13:40 | 用户问进度才发现：三条队列都活着，显存 637 MiB，无任何 trainer |
| 13:42:54 | 修复后 SPARC-k16 起跑，空转 **115.6 min** |

### 10.2 根因

`scripts/queue_priority.ps1` 里两个函数的一致性假设被打破：

- `Get-QueuePriorityTable` 按文件 mtime 重读 → **看别人**是实时的；
- `Get-SelfQueuePriority` 里 `if ($null -ne $script:SelfPriorityCache) { return ... }` → **看自己**只在首次调用时算一次，之后永不刷新。

于是改表之后：

```
topk：自认 14（缓存），看 dose = 57（实时）→ 认为对方高 → 等
dose：自认 27（缓存），看 topk = 58（实时）→ 认为对方高 → 等
```

严格全序的前提是「我眼中的我」恒等于「别人眼中的我」。自值缓存把这条前提破坏掉了，环就回来了。这与 11-17 第三次事故的 ③a 是**同一个根因**——当时的修法只覆盖了「他人优先级」这一路，自值这一路漏了，注释却写成已修复，导致后来者（包括本次）误以为运行中改表是安全的。

### 10.3 已做的修复

1. `Get-SelfQueuePriority` 的缓存与表 mtime 绑定（新增 `$script:SelfPriorityStamp`），表一变就重算自值。**注意：这只对修复后启动的进程生效，已在运行的进程仍带着旧代码和钉死的自值。**
2. 停掉两条零完成的空转队列，表值统一回 topk 14 > dose 13 > fgr 12，与各自启动时的自值一致，环解开。
3. **把后续 14 臂迁到调度器**：`scripts/manifests/topk_dose_fgrv3_20261130.csv`（dose 八臂 + fgr_v3_r50 六臂），由 `queue_gpu_supervisor.ps1` 单消费者执行，`-DryRun` 14 臂解析通过。两条旧队列进程已停，不再参与优先级互斥。

### 10.4 优先级到底该怎么用

**首选：不要用优先级。** 新批次一律写清单 CSV 交调度器，顺序就是行序。单消费者下不存在「两个进程互相判断谁更高」，环在结构上不可能出现。这是 §3 已经给出的答案，本次事故的直接教训是**没有遵守 §5 的迁移约定**。

```powershell
# 新批次的唯一正确姿势
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\queue_gpu_supervisor.ps1 `
  -Manifest scripts\manifests\<批次>.csv -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_queue_bg.ps1 `
  -Manifest scripts\manifests\<批次>.csv
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\queue_status.ps1
```

**次选：确实要用旧 `-QueueScript` 路径时，三条硬规则。**

1. **表值只在队列启动前改，运行中一律不改。** 要调整顺序，停掉尚未开跑的队列、改表、重挂——不要热改。本次就是热改导致的。
2. **同一时刻只挂一条旧队列。** 需要串行多批，就把它们合成一份清单交调度器，而不是挂三个进程让它们自己排序。
3. **挂载后必须回读阻塞原因。** `Get-BlockReason` 会把「在等谁、对方 p 多少」写进 `logs/queue/queue_run_*.log`。两条日志互相指向对方且都不含 `python train.py`，就是环，立刻处理。

**判据：GPU 空 + 队列活 = 故障，不是排队。** 正常等待时 note 里一定有 `trainer running: PID …`。本次三条日志里只有 `queue PID … p=…`、没有 trainer，这就是环的指纹。`queue_status.ps1` 的 `phase=waiting` 且 note 不含 trainer 时同理。

### 10.5 还没补的口子

看门狗 `carotid-gpu-queue-watch` 只守调度器，**不守旧式队列**：本次三条旧队列互等近两小时，计划任务每 5 分钟跑一次却一路记 `all jobs finished (pending=0); watchdog idle`，因为旧清单确实没有 pending。也就是说旧路径没有任何自动告警。要么按 §10.4 全部迁走，要么给看门狗加一条「有 `queue_*.ps1` 存活、无 trainer、GPU 空闲超过 N 分钟就告警」的判据。在补上之前，旧路径的风险只能靠人工回读日志兜底。

## 11. 第五次互锁（2026-12-08）：两条队列都没登记 + 手写等待绕过全序

### 11.1 时间线

| 时刻 | 事件 |
|---|---|
| 03:35:05 | `queue_four_freq_a0_3seed.ps1` 挂载（PID 30684）；优先级表里**没有**它的条目 |
| 03:40:01 | 看门狗 `watch_four_freq.ps1` 起（PID 19004） |
| 09:08:48 | `queue_add3seed.ps1` 挂载（PID 22132）；表里同样**没有** |
| 09:26:38 | 第 12 臂 `FOURFREQ-A0-XNET-SPARC-s1029` 收口 exit 0；下一臂 `XNET-Zhongnan-s42` 进入等待，此后再无 job 启动 |
| 09:26 → 12:45 | 两条队列互等：four_freq 见 add3（未登记 p=1、PID 更小）→ 等；add3 手写等待 four_freq 收口 → 等。GPU 全空，无任何 `train.py` |
| 12:45 | 用户问进度才发现；`queue_run_20261208_0335.log` 整段刷 `blocked by: queue PID 22132 (未登记队列) p=1` |
| 12:45:48 | 登记 p=9 / p=8 后 `XNET-Zhongnan-s42` 起跑，空转 **199 min（3 h 19 m）** |

已完成的 XNet-SPARC 三个 seed 未受影响，`queue_four_freq_a0_3seed_status.csv` 里三条都是 exit 0；损失只是 199 min 空转。

### 11.2 根因

两个缺陷叠加，缺一不成环：

1. **未登记 = 静默 p=1。** `UnknownQueuePriority = 1` 的本意是「未登记只等不抢」，但两条**未登记**队列之间仍是同级，按 `(优先级, PID)` 全序由 PID 决定先后：add3 的 PID 22132 < four_freq 的 30684，于是 add3 被判优先，four_freq 永远等它。
2. **手写等待绕过全序。** add3 里的 `Get-Add3Blockers` 直接 `-match 'queue_four_freq_a0_3seed|watch_four_freq'`，这条边不经过 `Test-QueuePreempts`，所以「全序无环」的证明覆盖不到它。

两者合起来才是环：four_freq 的等待来自全序（低等高的，方向正确），add3 的等待来自手写（等价于「我等你收口」）。只要 add3 在自造的那条边上排到了 four_freq 前面，环就闭合。

### 11.3 修复（结构性）

目标不再是「这次补上登记」，而是让**所有等待边都指向全序更高的一方**：

| 项 | 内容 |
|---|---|
| 消除静默降级 | `queue_priority.ps1` **载入即自检**：本进程是 `queue_*.ps1`（`-File` 调用）却没登记 → 立刻抛错，并打印可直接粘贴的表行。未登记队列不会再带着不确定顺序跑一夜 |
| 统一显式等待 | 新增 `Wait-ForScriptAhead`：显式等待的唯一入口，启动时校验「只能等优先级更高的一方」，反序直接抛错 |
| 补登记 | `queue_four_freq_a0_3seed` p=9、`queue_add3seed` p=8；顺带把自检报出的 `queue_a0_fd_cbam` / `queue_repro_zn` 补登记为 p=2 |
| 收敛手写等待 | `queue_add3seed.ps1` 删除 `Get-Add3Blockers` 循环，改用 `Wait-ForScriptAhead` |
| 可自检 | `check_queue_priority.ps1 -Static` 从 2 个 error 回到 **0 error**（只剩同级并列的 warning，全序下不成环） |

**不变量**：通用阻塞的边是「低 → 高」，显式等待经校验后也只能是「低 → 高」，两类边全部严格单调 ⇒ 等待图无环。这比「每次记得登记」可靠，因为它把违规变成**启动即失败**，而不是几小时后靠人发现。

### 11.4 有据可查的五次互锁

| # | 日期 | 参与队列 | 空转 | 直接根因 |
|---|---|---|---|---|
| 1 | 11-15 | `distloss_unet` ↔ `fgr_cvartail_3seed` | 8 h 20 m | 等待语义写成「只要还有别的队列活着就等」 |
| 2 | 11-17 16:30 | `cluster_weight_v2` ↔ `resnet_loss` | 15 min | 表在进程启动时读进内存 + `Unknown=10` 实为最高 |
| 3 | 11-16 17:38 → 11-17 14:22 | `resnet_loss` ↔ `stack` | 20.8 h | 自身优先级手写 3、表里登记 8 |
| 4 | 11-30 11:47 → 13:42 | `rhd_topk` / `topk_dose` / `fgr_v3_r50` | 115.6 min | 自优先级缓存永不刷新，热改表后互指 |
| 5 | 12-08 09:26 → 12:45 | `four_freq_a0_3seed` ↔ `add3seed` | 199 min | 两条都未登记（p=1）+ 手写等待绕过全序 |
| | | **合计** | **≈ 34.6 h** | 全部是「谁该用卡」的协调层，与训练代码无关 |

另有三次**空转但不是死锁**，不计入上表：11-21 两条 nolf 队列被人为停掉、11-22 07:24 等待者随终端会话消失、11-22 10:01→10:22 无调度者接卡（约 20 min）。

### 11.5 与 §10.5 的关系

§10.5 留的口子是「看门狗只守调度器，不守旧式队列，旧路径没有告警」。本次没有补告警，而是把旧路径的**违规前置到启动时刻**：未登记、等待方向反了，都在第一秒失败，不再需要「跑一夜后由人发现」。旧路径仍建议按 §10.4 迁到调度器；只要还有人用 `-QueueScript`，就仍需要「GPU 空 + 队列活 + 无 trainer = 故障」的人工巡检兜底。
