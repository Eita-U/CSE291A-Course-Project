# Phase 2：Ready-step prioritization 与 controlled release——第二轮开发和实验计划

状态：第二轮已加入独立规则开关、机制事件、可复现 workload、pilot 和开发 workload 验证入口。真实 Qwen 的探针和开发场景见[运行记录](ready_round2_pilot.md)。本文继续作为开发集选参和独立测试的计划。

负责人：Yuchen。代码基于 `yuchen/ready-step-scheduler`；Phase 1 FIFO baseline 保持不变。

## 1. 研究问题、范围和上一轮证据

研究问题：在固定模型服务资源下，调整已有 agent 后续步骤的优先级，以及新 agent 的启动节奏，能否改善完整任务的完成时间，同时保持吞吐量、质量和公平性？

本轮主线是任务级调度。KV 估算、反馈调整推理并发、请求成本预测、缓存淘汰策略分别属于其他探索方向，不在本轮混合实现。缓存复用可以作为单独的合作扩展。

### 1.1 上一轮保留为 v1 结果

原始资料：`results/phase2-ready-formal-20261115/`。

- 16 个开发 run，60 个测试 run；912 个操作性完成的任务，1936 次测量请求。
- 开发集选中 C=4、K=12、burst=3、aging=1 秒。
- 测试中确实存在竞争：30 次 continuation 入队时，其前面有新任务首步；47 个 dispatch 时刻存在这种竞争，全部由 aging 退回 FIFO。
- 372 次新策略 dispatch 中实际 queue overtake 为 0，任务启动等待没有超过 1 ms。
- 每批只有 12 个任务，选中的 K=12 不产生 admission backlog。
- 与 tuned FIFO 相比，没有稳定额外收益；显存峰值约 3826–3834 MiB。
- 输入与实际输出 token 数匹配，但算术质量结果并非逐请求完全相同。
- 缓存复用关闭；输入由脚本预先生成，不是新回答驱动的闭环 agent。

因此不能把上一轮解释为“没有 continuation”或“没有竞争”，也不能解释为“这种方向普遍无效”。它显示所选规则在这组负载中没有改变 FIFO 行为。

旧测试结果只用于形成新的研究问题和说明局限，不再作为第二轮选择参数的评分数据。第二轮使用新版本 generator、新内容 seeds、新到达计划和新测试会话。

### 1.2 要验证的假设

| 假设 | 可观察的机制 | 可能收益 | 可能代价/反例 |
| --- | --- | --- | --- |
| H1：优先推进已有任务可能更早交付完整结果 | continuation 实际越过更早 ready 的首步 | 平均、p50 任务完成时间下降 | 长 agent 抢占机会，单步/新任务或 p95 变差 |
| H2：限制活跃任务可能减少同时推进的工作集 | 确有任务等待启动名额 | 降低竞争或状态压力 | 工具等待期间 worker 空闲，吞吐量下降 |
| H3：公平性保护存在效率取舍 | burst/aging/RR 确实改变选择 | 限制新任务/长任务的延迟 | 过强保护使策略退化为 FIFO |
| H4，可选：连续推进可能改善缓存局部性 | 实际缓存命中、prefill 工作减少 | 降低重复 prefill/恢复开销 | 保留更多缓存占内存；任务顺序不保证命中 |

H1 不要求缓存收益。H2 不等于 GPU 内存必然下降：K 管理客户端活跃任务，不能自动释放后端 slot KV。H4 不并入主实验解释。

## 2. 参数和系统边界

| 名称 | 定义 | 本轮原则 |
| --- | --- | --- |
| C | 同时 outstanding 的模型 HTTP 请求上限 | 在开发集调好后固定；与 server slots 分开 |
| K | 已 admitted、尚未完成的 agent 任务上限 | 包含工具等待中的任务；允许无限制 |
| P | llama.cpp 并行 slots 数 | 同一实验 block 内固定 |
| B | 首步与 continuation 竞争时允许的连续 continuation 优先次数 | global dispatch 级计数，不按 worker 分别计算 |
| T | ready 请求的 aging 阈值 | 从 ready/enqueue 开始，不能与任务 arrival 混淆 |
| S50/S95 | 校准阶段观察到的请求服务时间分位数 | 必须注明 workload、C、缓存配置和 API/backend 时间口径 |
| μ | 某 workload mix 下的经验任务承载能力 | 用于设计到达率；不能作为跨 workload 的固定常数 |

每个任务同时最多有一个 outstanding LLM 请求。下一步必须在前一步推理及工具等待结束后 ready。模型请求不抢占、不在生成到一半时重新入队。

推理结束后释放 C 名额；工具等待期间保留 K 名额；任务结束或失败后释放 K 名额。任务名额与 GPU slot 没有固定的一一对应关系。

不使用任务真实剩余步数、未来输出长度或完整 trace 长度作为调度输入。这些信息可以用于结果分组，不能成为 oracle policy。

## 3. 需要开发的功能

以下是新增需求，当前入口不能直接执行本文全部实验。

### 3.1 可独立开关的调度规则

| 规则 | 明确定义 | 用途 |
| --- | --- | --- |
| FIFO | 按实际 request enqueue 顺序 dispatch | 不修改的 baseline |
| Continuation-first | 有 continuation ready 就先处理；同类 FIFO | 无公平性保护的机制参照，不宣称生产可用 |
| Continuation + burst | 仅在首步和 continuation 同时 ready 时计连续优先次数；达到 B 后给最早首步机会，随后重置 | 研究按 dispatch 次数保护公平性 |
| Continuation + aging | 最早 ready 请求等待超过 T 则先执行，否则 continuation-first | 研究按时间保护公平性；此分支不同时启用 burst |
| Task round-robin | 按任务注册顺序维护持久轮转 cursor，每次从 cursor 后选择下一个 ready 任务，跳过工具等待任务；新任务加入轮转尾部 | 简单 task-aware 公平性参照 |
| Burst + aging，可选 | 从已验证的两种规则组合；明确 aging 先于 burst 的选择顺序 | 仅在单独规则有必要组合时增加，不默认扩展大网格 |

需要支持真正的 `aging off`、`burst off`，不能用一个未经解释的巨大数冒充关闭。新增行为必须版本化并写测试。当前 burst 计数逻辑和上述竞争时计数定义不同，修改时必须明确记录差异。

RR 在“每任务只有一个 outstanding 请求”时可能与 request FIFO 等价。必须从实际 dispatch 顺序检查；不能仅改名就把它算作不同机制。

K 独立于上述规则：可以为 FIFO、选定规则分别启用同一个固定 K。主线不把 K 做成动态控制器。

### 3.2 任务池与 manifest

新增可配置任务池，先组合成完整 manifest，再运行；运行期间不临时挑选有利任务。

配置至少包含：profile 比例、任务数、seed、arrival 类型/参数、步骤数、输入长度、输出设置、工具延迟、上下文模式。

同一个 manifest 包含每个任务和步骤的完整定义、计划到达时间、完整 generation settings、输入 hash、结果检查规则及依赖关系。每个策略使用完全相同的 manifest 和 arrival schedule。

同时区分三种输入模式，禁止混用名称：

1. 独立/共享参考文本的 scripted steps。
2. 固定历史的 trace/reference replay；历史中是预先记录的回答和工具结果。
3. 闭环 agent；把本次模型回答/工具结果实际加入下一步输入。

主性能实验先使用模式 1、2。模式 3 可做独立正确性验证，不能假定跨策略生成的后续 prompt 一定相同。

### 3.3 可观察性

在原有 events/请求/任务记录上增加或明确保存：

- `task_arrival`、`task_admitted`、`step_ready`、`dispatch`、`tool_start/end`、`task_terminal`。
- 可比较的 enqueue sequence，以及每次 dispatch 前的最早 ready 请求、最早首步和最早 continuation。
- 当次是否存在“更早首步 vs 后续 continuation”的竞争。
- 实际选中请求、选择原因、是否越过更早 ready 请求、越过数量。
- aging/B 是否实际触发；不能把 reason=continuation 等同于发生改序。
- K 使用量、等待 admission 的任务数、等待时长；不能仅凭 active_tasks=K 推断发生阻塞。
- ready backlog、in-flight 请求数、worker 空闲时间；区分工具等待导致的空闲和没有外部任务到达。
- policy 决策耗时、状态维护开销；完整 client CPU 与选择函数耗时分别报告。

事件可流式写 JSONL，避免长期实验把所有文本和 events 都保留在内存中。API handler、runner 的历史、模型 KV、磁盘文件占用分别说明。

## 4. 阶段 A：校准系统，不先猜 aging 秒数

### A1. 环境和资源核对

核对 EC2/GPU、CPU/RAM、driver、模型 hash、llama.cpp commit/binary version、chat template、KV dtype、P、总 context、slot context、cache 选项、HTTP timeout。

主 synthetic block 的初始参考仍为 Qwen3-1.7B Q8_0、P=4、总 context=16384、每 slot 4096。是否继续使用，依据校准结果确定；一旦 block 冻结，所有策略保持相同。

只有明确更换了整个 block 才能改变 server slots/KV 预算。不能为某个 policy 单独扩大服务器资源，不能把运行时配置的内存边界当作 GPU 的通用物理上限。

本轮先只测部署机器，不必先建立每任务 CPU/GPU 内存预测器。

### A2. 请求服务时间和输入边界

- 覆盖短/长输入、短/长输出；初始输出长度候选为 16/64/128 tokens。
- 输入长度以实际模型 tokenizer 的完整模板 token 数为准。可继续用词数生成 padding，但必须另外报告真实 tokens。
- 每个请求的完整 prompt + 输出预算留有 slot 余量。超长输入专门作为失败测试，不混入主性能比较，也不能在某策略下偷偷截断。
- C=1/2/4 做小规模 profiling，每类初始至少 8 个请求；保留预热与测量的边界。
- 记录 API 时长；runtime 提供时再记录 prompt/prefill、decode 时间和缓存 tokens。缺失字段标为 unavailable，不能填 0。
- 得到请求耗时分布及 S50/S95。Aging 候选由这些测量转换为固定秒数，正式测试中不动态更新。

### A3. 到达率校准

对准备使用的 workload mix，测量固定并发 FIFO 的吞吐量和 backlog 趋势，确定经验承载范围 μ。使用足够长的连续到达/补充任务测量，不能仅用 12 个任务的启动加 drain 时间认定稳定容量。

初始负载点可取约 0.3μ、0.7μ、接近 μ、超过 μ；这些是设计候选，最终还要依据实际排队趋势标注低负载/饱和/过载。固定“每秒一个任务”不能跨 workload、设备直接称为低负载。

顶层任务 arrival 使用 open-loop 日程；一个任务内部仍是推理—工具—下一步的依赖流程。K 不能反过来修改 offered arrival 时间。

产物：`calibration.json`、硬件/runtime manifest、每种 mix 的容量估计与适用范围、预估每条件耗时。

## 5. 阶段 B：机制检查——先证明它改变了什么

先 mock event-gated 测试，再做少量真实模型探针。探针只验证行为，不作为正式性能证据。

### B1. 基础正确性

- FIFO dispatch 顺序不变；C 和 K 不被突破。
- 同任务步骤依赖正确，工具等待不占 inference worker。
- 失败、timeout、取消、关闭后无名额泄漏、无悬空 Future、无静默漏任务。
- 延迟从计划/观察到达开始计，包含 admission wait；原有测试继续通过。

### B2. 竞争与改序探针

构造 A 完成一步、B 首步先入队、A continuation 后入队的情况，在 worker 下一次可用时观察选择。

- FIFO 应先 B。
- 无保护 continuation-first 应先 A。
- T 足够大且 burst 未耗尽时，应允许先 A。
- 最早请求超过 T 时，应明确由 aging 先处理最早请求。
- 达到 B 后，应按 burst 规则给首步机会。

在真实模型中使用测得的请求耗时安排小波次；校准阶段允许调整开发到达间隔以产生竞争。正式 manifest 冻结后不依据某次模型的完成时刻临时安排外部新任务。

### B3. Controlled-release 探针

任务总数至少 4K、且到达足够快。验证等待 admission 的任务数确实大于 0；任务结束/失败后名额正确释放。

另设长工具等待反例：所有 K 个任务都在等工具，观察 worker 是否因此空闲。记录这种代价，不越过 K 偷启动额外任务来掩盖。

### B4. 公平性与边界

- 长 agent：6–8 步；短 agent：1 步；新任务持续到达但总数/时间有边界。
- 用纯 continuation-first 暴露延迟风险，再验证保护规则是否起作用。
- ready aging 只能保护已进入 ready queue 的请求；它不能直接帮助仍在 K 外等待 admission 的任务。
- RR/burst 的机会公平不等于墙钟时间上界；非抢占长请求、长工具等待、过载会限制保证。

### B5. 进入大规模调参的门槛

以下是本项目建议的工程门槛，不是公开 benchmark 的标准，也不是要求测试集必须有收益：

- correctness 全通过。
- 至少一个 development targeted scenario 中，真实模型 continuation 策略在不少于 3 个任务上产生累计至少 10 次实际 overtake；同时有 FIFO 顺序对照。
- 至少一个 K 有界的 development scenario 中，有至少 3 个任务出现可解释的非零 admission wait，且 cap 未超出。
- aging/burst 的保护及工具等待空闲反例均能从事件重建。

达不到门槛时停止扩大 AWS 矩阵，先检查规则/时序/观测。不能把“未触发”当作“策略无效”，也不能只挑有利负载删除反例。低负载、单步等 null control 不要求改序。

## 6. 阶段 C：构造开发 workload 和负例

先按池组合、存 manifest，再在小规模开发阶段确认其性质。

| 场景 | 初始具体构造 | 检查的问题 |
| --- | --- | --- |
| Wave competition | 先启动一波 3 步任务，在预计首步完成前加入新首步波次；arrival 间隔参考 S50，保存为固定时间表 | continuation 与更早首步竞争时，是否真实改序 |
| Sustained mixed | 1/3/8 步任务混合，输出 16/64/128 tokens，持续到达；覆盖约 0.7μ、接近 μ 和短暂过载 | 稳态积压、完成时间和公平性 |
| Burst backlog | 一次或分波到达至少 8C 个任务；K 候选最大有限值小于任务数 | controlled release 是否生效、有何代价 |
| Tool-heavy | 工具等待从 0、约 0.5S50 到 2S50/5S50；混入无工具单步任务 | 小 K 是否导致空闲；应否允许更多启动 |
| Long-agent counterexample | 长 agent 6–8 步，混入大量很快完成的单步任务 | continuation-first 是否损害短/新任务 |
| Low-load/null | 小于经验容量的连续到达；另有全部单步场景 | 没有竞争时是否只有额外开销 |
| Context growth | 固定历史逐步增长，实际 token 长度受 slot 上限约束 | 耗时变化与逻辑 KV 使用，不自动推断释放显存 |

主要开发/测试 batch 初始取 N=32（C≤4 时），足以让 K=4/8/16 有机会产生积压；N=64 可作为预注册的额外 burst 测试。长时间 arrival 测试按固定时长和 drain 规则配置，不强制都只有 32 个任务。

任务池各轴独立：不要固定“多步=长输入=长输出”，否则无法分清收益来自任务结构还是请求成本。Mixed 比例写入配置；短/长任务分组定义在看结果之前冻结。

所有任务结束的 makespan 与平均完成时间分开报告。更早完成部分任务不代表总工作量下降或吞吐量增加。

## 7. 阶段 D：有限的开发集调参

### D1. 选 tuned FIFO

P 固定，C 初始候选为 1/2/4，K 无限制。主线不把 C>P 当作优化；如测 oversubscription，应单列为服务器内部排队诊断。

在多个 development mixes 上选一个 C，而不是在每个测试 case 上挑最好的 C。预先冻结 mixes 的权重和选择目标；每个 mix 等权是初始建议。Baseline 必须调好，不能只比较 C=1。

### D2. 先选排序规则，K 不限制

初始候选：FIFO、纯 continuation、burst B∈{1,3,7}、aging T∈{1,4,16}×校准 S95、一个明确定义的 RR。共 9 个配置；不同时扫描所有 burst×aging 组合。

aging 使用哪个参考分布的 S95，必须在校准后写清；转换为秒后冻结。`off` 也要作为真正关闭的机制参照。Burst+aging 仅在前述结果显示互补需求时加入有限确认候选。

优先在 competition 与 fairness counterexample 两个 development scenarios 做每组 2 次筛选。对候选中明显更慢、质量变差或公平性不合要求的配置保留原始记录，不进入最终选择。

### D3. 再选 K，并与组合进行确认

K∈{C,2C,4C,unlimited}。用 FIFO 与选定排序规则分别测试同一 K 集合，至少覆盖 burst backlog 和 tool-heavy。已完成且配置/输入相同的 unlimited 结果可明确标记复用，不伪装成新重复。

最终在开发场景整体上选择一个规则、一个 K，再做少量确认。不能假定独立最优参数组合后仍最优。若 unlimited 最好，应保留它，并明确 admission 机制在该范围没有收益；不能强制选择更小 K 来证明有效。

### D4. 选择目标和保护约束

初始建议，以校准/开发阶段正式写入 `selection_spec.json` 为准：

- 主目标：完整任务平均完成时间；场景等权，使用相对 tuned FIFO 的归一化结果，避免大场景支配。
- 必须同时报告 p50/p95，不以单一平均值决定是否“更好”。
- 质量/失败：相同任务、生成设置和检查规则；新增失败、额外质量失败必须披露，不能静默忽略或用更短输出抵换。
- 初始效率/公平性 guardrails：总体吞吐量不低于 tuned FIFO 的 95%，总体 p95 不高于其 110%，预定义长任务组 p95 slowdown 不高于 1.25。数值是本项目候选要求，若修改，只能在看测试结果之前解释并冻结。
- 新任务的 ready wait、admission wait 使用绝对时间分位数和最大值；不能除以 baseline 的零等待。
- 不能满足保护约束时，允许选择 FIFO/无限制 K，形成负面结论。

质量检查受模型数值差异影响时，报告 paired outcome changes 和失败任务。若要提出非劣效容忍度，需要在测试前给出依据和样本量；不能测试后看到差异再放宽。

产物：候选全集、全部开发结果、选择理由、机制激活报告、代码/配置/manifest hash。然后生成 `frozen_selection.json`；测试期间只执行，不修改。

## 8. 阶段 E：新的独立测试

### E1. 划分和防止测试集泄漏

- 使用 v2 namespace、新任务内容、arrival seeds；不复用 v1 测试结果选参。
- Synthetic 开发和测试任务内容、ID、到达计划分开；测试保留同类分布和未参与调参的 mix/rate。
- 真实 trace 按完整 session 划分；检查重复会话，必要时按来源/共享前缀组隔离。不能把同一会话不同步骤分到两边。
- 记录 dataset revision、session IDs、筛选理由和数量。对所有策略用相同筛选，不只排除某策略失败的任务。
- 测试集的时延/吞吐量数据在 freeze 之前不参与设计选择。Unit/mock 检查 manifest 结构不等于用真实测试性能调参。

### E2. 主比较组

| 组 | 排序 | K | C |
| --- | --- | --- | --- |
| G1 | tuned FIFO | unlimited | development 选定 |
| G2 | 选定 task-aware 规则 | unlimited | 同 G1 |
| G3 | FIFO | 选定固定 K | 同 G1 |
| G4 | 选定规则 | 同 G3 | 同 G1 |

这四组分离 ordering 与 release 的作用。C=1 FIFO 可以保留为少量诊断，不作为主要性能对照。若某两组在该负载中完全等价，应标记等价，不能重复计作机制证据。

### E3. Synthetic 正式矩阵

初始保留 6 类：wave competition、sustained mix、burst backlog、tool-heavy、long-agent counterexample、low-load/null。输入增长可作为 sustained mix 的一个预注册子类型，预算足够再独立扩展。

每类 4 个主要比较组、3 次重复：初始 72 个正式条件。冻结前依据 pilot 时长决定是否缩小矩阵；缩小时仍必须保留正向假设、无收益和可能退化的场景。

重复使用相同输入/到达日程以测时间波动；另设新 seeds 检查内容泛化，不把两者混为一谈。策略顺序按固定 seed 分 block 打乱，串行执行，避免共享 GPU 上并行跑多个条件。

若开发阶段已经发现时间变异系数很高，可在 freeze 前把所有比较组的重复数统一增加到 5；不能只重复不喜欢的测试结果。

### E4. 真实 trace block

使用现有 LMCache 真实轨迹作为外部代表性验证，保留完整 session、原始历史和工具 gap。初始预算：2 个 arrival 场景（burst、paced）×4 组×3 重复，共 24 条件，每条件先选 4 个完整 held-out sessions。

会话和数量在运行测试性能前冻结。Pilot 如果显示过重，可事先减少每条件 session 数，但不能裁剪其中的困难步骤或测试后替换失败会话。

若主 block 的 4096-token slot 无法容纳有代表性的完整会话：建立独立的大上下文 block，例如固定 P=2、总 context=65536、每 slot 32768，在确认设备能承载后使用。该 block 内重新在 trace development sessions 上选择 C∈{1,2}、规则和 K，所有策略配置一致。不能直接沿用 C=4，也不能跨 block 混合绝对性能比较。

Trace replay 使用记录中的完整历史，不证明新生成内容能驱动正确 agent 行为；生成 budget 相同也不保证正常 EOS 下实际输出一样长。记录并分析真实 token 差异与 runtime cache 行为，不宣称语义质量保持已经得到证明。

### E5. 流量窗口和 drain

- 任务 arrival 时间独立于 admission/dispatch；任务 TCT 从 arrival 开始。
- 保存计划 arrival 与实际投递 lag，区分 load generator 跟不上和模型服务排队。
- 有限 batch：吞吐量可用完整任务数除以完整 arrival-to-drain 窗口，并明确这不是稳定容量估计。
- 持续 arrival：分别报告测量窗口内完成数/窗口秒数、期末 backlog、停止 arrival 后的 drain 时长，以及整个 cohort 的最终结果。
- 超载时使用有限输入窗口和明确 timeout，不无限生成任务直到机器失去响应。所有剩余任务必须有终态/未完成标记。

## 9. 指标、失败与机制解释

### 9.1 主指标与护栏

| 类别 | 必报内容 |
| --- | --- |
| 完整任务 | offered、admitted、操作性 completed、质量检查 passed；平均/p50/p95/max TCT |
| 请求/工具 | ready→dispatch 等待、API 时间、可用的 prefill/decode 时间、工具等待 |
| 容量 | 实际 throughput、backlog、worker idle、任务 admission wait |
| 公平性 | 首步/continuation、单步/多步、短/长任务分别统计；matched-task slowdown；最大等待 |
| 内存 | GPU sampled VRAM、server CPU RSS、KV tokens/ratio；注明预分配容量和采样间隔 |
| 正确性 | 请求/任务失败、timeout、取消、未完成/跳过后续步骤及原因 |
| 工作量/质量 | prompt/settings hash、实际输出 tokens、完整文本、固定检查器及 paired quality changes |
| 开销 | 选择函数时间、其余 policy bookkeeping、client CPU、监控设置 |

默认 TCT 包含 admission、ready queue、模型请求和工具等待。请求 queue time 不包含 task admission，这两者必须分开记录。

Latency 若只统计成功任务，必须同时给失败率和未完成数量，不能因长任务 timeout 让 p95 看起来变好。Deadline/惩罚指标如使用，阈值须预注册，不能事后用任意惩罚数替换原始时间。

新版本流式记录 inputs/events 后，可以讨论 host memory；仅限制 K 而仍提前载入所有 prompts，不能宣称降低了这部分 CPU 内存。

### 9.2 机制激活报告

每个 run 自动产生：

1. continuation 排在首步后面的次数。
2. worker 可调度时真正存在竞争的次数。
3. 实际 overtake 数及其占竞争机会的比例。
4. aging/burst/RR 实际选择数；哪些选择与 FIFO 一致。
5. K 造成的等待人数、时长和 backlog；工具等待期间的空闲。

先用这些信息回答“策略改变了什么”，再解释性能。不得把 callback 顺序波动、弱 baseline 或 event label 当成机制收益。

### 9.3 内存解释

区分模型权重、GPU 计算缓冲、预分配 KV 容量、实际 KV token 占用、CPU prompt cache、runner 状态和磁盘产物。

KV token occupancy 包含 idle slot 缓存，不一定是活跃任务的专属状态。任务结束不会自动减少已分配 GPU VRAM；K 也不把任务绑定到专属 slot。只有测到真实回收/卸载行为，才能提出对应内存因果解释。

## 10. 缓存扩展与工具调用的边界

主 synthetic block 保持缓存复用关闭，先验证调度本身。真实 trace 按明确固定的 cache 配置运行，不能把两个 block 的差异都解释为调度。

若与 Chengjun 合作增加缓存实验：

- 使用真实累积、token 前缀匹配的输入，并确认实际命中，而不只看 task_id 相同。
- 相同服务器资源、相同缓存开关/容量/固定淘汰策略下比较 FIFO 与选定规则；再用独立 ON/OFF 对照分离缓存贡献。
- 保存每请求 cached tokens、实际 prefill tokens/time、slot 信息（若 runtime 暴露）、CPU restore/copy 开销。
- Backend similarity-based slot 选择与 client task priority 分开说明。不单独为新策略加 sticky slot 后仍声称只测 priority。
- 不能把 prompt tokenization、prefill、decode 混为一个“上下文解析时间”。

真正的 tool-calling 闭环不是本轮调度主实验的前置条件。可控工具等待已经能形成系统负载。若补充 calculator 等闭环正确性任务，单列功能验证和质量结果；需要结构化 tool-call 解析、执行及回填，不能把 sleep 标成真实 tool execution。

## 11. 批量入口、产物和执行预算

### 11.1 拟新增入口——名称示意，尚未实现

建议第二轮使用独立模块/config version，不覆盖 v1 的 generator 和结果。

```text
experiments/ready_v2/
    calibrate.py       # 系统/request/workload 容量校准
    build_manifest.py  # 任务池组合、内容和 arrival 划分
    probe.py           # mock + real 机制探针和 gates
    tune.py            # 只读 development manifests
    evaluate.py        # 必须读取 frozen selection；不运行调参
    analyze.py         # 指标、工作量、质量、激活、fairness 与图表
configs/ready_v2/
    system.json
    workload_pool.json
    development.json
    selection_spec.json
    evaluation.json
```

拟提供的命令/选项须区分 `--backend mock/qwen`、`--dry-run`、`--manifest`、`--frozen-selection`、`--out`、`--max-wall-seconds`。本文不表示上述 CLI 现在可执行。

Dry-run 输出矩阵、预计 run 数、最大请求数、预计 GPU 时长和存储需求。估时来自 pilot 的实际每条件耗时，而不是仅按配置数量猜测。

### 11.2 每阶段产物

```text
results/ready-v2-CAMPAIGN-ID/
    protocol.json / selection_spec.json
    environment.json / dependency_versions.json
    source-at-launch.tar.gz / source_hashes.json
    calibration/ / probes/ / mechanism_gate.json
    manifests/{development,evaluation}/
    development_runs/
    frozen_selection.json
    evaluation_schedule.json
    evaluation_runs/RUN-ID/
        inputs.jsonl / requests.jsonl / tasks.jsonl / events.jsonl
        telemetry.jsonl / server.log / run_status.json
    analysis/{per_run.csv,summary.csv,fairness.csv,activation.csv}
    validation.json / analysis.txt / figures/
    campaign_status.json / cleanup.json
```

保存 source commit（如有）以及实际工作树源码 hash。恢复执行只能在源码、配置、manifest、frozen selection hash 都一致时续跑未开始条件；失败 run 不覆盖、不静默重试。重试必须有新 run ID 并保留原失败。

### 11.3 预算与推进方式

1. 本地 mock 正确性和机制 gate 先完成。
2. AWS 先运行不超过 8 个真实小 probe/pilot 条件，验证成本和观测；不立即启动完整矩阵。
3. 校准后锁定开发矩阵预算，先筛选少量规则，再评估 K。避免一次全因子爆炸。
4. Development gates 通过、freeze 完成，再按冻结预算执行 synthetic；trace block 单独核算完整会话成本。
5. 初始矩阵为 synthetic 正式 72 条件，trace 正式 24 条件。最终数量在看到正式性能之前，依据 pilot 时长与资源预算确定并落盘。
6. 每阶段设置总 wall-time、每请求和每条件 timeout；持续保存 partial results。达到边界时写清状态并释放自己启动的进程，不能把未完成 campaign 标成完整成功。

只在隔离 loopback 端口启动本次模型实例，确认 GPU 无队友作业后执行，不改动团队已有模型文件或安装环境。结束后验证服务退出、GPU 释放，EC2 实例是否停止由团队统一决定。

## 12. 验收、解释与下一步决策

### 开发交付验收

- 原 FIFO 和已有回归测试保持通过；新增规则、生命周期和失败测试通过。
- 无保护、burst、aging、RR 和 K 的配置语义明确，能从事件重建决策。
- 实际改序、cap 阻塞和公平性反例在 development probes 中验证。
- 开发/测试划分、生成器版本、规则候选、选择目标、预算和分析口径都可追溯。

### 正式实验有效性验收

- 每组使用相同 offered tasks 和 arrival 日程，没有把 admission 当 arrival。
- 所有条件和重复有明确终态，所有失败/超时/质量变化保留。
- Frozen selection 的时间早于全部正式测试；源码/manifest/config hash 一致。
- CPU/GPU/KV 监控正常；缺测标记清楚，不能当作零内存。
- 机制统计与延迟变化一同报告；无收益/退化场景不能删除。

### 结果如何决定后续

- 如果机制未触发：这是 coverage/规则激活限制；在 development 修订，改版后用新的 held-out 内容验证。
- 如果机制触发但不更快：保留负面结论，分析是否受总算力、工具等待或公平性取舍限制，不继续扩大无依据的规则集合。
- 如果只改善平均值但损害尾延迟/长任务：不能无条件称为更优，依据预注册 guardrails 接受或拒绝。
- 如果出现稳定的质量保持收益：再用真实 trace 和不同到达模式验证外部有效性，并报告适用资源/负载范围。
- 如果要研究缓存或更换设备：建立新的 block 与开发校准，保持其中的公平资源对照；不能把其他机制/硬件带来的收益记在 ready-step priority 上。

最终需要回答的是“在哪些条件下值得采用这条策略”，而不是“必须让新策略赢过 FIFO”。

## 13. 相关参考与现有代码入口

- [现有策略、第一轮协议和结果](ready_step_policy.md)：理解已经实现/已经观察到的内容。
- [当前 ReadyStepScheduler](../scheduler/ready.py)、[原 FIFO](../scheduler/fifo.py)：新增规则前核对实际选择顺序和生命周期。
- [第一轮批量入口](../experiments/ready_campaign.py)、[分析入口](../experiments/analyze_ready.py)：保留为可复现 v1，不直接覆盖旧协议。
- [Trace 来源、revision 和处理说明](../data/README.md)：完整 session 划分、tokenizer/template 匹配的起点。
- [当前 runtime 缓存说明](../inference_setup/kv_cache_notes.md)：必须与实际 binary、flags、观测数据一起核对，不能仅凭文档推断缓存命中。
- [LMCache agent traces](https://github.com/LMCache/lmcache-agent-trace)：公开 agent workload/trace 的参考来源。
- [MLPerf Endpoints 测量说明](https://docs.mlcommons.org/endpoints-submission-docs/understand/what-is-mlperf-endpoints/)：参考负载、延迟/吞吐量取舍及结果披露思路；本项目不宣称符合其官方提交规范。
