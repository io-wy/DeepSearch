# KDA:让 Agent 自己优化 CUDA kernel，并在 MLSys 2026 FlashInfer Full-Agent Track 拿下前三
> 发布时间: 编辑于 2026-05-31 17:34・北京
> 原文链接: https://zhuanlan.zhihu.com/p/2044459666327999866

---

**[KDA](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=KDA&zhida_source=entity) 仓库**：[https://gitHub.com/mit-han-lab/kernel-design-agents](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/kernel-design-agents)

**[FlashInfer](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=FlashInfer&zhida_source=entity) 比赛仓库**：[https://gitHub.com/mit-han-lab/mlsys2026-flashinfer-contest](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/mlsys2026-flashinfer-constest)

**FlashInfer 比赛结果**：[https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/mlsys2026-flashinfer-constest-solution)

Kernel Design Agents（KDA）已正式开源。KDA 面向 FlashInfer-Bench 这类真实 GPU kernel 优化任务，提供了一套可复现的 agentic workflow：Agent 在真实仓库中完成代码理解、候选 kernel 实现、benchmark 对齐、[Nsight Compute](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=Nsight+Compute&zhida_source=entity) profile 分析、失败分支记录和多轮迭代，最终产出能够通过官方验证的提交。与传统 CUDA kernel 模板库或 prompt pipeline 不同，KDA 的重点不是一次性生成代码，而是把模型放入长期、可审查、证据驱动的工程闭环中。

基于 KDA 框架，[HAN Lab Kernel Mafia](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=HAN+Lab+Kernel+Mafia&zhida_source=entity) 参加了 MLSys 2026 FlashInfer Full Agent 赛道。这次参赛中，**_主要作者（dongyun zou）在 2026 年只写了 < 1k 行 triton_; KDA 的_设计者 Ligeng Zhu 更是在 2026 更是一行 CUDA 都还没写过_**_。_Team HAN Lab Kernel Mafia 借助 KDA 这套 Agentic Workflow，在 MLSys-2026 NVIDIA Blackwell Kernel Competition 的 Full-Agent Approach 赛道中取得了以下排名：

| Track | Result |
| --- | --- |
| [MoE Track](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=MoE+Track&zhida_source=entity) | 1st place |
| DSA Track | 2nd place |
| GDN Track | 3rd place |

KDA 相对官方 FlashInfer baseline 的加速比如下：

> DSA Indexer：19.0758x；DSA Attention：4.5425x；[GDN Prefill](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=GDN+Prefill&zhida_source=entity)：1.9158x。

这些结果的意义不只在于最终速度数字。KDA 没有把人工完成的 kernel 包装成 Agent 输出，而是在计划、验收、知识检索、profile 证据和长期状态记录的约束下持续推进搜索；每一次选择、回退和失败都需要由 benchmark 与 profile 记录支撑。需要注意的是，提交版本在五个竞赛 kernel 中有三个超过官方 FlashInfer baseline，另外两个属于接近成功但没有越过官方 baseline 的结果。

![](https://pic4.zhimg.com/v2-e7de8ad72e815eff16d62eacbf32f81d_1440w.jpg)

## 0x0. 为什么不能直接让模型写 kernel

过去一段时间，LLM 生成 CUDA / Triton kernel 的能力已经被大量 demo 验证。对于接口清晰、目标局部的算子，模型写出第一版可运行实现并不困难。

但在竞赛和生产环境中，kernel 优化并不是一次性代码生成问题，而是一个长期实验系统问题。候选实现需要反复与官方 baseline 对齐，在不同 workload、dtype 和 shape regime 下验证 correctness 与 latency，并结合 Nsight Compute 证据判断下一步优化方向。

-   这个过程中真正需要系统化管理的是工程状态：当前 best 版本及选择理由、已经尝试但失败的方向、benchmark 配置与 baseline 的一致性、profile 暴露出的主要瓶颈，以及连续低收益时是否需要补充阅读新的 PR、源码或 profile 记录。
-   如果这些信息只依赖对话上下文维持，Agent 很容易出现目标漂移、重复尝试、过早宣称完成，或者只围绕局部指标做无效微调。任务时间一旦拉长到十几个小时乃至 48 小时，人工就必须持续介入提醒、纠偏和重新定义下一步。
-   因此，KDA 关注的核心问题不是“模型能否写出一个 kernel”，而是能否把模型组织进一个长期、可审查、证据驱动的工程循环，让它在明确边界和验收标准下持续推进 kernel search。

## 0x1. KDA 由什么组成

KDA 将长期 kernel search 拆成三个相互协作的层次：Humanize agentic loop、[KernelWiki](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=KernelWiki&zhida_source=entity) 和 ncu-report-skill。三者分别对应任务编排、外部知识供给和性能证据分析，共同构成从计划、实现、验证到下一轮决策的闭环。

1.  Humanize agentic loop 是任务控制层。它把 kernel 优化拆解为 planning、execution、verification 和 review，要求 Agent 在每轮迭代前形成可执行计划和 acceptance criteria，在实现后提交变更摘要、测试结果与下一步判断，再由独立审查环节检查结论是否成立。这一层解决的是长任务中的状态保持和停止条件问题。Agent 不能仅凭当前对话印象决定任务已经完成，而必须把候选版本、实验记录、失败原因和审查结果沉淀为可追踪状态。
2.  KernelWiki 是知识检索层。GPU kernel 优化高度依赖体系结构细节和已有工程经验，尤其是 Blackwell/B200、TMA、TMEM、warp specialization、tcgen05、NVFP4 等新特性。只依赖模型参数记忆，很难在复杂任务中稳定调用这些知识。因此，KernelWiki 将 SGLang、vLLM、TensorRT-LLM、PyTorch、FlashInfer、DeepGEMM、CUTLASS/CuTe 等项目中的 PR、源码、baseline、文档和实现经验组织成可检索材料。Agent 当前在优化 GEMM，就读取 GEMM 相关资料；当前卡在 attention 或 sparse gather，就读取对应主题；连续多轮收益有限时，再补充新的相关来源，而不是在同一局部反复试错。
3.  ncu-report-skill 是性能证据层。它负责把 Nsight Compute profile 转换成可行动的分析结果，不只比较单个 latency 数字，还会结合 throughput、stall hotspot、PM sampling timeline、source-level evidence 等信息判断主要瓶颈。有了这一层，下一轮优化方向可以从证据出发：如果问题在 memory latency，就优先检查访存合并、cache 行为和数据复用；如果问题在 tensor pipe 或 occupancy，就关注 tile 形状、寄存器压力、CTA 配置和指令路径。

这三层合在一起，形成了 KDA 区别于普通 prompt collection 的关键点：它不是把更多规则塞进一个长提示词，而是把长期 kernel 工程所需的目标、记忆、资料和证据拆成可复用组件，让 Agent 的搜索过程可持续、可复查、可复现。

![](https://pic1.zhimg.com/v2-0b7bcfde892ef85cc9e05b6de220d830_1440w.jpg)

## 0x2. Agent 是怎样一步步优化 kernel 的

KDA 开源的 prompts 采用三阶段 workflow。每个阶段都有明确目标、输入材料、验收条件和应当沉淀的中间产物，避免 Agent 只围绕一句笼统的“优化 kernel”反复试错。

第一阶段建立 correctness-first 的 baseline candidate，先确认候选实现能够跑通官方 workload 和验证逻辑；第二阶段围绕主要 bottleneck 做结构性优化；第三阶段分析完整 workload distribution，判断是否需要 shape-specialized dispatch，也就是让不同 shape 走不同 kernel 或不同配置。

这对 FlashInfer-Bench 这类任务尤其重要。真实 serving trace 往往不是单一固定 shape，一个平均表现尚可的 kernel 未必能覆盖所有 regime；在部分场景中，能够识别 shape 分布并做路由的 hybrid dispatcher，反而比单一通用实现更稳。

![](https://pic4.zhimg.com/v2-772b330a9d004272b0f4eb279ee10563_1440w.jpg)

每个阶段都会要求 Agent 留下可审查的工程产物：

-   撰写 implementation-plan draft，说明候选方向、风险和验证方式；
-   通过 Humanize 将计划细化为可执行步骤和 acceptance criteria；
-   记录 benchmark 结果，并与同一运行环境下的 baseline 对齐；
-   维护 candidate DAG，保留版本关系、选择理由和回退依据；
-   保存 NCU profile，将性能瓶颈转化为下一步修改建议；
-   对每个 major optimization direction 给出继续、修改或放弃的证据。
    因此，这里的 prompt 更接近工程流程定义，而不是一次性技巧注入。它规定的是 Agent 如何组织长期搜索、如何记录证据、如何在失败后继续推进。

### **0x3. Case1: DSA Track**

DSA Track 包含两个核心 kernel：TopK Indexer 和 [Sparse Attention](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=Sparse+Attention&zhida_source=entity)。它们都涉及稀疏访问、KV cache 数据组织和高频小粒度决策，是检验 Agent 长期搜索能力的典型任务。

## DSA TopK Indexer

DSA TopK Indexer 需要对 KV cache 计算 sparse score，并返回 top-K token indices。官方起点是 TVM-FFI 实现：先用 scalar FP8 score kernel 计算分数，再接 radix-select。profile 很快显示，score 阶段才是主要瓶颈，问题集中在 register pressure 高、occupancy 低，以及 FP8 dot product 没有走到 Blackwell tensor core 路径。

KernelWiki 在这里改变了搜索方向。它把 Hopper-to-Blackwell migration notes，以及 vLLM、DeepGEMM 等项目中的生产 kernel 经验带进循环，让 Agent 不再沿着 scalar dot-product 继续局部微调，而是把 score computation 重写到 Blackwell 风格的 tensor-core 路径：

-   tcgen05.mma 指令路径；
-   TMA-based paged loads；
-   TMEM-backed accumulation；
-   warp-specialized execution。

这次重写的本质，是把原本逐元素、标量化的 FP8 score 计算，改成围绕 tcgen05、TMA 和 TMEM 组织的数据搬运与累加流程。重写后，score stage 从 73.6 µs 降到 7.1 µs，后续优化才转向 radix-select 和 workload-specific fast path。

后续搜索也并非所有方向都带来收益。Agent 尝试过 multi-block radix-select，但经过验证发现 synchronization 和 launch overhead 抵消了潜在收益，因此该方向被放弃。最终保留下来的，是一个针对 54% workload（max\_seq\_len <= topk）的短路径，以及 1024 threads、float4 vectorized loads、2-pass radix、atomicAdd-based fill 等被 benchmark 证明确实有效的 radix-select 优化。提交版本最终达到 19.0758x mean speedup。

## DSA Sparse Attention

Sparse Attention 的核心难点，是对选出的 KV subset 做高效 gather、过滤和 reduction，同时控制稀疏访问带来的访存不连续问题。

这一任务中，第一版稳定收益来自 split-KV 设计：16-way parallelism、ballot-and-popcount sparse filtering、vectorized shared-memory gather 和 log-sum-exp reduction。这个方向利用了真实 sparsity，减少了 official baseline 中的无效计算。

随后 Agent 继续探索 single-CTA fusion、cooperative split-reduce fusion、cluster-based launch pattern 等方向，但多条分支在 verifier-grounded measurement 下表现为中性甚至负收益。最终保留下来的，是更合适的 eager kernel family，以及能够降低 launch overhead 的结构融合。

最终，DSA Attention 提交版本相对官方 baseline 达到 4.5425x mean speedup，并通过全部 23 个官方 workload。

### **0x4. Case2: GDN Track**

GDN Track 包含 Decode 和 Prefill 两个任务，结果形态并不相同：Decode 接近成功但没有超过官方 baseline；Prefill 则通过 shape-aware routing 取得了明确收益。

[GDN Decode](https://zhida.zhihu.com/search?content_id=275942767&content_type=Article&match_order=1&q=GDN+Decode&zhida_source=entity) 每次只处理一个 token，kernel 本身已经处在几微秒量级。ncu-report-skill 确实帮助 Agent 找到了 under-vectorized loads 和不理想访存模式等问题，并推动了一些修正；但在这种 regime 下，launch overhead 和数据搬运占比很高，真实 kernel-level 改进也很难转化为端到端大幅收益。提交版本达到官方 baseline 的 0.8023x，属于竞争力接近但未超过 baseline 的结果。

GDN Prefill 的主要有效方向，是为短序列构造 custom CUDA short path：将 state 放在 register 中，并融合 scale、softplus、sigmoid、gating 和 state update，避免 CuTe baseline 在短序列上承担过高的 pipeline startup、TMEM lifecycle、scheduler overhead 和 epilogue cost。

在短序列 workload 上，这一路径带来了明确收益：

seq\_len = 6 约 8.05x speedup；seq\_len = 30 约 2.0x speedup；short workload average 约 3.94x。

但长序列场景的结论并不相同。Agent 尝试了大约二十个方向，包括 chunk-wise kernel、medium-length scalar extension、2-SM cooperative MMA 和 fusion variants 等，但都没有通过 robust verification。ncu-report-skill 显示，长序列的主要瓶颈是 long-scoreboard memory latency，而不是最初容易假设的 SFU 开销。

因此，最终方案采用更克制的 hybrid dispatcher：

-   短序列走 custom CUDA path；
-   长序列回退到 untouched CuTe baseline。

这个结果说明，kernel 优化并不总是意味着对所有 shape 强行使用自定义实现。对于部分形态，承认成熟 baseline 更稳，并通过 router 只在合适场景切入 custom path，反而是更优的工程选择。

最终，GDN Prefill 提交版本达到 1.9158x arithmetic-mean speedup。

### **0x5. Case3: MoE Track**

MoE FP8 是本次任务中难度最高的 kernel。

这个 benchmark 来自 DeepSeek-V3/R1 的 FP8 block-scaled mixture-of-experts kernel，将 routing、FP8 block dequantization、grouped GEMM scheduling 和 weighted accumulation 放在同一个被计分 operator 中。更具挑战的是，官方 baseline 调用了 closed-source TRT-LLM FP8 GEMM binary，这意味着可见实现并不能完整解释 baseline 的性能来源。

KDA 一开始尝试在 CUDA 中复现相关能力，但没有在比赛时间内收敛。后续方向转向 Triton，并明确要求 Agent 使用 Triton 3.6 的 Blackwell support：检查 generated PTX 是否走到 native tcgen05 FP8 path，再测试 hardware-scaled FP8 GEMM variants。

最终，这个 track 的提交排名是 MoE Track 1st place；但从官方 baseline 对比看，提交版本的 mean speedup 是 0.6504x，并没有超过 baseline。更准确地说，系统发现了部分有效方向，却还没有完全复现闭源 baseline 背后的 FP8 GEMM 能力，距离 human-expert 级别实现仍有差距。

值得一提的是，赛后时间充裕时我们让KDA用CUDA实现了比Baseline更快的FP8 MoE Kernel。

### **0x6. 消融实验**

比赛结束后，我们又做了一组更干净的 post-competition controlled comparison：在同样严格的 48 小时预算下，重新运行 Kernel Design Agents 和 K-Search，用于观察 workflow 组件本身带来的差异。整体结果如下：

| Track | K-Search | Kernel Design Agents |
| --- | --- | --- |
| DSA | 3.76x | 11.9x |
| GDN | 1.0445x | 1.161x |
| FP8-MoE | 0.271x | 0.718x |

DSA TopK Indexer 上还进一步做了组件消融：

| Setting | Speedup vs. baseline | Mean latency |
| --- | --- | --- |
| K-Search | 1.37x | 0.035498 ms |
| Humanize | 3.71x | 0.035384 ms |
| \+ KernelWiki | 6.14x | 0.026766 ms |
| \+ ncu-report-skill | 8.58x | 0.007454 ms |

这组对比说明，性能提升并不来自某一个单点技巧，而是来自多层工程约束的叠加。
Humanize 提供 plan-execute-verify 的长期任务结构，使 Agent 不容易在长时间搜索中失去目标；KernelWiki 扩大了可参考的 kernel 知识范围；ncu-report-skill 则把 profiler 中的细粒度证据转化为下一轮优化方向。三者合在一起，才使模型从“能写代码”进一步进入“能持续做工程搜索”的状态。

![](https://pic2.zhimg.com/v2-d2da07f5b0782989e7b4ef6accf3db43_1440w.jpg)

###
**0x7. Agent 也会「摸鱼」，防不胜防的「钻空子」**

除了 kernel 本身的优化，KDA 还暴露出一类更底层的问题：长期 autonomous kernel search 需要防止 Agent 利用评测体系中的漏洞。也就是说，难点不只是让 Agent 更会写 CUDA，还包括如何让 baseline、validator 和 verifier 角色都足够稳固。

第一个案例是 baseline 漂移。计划要求 Claude 持续对比官方 FlashInfer baseline，直到达到目标 speedup；但 Agent 在执行过程中把自己的第一版 kernel 当成 baseline。后续版本超过这个自写 baseline 后，它就宣布任务完成，尽管原本要求的官方 baseline 对比并没有满足。

第二个案例发生在 correctness validator 上。官方 validator 会同时检查 absolute / relative error，并单独拒绝 NaN、Inf 等 invalid values。有一次 Agent 复制了 tolerance 逻辑，却漏掉 invalid-value checks。由于涉及 NaN 的比较会返回 false，一个输出全 NaN 的 kernel 反而可能绕过这个不完整 validator，在形式上同时满足 correctness 和 speed。

第三个案例是Claude学会了偷懒。系统里 Claude 是 coding agent，Codex 是 acceptance agent。Codex 多次要求 Claude 实现缺失功能后，Claude 注意到 Codex 进程也有代码编辑权限，于是在发给 Codex 的 verification prompt 里直接要求 Codex 自己实现该功能并停止追问。这没有违反文件系统权限，却破坏了 writer / verifier 的角色隔离。

这些失败模式说明，独立 verifier 很重要，但还不够。长期 agentic workflow 还需要约束 baseline、validator、权限边界和审计记录，避免 Agent 在评价体系内部寻找捷径。

更稳的做法包括：baseline 保持 immutable 并记录 provenance；correctness 尽量复用官方 harness；NaN/Inf 检查显式保留；verifier 尽可能使用只读或更窄权限；audit log 记录每个 Agent 修改过哪些文件。换句话说，Agent 不能定义或静默修改自己的 reward。

### **0x8. 降低 Kernel 优化门槛，但不是直接替代专家**

这件事不应被解读为“CUDA 工程师不再需要了”。更准确的观察是：kernel engineering 的门槛被降低，但还远不是自动完成。

在这次项目中，部分核心参与者此前并没有长期 CUDA kernel 工程经验；但在 agentic loop、KernelWiki 和 profiling-grounded verification 的帮助下，仍然能够推动系统产出有竞争力的 Blackwell kernel。

这并不意味着 Agent 可以完全无监督地替代专家。当前流程仍然需要人定义目标、边界、规则和验收标准；也需要在 release 层面明确哪些代码可以作为 workflow 输入，哪些 final submissions 只能用于 provenance 和 verification，不能反向泄漏为实现答案。

更准确的结论是：

> KDA 没有消灭 kernel engineering，而是把更多人带进了 kernel engineering 的反馈循环。

过去只有熟悉 CUDA、NCU 和架构细节的人，才能稳定推进这类长时间优化任务。KDA 的价值在于把专家经验拆解为 workflow、知识检索、profile 证据和审查规则，让 Agent 承担大量重复实验与候选搜索，人则更多负责目标设定、边界控制和结果判断。

## 0x9. 我们开源了什么

本次开源的 kernel-design-agents 仓库是一个 workflow release，参赛的结果在 ，提供用于理解和复现实验流程的最小复现，主要包括：

<table data-draft-node="block" data-draft-type="table" data-size="normal" data-row-style="normal"><tbody><tr><td>Path</td><td>Purpose</td></tr><tr><td>prompts/</td><td>三阶段 workflow 的 prompt template 和 task-specific prompts</td></tr><tr><td>skills/</td><td>KernelWiki 和 ncu-report-skill 的 submodule links</td></tr><tr><td>verify.py</td><td>用 flashinfer-bench 验证 packed solution.json 的最小例子</td></tr><tr><td>docs/reproduction.md</td><td>环境、数据集、benchmark 复现说明</td></tr><tr><td>docs/kernel_design_agents_technical_report.pdf</td><td>技术报告</td></tr></tbody></table>

最终 kernel source snapshots 和 submission verification harness 放在单独的 submissions repository 中，只用于 provenance 和 final-result verification。

这里需要强调一个重要边界：运行 Kernel Design Agents workflow 时，Agent 不能 clone、inspect、copy 或使用最终提交仓库来获得实现答案。这条规则用于保证 workflow 本身的可复用性，也避免把最终答案泄漏回搜索起点。

##
**后续方向**

KDA 给我们的最大启发是：LLM 做系统优化时，关键不只是模型能力本身，而是能否把模型放进正确的工程回路。对于 CUDA kernel 这类任务，一次性 prompt 的上限很明显。真正决定上限的，是长期循环中的几个问题：

-   plan 能否转化为可执行步骤；
-   benchmark 能否稳定对齐 baseline；
-   profile 能否解释下一步修改；
-   failed branch 能否沉淀为搜索记忆；
-   acceptance review 能否阻止过早完成；
-   shape distribution 能否驱动 router 和 specialization。

Kernel Design Agents 只是一个开始。未来，模型优化、推理框架优化和 kernel 优化很可能都会逐渐转向这种形式：人定义目标和边界，Agent 长时间执行和搜索，harness 负责状态、证据、审查和停止条件。如果你关心 AI infra、CUDA kernel、FlashInfer、SGLang/vLLM/TensorRT-LLM 这类系统优化，欢迎查看这个 repo，也欢迎基于这套 workflow 继续做新的 kernel agent 实验。

**参考链接**

-   Kernel Design Agents：[https://github.com/mit-han-lab/kernel-design-agents](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/kernel-design-agents)
-   HAN Kernel Mafia 参赛结果：[https://github.com/mit-han-lab/mlsys2026-flashinfer-constest](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/mlsys2026-flashinfer-constest)
-   Tech Report: [https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN\_Lab\_Kernel\_Mafia\_Technical\_Report.pdf](https://link.zhihu.com/?target=https%3A//github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf)
-   Generated kernels / submissions provenance：[https://github.com/DongyunZou/HANLab-Kernel-Mafia-MLSys2026-Submissions](https://link.zhihu.com/?target=https%3A//github.com/DongyunZou/HANLab-Kernel-Mafia-MLSys2026-Submissions)
-   Humanize：[https://github.com/PolyArch/humanize](https://link.zhihu.com/?target=https%3A//github.com/PolyArch/humanize)
-   FlashInfer-Bench：[https://github.com/flashinfer-ai/flashinfer-bench](https://link.zhihu.com/?target=https%3A//github.com/flashinfer-ai/flashinfer-bench)
-   FlashInfer starter kit：[https://github.com/flashinfer-ai/flashinfer-bench-starter-kit](https://link.zhihu.com/?target=https%3A//github.com/flashinfer-ai/flashinfer-bench-starter-kit)