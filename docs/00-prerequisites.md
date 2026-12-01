# 第 0 章 预备知识：从“文字接龙”到 GPU 服务

> **本章目标**：把读懂后面十章所需的背景补齐。你不需要会推导 Transformer，也不需要写过 CUDA；只要会一点 Python、知道“向量是一串数字”，就能跟上。
>
> **先修要求**：变量、函数、循环；高中数学的概率与向量概念（忘了也没关系，本章会重新解释）。
>
> **阅读建议**：这一章不是“可跳过的引言”。后面的 KV Cache、PagedAttention、TTFT 等概念都建立在这里的直觉上。第一遍读不懂公式没关系，先记住类比和结论。
>
> **一句话概括**：LLM 是高级“文字接龙”；token 是它眼中的字；注意力是 token 之间的信息交换；GPU 是做矩阵运算的工厂。

---

## 0.1 大语言模型到底在做什么

### 0.1.1 一句话：高级“文字接龙”

给定前文，模型预测**下一个 token** 的概率分布。例如输入：

```text
今天天气真
```

模型可能输出：

| 候选下一个 token | 概率 |
|---|---|
| 好 | 0.62 |
| 不错 | 0.18 |
| 冷 | 0.09 |
| 热 | 0.06 |
| 其他 | 0.05 |

这些概率加起来等于 1。模型根据概率随机选一个（也可以用“贪心”选概率最大的），把选中的 token 接到句子后面，再预测下一个：

```text
今天天气真 → 好 → ， → 适合 → 出去 → 走走 → 。
```

这就是 **自回归生成（autoregressive generation）**：

- “自回归”的意思是：用自己刚才的输出，作为下一步的输入；
- 一次只前进一步；
- 输出长度事先不知道，直到模型生成“结束符”或达到最大长度。

> **零基础提示**：不要把模型想成“数据库查询”。它不是在记忆里找一句现成的话，而是在每一步计算“下一个 token 应该是什么”的概率。数十亿个参数共同决定了这个概率。

### 0.1.2 训练与推理：同一个学生，备考 vs 考场

训练和推理用的是**同一个模型**，但目标不同。训练用大量数据反复做前向计算（forward pass：把输入喂进去，一层层算到输出），拿预测和标准答案比对得到损失，再通过反向传播和梯度下降更新参数；推理则把参数冻结，只做前向计算，用固定的模型回答请求。这两个阶段的关系，可以用**同一个学生：备考 vs 考场作答**来理解（进考场后就是“考生”；表 0-1）。

| 真实概念 | 类比 |
|---|---|
| 同一个模型 | 同一个学生 |
| 训练：在数据上反复做前向计算，拿预测和标准答案比对 | 大量刷题、对答案、改错 |
| 损失函数（loss）：衡量预测离标准答案有多远 | 对答案打出的分数 |
| 反向传播算出每个参数该怎么改，再由梯度下降更新参数 | 按错题修正脑内的知识 |
| 推理：参数冻结，只做前向计算，不再更新 | 走进考场，知识固定，只管作答 |
| 训练一次可能花费数百万美元、数周时间 | 备考几个月、代价高昂 |
| 推理关心的延迟、质量、吞吐和成本 | 答得快、答得对、同时应付多少份卷子 |

*表 0-1　训练与推理：概念与类比对照*

这个类比最关键的一点是：**学习和作答用的是同一个大脑；训练改变的是大脑里的“知识”（对应参数）；走进考场后，这些知识就固定下来。** 对应到模型：训练和推理共用同一套网络结构（层数、注意力头数等都不变）和同一套前向计算；训练更新参数，推理冻结参数。区别只有两处：

1. 训练在算出预测之后，还要算损失、做反向传播、更新参数；
2. 推理把这几步全部关掉，参数冻结，只保留前向计算。

> **零基础提示**：推理用的是和训练完全相同的模型：同一个 7B 模型，权重完全一样；推理时参数只是被冻住不再改动，模型不再学习。

**本讲义的重点始终是推理。** 训练代价高昂，关心的是“模型准不准”；推理则要每天每秒服务大量用户，关心的是“**快不快、贵不贵、稳不稳**”。两者的优化目标不同，所以同一个模型需要专门的“推理引擎”：同一个模型在高频、海量、参数固定的场景下，优化目标和训练完全不同。

这个类比也有边界：学生备考是**有意识**地理解错题；模型训练只是按梯度机械地调整数字。类比用来理解“参数什么时候变、什么时候不变”很有效。

如果更喜欢工程味的说法，可以把训练想成**灌制唱片母带**（反复录音、混音、剪辑，一旦定版就很难再改），把推理想成**批量压盘播放**（母带固定，播放千万次也不会改变母带本身）——它对“参数固定、反复复用”的刻画非常准，只是不如学生备考直观。

这个类比只用于建立训练与推理的直觉。从第 1 章起，我们会直接用 token、KV Cache、prefill/decode、调度等技术术语展开，不再沿用考场设定。

### 0.1.3 为什么“一次只生成一个 token”会慢

假设模型生成 500 个 token，就要把模型跑 500 次。每次都要：

1. 读取模型权重（几 GB 到几百 GB）；
2. 读取之前所有 token 的中间结果（KV Cache）；
3. 做矩阵乘法；
4. 算出下一个 token 的概率。

如果每次都要重新读一遍全部权重，代价会非常高。后面章节的 continuous batching、KV Cache、PagedAttention、RadixAttention，都是为了把这几步做得更高效。

---

## 0.2 Token：模型眼中的“字”

### 0.2.1 模型不直接看汉字或字母

模型看到的是一串整数 ID。把文本变成 ID 的过程叫 **tokenization（分词）**，负责这件事的程序叫 **tokenizer**。

例如（不同 tokenizer 结果可能不同）：

```text
"unbelievable"  →  ["un", "believ", "able"]  →  [359, 8721, 501]
"我喜欢吃苹果"   →  ["我", "喜欢", "吃", "苹果"] →  [1234, 5678, 90, 4321]
```

**token 不等于字，也不等于词**。它更像“模型词表里的最小积木”：

- 常见词可能是一个 token；
- 生僻词可能被拆成几个 token；
- 一个汉字可能是一个 token，也可能和旁边的字合并；
- 英文一个 token 大约对应 0.5～1 个单词；
- 中文一个 token 大约对应 1～2 个汉字（因 tokenizer 而异）。

### 0.2.2 为什么 token 重要

| 事情 | 为什么和 token 有关 |
|---|---|
| 计费 | API 通常按输入 token + 输出 token 收费 |
| 上下文长度 | “8K 上下文”指 8192 个 token，不是 8192 个字 |
| 显存 | KV Cache 按 token 数增长 |
| 延迟 | prefill 处理 prompt token，decode 每步生成 1 个 token |
| 吞吐 | 通常用 token/s 衡量 |

> **小练习**：一段 1000 字的中文，大约是多少 token？  
> 粗略估计：1000～2000 个 token。具体要用对应模型的 tokenizer 计算。不要用“字数”直接当 token 数。

### 0.2.3 词表与 logits

模型最后一层会为词表中的**每一个 token** 打一个分数，叫 **logit**。词表可能有 5 万～20 万个 token，所以 logits 是一个很长的向量。

然后经过 **softmax**，把分数变成概率：

```text
logits:  [2.0, 1.0, 0.1, ...]
           ↓ softmax
概率:    [0.66, 0.24, 0.10, ...]   总和 = 1（含省略项）
```

采样就是按这些概率选一个 token。温度、top-p 等参数，都是在改变这个概率分布的形状。

---

## 0.3 Transformer 的最小直觉

> 这一节不要求你推导公式。你只需要知道：**模型由很多层组成，每层都在更新每个 token 的向量；注意力让 token 之间交换信息；K 和 V 可以被缓存。**

### 0.3.1 神经网络：一大串“矩阵乘法 + 非线性”

把神经网络想成一个巨大的函数：

```text
输入 token ID → 查表得到向量 → 一层层变换 → 输出每个 token 的分数
```

- **参数（weights）**：函数里可学习的数字，训练时调整；
- **向量（vector）**：一串数字，例如 `[0.2, -1.3, 0.7, ...]`；
- **矩阵乘法**：把向量按规则混合，是 GPU 最擅长的运算；
- **层（layer）**：一组矩阵乘法 + 激活函数，重复几十次。

一个 7B 模型有约 70 亿个参数；“7B”就是 7 billion。参数越多，模型通常越聪明，但推理也越贵。

### 0.3.2 词向量：把词变成一串数字

模型先把每个 token 变成一个向量，叫 **embedding**。你可以把它想成“这个词的特征表”：

```text
"猫"   → [0.8, -0.2, 0.1, ...]
"狗"   → [0.7, -0.1, 0.2, ...]
"汽车" → [-0.5, 0.9, -0.3, ...]
```

向量之间的“距离”可以表示语义相似度。模型通过多层变换，让这些向量逐渐带上上下文信息。

### 0.3.3 注意力：答题时回看前文

注意力机制要解决的问题是：

> 当前这个 token，应该从前面哪些 token 那里获取信息？获取多少？

它用三个向量来描述每个 token：

| 名称 | 含义 | 回看前文类比 |
|---|---|---|
| **Query（Q）** | 我想找什么信息 | 这一步带着的问题 |
| **Key（K）** | 我能提供什么标签 | 前文每个词/句的标签 |
| **Value（V）** | 我实际能提供的内容 | 前文的具体内容 |

计算过程可以粗略理解为：考生带着当前这一步的问题（Q），去和前文每个词句的标签（K）比对，按匹配度取用它们的内容（V）。具体是：

1. 当前 token 的 Q 和每个历史 token 的 K 做点积，得到“匹配分数”；
2. 分数经过 softmax，变成“注意力权重”；
3. 用权重对所有历史 token 的 V 加权求和；
4. 得到当前 token 的新向量。

公式长这样，但第一遍不用记：

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

| 符号 | 读法 | 直观含义 |
|---|---|---|
| $QK^T$ | Q 乘 K 的转置 | 每个 query 和每个 key 的相似度 |
| $\sqrt{d}$ | 根号 d | 防止数值太大，让 softmax 更稳定 |
| softmax | — | 把分数变成总和为 1 的权重 |
| 乘 $V$ | — | 按权重把资料汇总起来 |

> **零基础提示**：你不需要会手算注意力。只要记住：**Q 是“我要找什么”，K 是“我有什么标签”，V 是“我有什么内容”**。后面讲 KV Cache 时，K 和 V 会被存起来复用。

### 0.3.4 因果掩码：不能偷看答案

生成是逐 token 的。预测第 3 个 token 时，模型只能看第 1、2 个 token，不能看第 4 个及以后（因为那些还不存在）。

实现上用一个 **causal mask（因果掩码）**：把“未来位置”的注意力分数设为 $-\infty$，softmax 后权重为 0。

```text
       看得到吗？
token1  ✓
token2  ✓ ✓
token3  ✓ ✓ ✓
token4  ✓ ✓ ✓ ✓
```

这也是为什么生成必须从左到右、一个接一个。

### 0.3.5 多头注意力与 MLP

- **多头注意力（multi-head attention）**：同时用多组 Q/K/V，从不同角度回看前文，像同时从几个不同角度翻同一份笔记；
- **MLP（前馈网络）**：对每个 token 的向量单独做变换，增加非线性；
- **残差连接 + LayerNorm**：让深层网络更容易训练，暂时理解成“给信息留一条捷径”；
- **层数**：7B 模型通常有 28～32 层，70B 模型有 80 层左右。

### 0.3.6 为什么会有 KV Cache

注意力的关键观察：

- 生成第 $t$ 个 token 时，需要前面所有 token 的 K 和 V；
- 前面 token 的 K、V 一旦算出来，**不会因为后面生成新 token 而改变**；
- 所以可以把它们存起来，下次直接读，不用重算。

这就是 **KV Cache**。如果不缓存，生成第 $t$ 个 token 时要把前面 $t-1$ 个 token 的 K/V 全部重算一遍，生成 $T$ 个 token 的 K/V 投影总工作量是 $O(T^2)$；缓存之后，历史 K/V 只算一次，每步只算新 token 的 K/V，K/V 投影总工作量降到 $O(T)$。代价是这些 K/V 要占显存。（注意力本身仍要对历史 KV 做加权，和 $T^2$ 相关；这里说的是省掉重复的 K/V 投影。）

> 类比：做一份很长的卷子时，你不需要每写一题就从头重读一遍题干。KV Cache 就是你给前文每个 token 记在草稿纸上的“逐字笔记”，每个 token 的 K/V 原样保存。但草稿纸要占桌面，卷子越长，占得越多。

---

## 0.4 GPU、显存与“两个瓶颈”

### 0.4.1 CPU 与 GPU 的分工

| | CPU | GPU |
|---|---|---|
| 核心数 | 少（几十个） | 多（成千上万个） |
| 单核能力 | 强，适合复杂逻辑 | 弱，适合简单并行运算 |
| 擅长 | 分支、控制、串行任务 | 矩阵乘法、向量运算 |
| 在推理中的角色 | 请求处理、调度、tokenize | 模型前向、注意力、采样 |

模型前向本质上是大规模矩阵乘法，所以主要跑在 GPU 上。CPU 负责“把请求准备好、把结果发回去”。

### 0.4.2 显存里放了什么

GPU 的显存（HBM）主要放四类东西（图 0-1）：

<figure class="diagram-figure">
<svg viewBox="0 0 820 300" role="img" aria-labelledby="fig-0-1-title fig-0-1-desc">
<title id="fig-0-1-title">GPU 显存的四类占用</title>
<desc id="fig-0-1-desc">GPU 显存由模型权重、KV Cache、激活值与 workspace、CUDA 上下文和碎片四类占用共享。</desc>
<rect x="40" y="30" width="740" height="235" rx="14" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.5"/>
<text x="42" y="22" fill="var(--dg-muted)" font-size="12.5" text-anchor="start" font-weight="600">GPU HBM（显存）</text>
<rect x="58" y="58" width="704" height="42" rx="8" fill="var(--dg-blue-soft)" stroke="var(--dg-blue)" stroke-width="1.25"/>
<circle cx="84" cy="79" r="11" fill="var(--dg-blue)"/>
<text x="84" y="83.5" fill="var(--md-default-bg-color)" font-size="11.5" text-anchor="middle" font-weight="700">1</text>
<text x="104" y="84" fill="var(--dg-fg)" font-size="15" text-anchor="start" font-weight="600">模型权重（Weights）</text>
<text x="360" y="83.5" fill="var(--dg-muted)" font-size="13" text-anchor="start">固定开销，几 GB 到几百 GB</text>
<text x="748" y="83.5" fill="var(--dg-blue)" font-size="13" text-anchor="end" font-weight="600">固定</text>
<rect x="58" y="108" width="704" height="42" rx="8" fill="var(--dg-green-soft)" stroke="var(--dg-green)" stroke-width="1.25"/>
<circle cx="84" cy="129" r="11" fill="var(--dg-green)"/>
<text x="84" y="133.5" fill="var(--md-default-bg-color)" font-size="11.5" text-anchor="middle" font-weight="700">2</text>
<text x="104" y="134" fill="var(--dg-fg)" font-size="15" text-anchor="start" font-weight="600">KV Cache</text>
<text x="360" y="133.5" fill="var(--dg-muted)" font-size="13" text-anchor="start">随上下文增长，推理引擎的核心资源</text>
<text x="748" y="133.5" fill="var(--dg-green)" font-size="13" text-anchor="end" font-weight="600">动态</text>
<rect x="58" y="158" width="704" height="42" rx="8" fill="var(--dg-amber-soft)" stroke="var(--dg-amber)" stroke-width="1.25"/>
<circle cx="84" cy="179" r="11" fill="var(--dg-amber)"/>
<text x="84" y="183.5" fill="var(--md-default-bg-color)" font-size="11.5" text-anchor="middle" font-weight="700">3</text>
<text x="104" y="184" fill="var(--dg-fg)" font-size="15" text-anchor="start" font-weight="600">激活值 / workspace</text>
<text x="360" y="183.5" fill="var(--dg-muted)" font-size="13" text-anchor="start">前向计算时临时产生</text>
<text x="748" y="183.5" fill="var(--dg-amber)" font-size="13" text-anchor="end" font-weight="600">临时</text>
<rect x="58" y="208" width="704" height="42" rx="8" fill="var(--dg-violet-soft)" stroke="var(--dg-violet)" stroke-width="1.25"/>
<circle cx="84" cy="229" r="11" fill="var(--dg-violet)"/>
<text x="84" y="233.5" fill="var(--md-default-bg-color)" font-size="11.5" text-anchor="middle" font-weight="700">4</text>
<text x="104" y="234" fill="var(--dg-fg)" font-size="15" text-anchor="start" font-weight="600">CUDA 上下文、通信缓冲、碎片</text>
<text x="360" y="233.5" fill="var(--dg-muted)" font-size="13" text-anchor="start">容易被忽略的常驻开销</text>
<text x="748" y="233.5" fill="var(--dg-violet)" font-size="13" text-anchor="end" font-weight="600">常驻</text>
<text x="410" y="290" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">示意：四类占用共享同一块显存；实际比例随模型、上下文和负载变化。</text>
</svg>
</figure>

*图 0-1　GPU 显存的四类占用*

如果显存不够，服务就启动不了，或者运行中 OOM（Out Of Memory）。这四类占用就是第 1 章“显存账本”的雏形。

### 0.4.3 算力与带宽：两个不同的上限

- **算力（FLOPS）**：GPU 每秒能做多少次浮点运算，像“有多少工人”；
- **显存带宽（GB/s）**：GPU 每秒能从显存读多少数据，像“仓库门有多宽”。

一个任务可能受算力限制，也可能受带宽限制：

| 阶段 | 主要瓶颈 | 类比 |
|---|---|---|
| Prefill（读 prompt） | 算力 | 很多工人同时处理一大堆材料 |
| Decode（逐 token 生成） | 显存带宽 | 工人很强，但每次只能从窄门搬一点材料 |

换成考场说法：prefill 像通读整张卷子，脑子算不过来；decode 像一边写一边反复翻草稿纸，翻找速度跟不上。但真要算 GPU 的账，上面的“工厂”模型更准——考场类比只负责直觉。

这就是为什么：

- prefill 阶段 GPU 利用率高；
- decode 阶段 GPU 利用率低，常常在“等显存”；
- 增大 batch 可以摊薄权重读取，提高吞吐，但会增加延迟。

### 0.4.4 常用单位

| 单位 | 含义 | 典型使用场景 |
|---|---|---|
| 1 KB（SI） | 1000 字节 | 厂商标称、网络带宽 |
| 1 KiB | 1024 字节 | 操作系统、`nvidia-smi`、引擎日志 |
| 1 MB / 1 MiB | 1000 KB / 1024 KiB | 约一百万字节 |
| 1 GB / 1 GiB | 1000 MB / 1024 MiB | 约十亿字节 |

`KB` 在口语里常被用来指 1024 字节，但严格写法是 `KiB`。本讲义为了直观，GB/GiB 不逐字区分；做显存账本时要注意：模型权重的“14 GB”是十进制，而 `nvidia-smi` 显示的 MiB 是二进制，直接相减会有约 7% 的偏差。

---

## 0.5 推理服务的四个基本量

### 0.5.1 延迟、吞吐、并发、成本

用考场类比：

| 指标 | 考场类比 | 技术含义 |
|---|---|---|
| **延迟（latency）** | 一份卷子从发下到交卷的时间（第一个字等多久单算） | 一个请求从发出到完成要等多久 |
| **吞吐（throughput）** | 每小时能处理多少份卷子 | 单位时间处理多少 token/请求 |
| **并发（concurrency）** | 同时有多少份卷子在答 | 系统里同时有多少请求 |
| **成本（cost）** | 每份卷子的纸张、场地和人工 | 每百万 token 的 GPU 费用 |

这四个量互相牵制：

- 同时摊开很多份卷子（高并发）→ 吞吐高，但每份等得久（延迟高）；
- 只答一份（低并发）→ 延迟低，但吞吐低、成本高；
- 所以推理引擎的核心工作之一，是**在吞吐和延迟之间找平衡**。

### 0.5.2 Little 定律：并发、吞吐、延迟的关系

对稳定系统：

$$
\text{并发} = \text{到达率} \times \text{平均延迟}
$$

例：每秒到达 10 个请求，每个请求平均耗时 2 秒，那么系统里平均有：

$$
10 \times 2 = 20 \text{ 个请求在飞}
$$

如果 GPU 只能高效服务 8 个请求，队列就会越来越长，延迟继续上升。这就是为什么容量规划不能只看“单请求多快”。

### 0.5.3 平均值会骗人：P50 与 P99

假设 100 个请求里，99 个耗时 100 ms，1 个耗时 10s：

```text
99 个请求：100ms
 1 个请求：10,000ms
```

- **平均值**：$(99 \times 100 + 10000) / 100 = 199$ ms，被那个慢请求拉高了；
- **P50（中位数）**：100 ms，代表“典型体验”；
- **P99**：表示“99% 的请求不超过这个值”。按最近秩计算，P99 仍然是 100 ms；那个 10s 的请求属于最慢的 1%，要看 **P99.9** 或**最大值**才能看到它。

所以：

> **P99 不是“最慢请求”，也不是“最慢 1% 的平均值”，而是一个分位阈值。**

生产系统通常同时看 P50 和 P99：P50 看常规体验，P99 看尾延迟的边界；如果极端尾部很重要，再加 P99.9 和最大值。不同压测工具对分位数的插值算法可能略有差异，报告时要说明口径。

### 0.5.4 SLO：服务目标

**SLO（Service Level Objective）** 是对服务的量化承诺。例如（TTFT 是首个 token 的延迟，TPOT 是后续每个 token 的延迟，下一节会展开）：

```text
TTFT P99 < 1 秒
TPOT P99 < 100 毫秒
错误率 < 0.1%
```

后面会学到 **goodput**：不是“总共处理了多少”，而是“有多少请求真正满足了 SLO”。

---

## 0.6 一次请求的端到端旅程（先看地图）

一次请求从进入到流式返回的完整链路如图 0-2 所示。

<figure class="diagram-figure">
<svg viewBox="0 0 820 230" role="img" aria-labelledby="fig-0-2-title fig-0-2-desc">
<title id="fig-0-2-title">一次请求的端到端旅程</title>
<desc id="fig-0-2-desc">请求依次经过 HTTP、Tokenizer、Prefill、Decode 循环、Detokenizer，最后流式返回。</desc>
<rect x="30" y="20" width="108" height="32" rx="16" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="84" y="41" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">用户输入</text>
<path d="M 84 52 L 84 88" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 84 88 L 80.5 80.0 L 87.5 80.0 Z" fill="var(--dg-line)"/>
<rect x="24" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-blue)" stroke-width="1.4"/>
<text x="84.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">HTTP / API</text>
<text x="84.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">接收请求</text>
<text x="84.0" y="181" fill="var(--dg-blue)" font-size="13" text-anchor="middle" font-weight="600">CPU</text>
<rect x="155" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-blue)" stroke-width="1.4"/>
<text x="215.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">Tokenizer</text>
<text x="215.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">文本 → token</text>
<text x="215.0" y="181" fill="var(--dg-blue)" font-size="13" text-anchor="middle" font-weight="600">CPU</text>
<path d="M 145 123 L 153 123" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 153 123 L 146.0 126.0 L 146.0 120.0 Z" fill="var(--dg-line)"/>
<rect x="286" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-green)" stroke-width="1.4"/>
<text x="346.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">Prefill</text>
<text x="346.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">并行处理 prompt</text>
<text x="346.0" y="181" fill="var(--dg-green)" font-size="13" text-anchor="middle" font-weight="600">GPU</text>
<path d="M 276 123 L 284 123" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 284 123 L 277.0 126.0 L 277.0 120.0 Z" fill="var(--dg-line)"/>
<rect x="417" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-green)" stroke-width="1.4"/>
<text x="477.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">Decode 循环</text>
<text x="477.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">逐 token 生成</text>
<text x="477.0" y="181" fill="var(--dg-green)" font-size="13" text-anchor="middle" font-weight="600">GPU（多步）</text>
<path d="M 407 123 L 415 123" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 415 123 L 408.0 126.0 L 408.0 120.0 Z" fill="var(--dg-line)"/>
<rect x="548" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-blue)" stroke-width="1.4"/>
<text x="608.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">Detokenizer</text>
<text x="608.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">token → 文本</text>
<text x="608.0" y="181" fill="var(--dg-blue)" font-size="13" text-anchor="middle" font-weight="600">CPU</text>
<path d="M 538 123 L 546 123" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 546 123 L 539.0 126.0 L 539.0 120.0 Z" fill="var(--dg-line)"/>
<rect x="679" y="88" width="120" height="70" rx="9" fill="var(--dg-box)" stroke="var(--dg-amber)" stroke-width="1.4"/>
<text x="739.0" y="114" fill="var(--dg-fg)" font-size="14" text-anchor="middle" font-weight="600">流式返回</text>
<text x="739.0" y="134" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">SSE 流</text>
<text x="739.0" y="181" fill="var(--dg-amber)" font-size="13" text-anchor="middle" font-weight="600">网络</text>
<path d="M 669 123 L 677 123" fill="none" stroke="var(--dg-line)" stroke-width="1.5"/>
<path d="M 677 123 L 670.0 126.0 L 670.0 120.0 Z" fill="var(--dg-line)"/>
</svg>
</figure>

*图 0-2　一次请求的端到端旅程*

| 阶段 | 做什么 | 主要硬件 | 用户感知 |
|---|---|---|---|
| HTTP | 接收请求、鉴权、解析参数 | CPU | 几乎无感 |
| Tokenize | 文本 → token ID | CPU | 很短 |
| Prefill | 一次处理整个 prompt，产出第一个 token | GPU | **TTFT**（首个 token 延迟） |
| Decode | 逐 token 生成，直到停止 | GPU | **TPOT/ITL**（每 token 延迟） |
| Detokenize | token ID → 文本，流式输出 | CPU | 字逐渐出现 |
| 网络 | SSE/JSON 返回 | 网络 | 受带宽/延迟影响 |

> **类比**：接卷（HTTP）→ 通读题干并做笔记（prefill）→ 逐字作答（decode）→ 誊写员整理答案、交卷（detokenize）。第一个字等得久，后面越写越快，因为考生已经进入状态。

---

## 0.7 本讲义的地图

全书的结构如图 0-3 所示。

<figure class="diagram-figure">
<svg viewBox="0 0 820 300" role="img" aria-labelledby="fig-0-3-title fig-0-3-desc">
<title id="fig-0-3-title">本讲义的结构地图</title>
<desc id="fig-0-3-desc">全书分为开始之前、基础、两个引擎、对比与实践、深入与选型五个部分。</desc>
<rect x="25" y="26" width="130" height="38" rx="9" fill="var(--dg-violet-soft)" stroke="var(--dg-violet)" stroke-width="1.25"/>
<text x="90.0" y="50" fill="var(--dg-violet)" font-size="13" text-anchor="middle" font-weight="600">开始之前</text>
<rect x="25" y="80" width="130" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="90.0" y="97" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 0 章</text>
<text x="90.0" y="113" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">预备知识</text>
<rect x="173" y="26" width="130" height="38" rx="9" fill="var(--dg-blue-soft)" stroke="var(--dg-blue)" stroke-width="1.25"/>
<text x="238.0" y="50" fill="var(--dg-blue)" font-size="13" text-anchor="middle" font-weight="600">第一部分 · 基础</text>
<rect x="173" y="80" width="130" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="238.0" y="97" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 1 章</text>
<text x="238.0" y="113" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">第一性原理</text>
<rect x="173" y="128" width="130" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="238.0" y="145" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 2 章</text>
<text x="238.0" y="161" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">通用架构</text>
<rect x="321" y="26" width="130" height="38" rx="9" fill="var(--dg-green-soft)" stroke="var(--dg-green)" stroke-width="1.25"/>
<text x="386.0" y="50" fill="var(--dg-green)" font-size="13" text-anchor="middle" font-weight="600">第二部分 · 两个引擎</text>
<rect x="321" y="80" width="130" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="386.0" y="97" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 3 章</text>
<text x="386.0" y="113" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">vLLM</text>
<rect x="321" y="128" width="130" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="386.0" y="145" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 4 章</text>
<text x="386.0" y="161" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">SGLang</text>
<rect x="469" y="26" width="150" height="38" rx="9" fill="var(--dg-amber-soft)" stroke="var(--dg-amber)" stroke-width="1.25"/>
<text x="544.0" y="50" fill="var(--dg-amber)" font-size="13" text-anchor="middle" font-weight="600">第三部分 · 对比与实践</text>
<rect x="469" y="80" width="150" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="544.0" y="97" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 5 章</text>
<text x="544.0" y="113" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">正面对比</text>
<rect x="469" y="128" width="150" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="544.0" y="145" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 6 章</text>
<text x="544.0" y="161" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">功能与生态</text>
<rect x="469" y="176" width="150" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="544.0" y="193" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 7 章</text>
<text x="544.0" y="209" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">性能评测</text>
<rect x="469" y="224" width="150" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="544.0" y="241" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 8 章</text>
<text x="544.0" y="257" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">动手实践</text>
<rect x="637" y="26" width="160" height="38" rx="9" fill="var(--dg-violet-soft)" stroke="var(--dg-violet)" stroke-width="1.25"/>
<text x="717.0" y="50" fill="var(--dg-violet)" font-size="13" text-anchor="middle" font-weight="600">第四部分 · 深入与选型</text>
<rect x="637" y="80" width="160" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="717.0" y="97" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 9 章</text>
<text x="717.0" y="113" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">源码地图</text>
<rect x="637" y="128" width="160" height="40" rx="8" fill="var(--dg-box)" stroke="var(--dg-line)" stroke-width="1.25"/>
<text x="717.0" y="145" fill="var(--dg-muted)" font-size="11.5" text-anchor="middle">第 10 章</text>
<text x="717.0" y="161" fill="var(--dg-fg)" font-size="13" text-anchor="middle" font-weight="600">选型与前沿</text>
<text x="410" y="288" fill="var(--dg-muted)" font-size="12.5" text-anchor="middle">从左到右依次阅读；第 3、4 章是两条主线，第 5 章起汇合对比。</text>
</svg>
</figure>

*图 0-3　本讲义的结构地图*

三条主线贯穿全书：

1. **内存**：KV Cache 怎么放、怎么共享、怎么回收；
2. **调度**：每一步让谁跑、跑多少、prefill 和 decode 怎么混；
3. **执行**：用什么 kernel、怎么并行、怎么减少 CPU 开销。

### 给零基础同学的阅读方法

- **不要跳第 0、1 章**：后面的“块表”“基数树”都依赖这里的直觉；
- **公式看不懂时，先看类比和表格**：知道“为什么”比记住“怎么算”更重要；
- **每章动手画一张图**：请求状态、KV 块、调度队列；
- **每读一个机制，问一句“如果没有它会怎样”**：这能帮你理解它解决的真实问题；
- **不要背“谁比谁快”**：第 7 章会告诉你，benchmark 结论高度依赖 workload。

---

## 0.8 数学符号小抄

| 符号 | 读法 | 含义 |
|---|---|---|
| $\sum$ | sigma / 求和 | 把一串数加起来 |
| $P(x)$ | 概率 | x 发生的概率，0～1 |
| $\text{softmax}$ | — | 把一组分数变成总和为 1 的概率 |
| $QK^T$ | Q 乘 K 转置 | 两组向量两两做点积 |
| $\sqrt{d}$ | 根号 d | 缩放因子，防止数值过大 |
| $O(n)$ | 大 O | 工作量随 n 线性增长 |
| $O(n^2)$ | 大 O 平方 | 工作量随 n 平方增长 |
| $\times$ | 乘 | 乘法 |
| $\approx$ | 约等于 | 近似值 |
| $\infty$ | 无穷 | 非常大的数 |

> 你不需要记住所有公式。遇到时回到这张表查一下即可。

---

## 0.9 本章自测

1. 用一句话解释“自回归生成”。
2. token 和汉字/单词有什么区别？为什么计费按 token？
3. 注意力里的 Q、K、V 分别代表什么？用“答题时回看前文”的类比说明。
4. 为什么生成第 3 个 token 时不能看第 4 个 token？
5. KV Cache 省下了什么计算？代价是什么？
6. 为什么 decode 阶段容易受显存带宽限制，而 prefill 更容易受算力限制？
7. 每秒到达 20 个请求，平均延迟 1.5 秒，系统平均并发是多少？
8. P50 和 P99 分别代表什么？为什么不能只看平均值？

### 参考答案

1. 模型根据已生成的 token，预测下一个 token，并把结果接回输入，循环生成。
2. token 是 tokenizer 词表中的最小单位，可能是一个字、半个词或几个字；计费、上下文和 KV 都按 token 计算，所以按 token 而不是按字数。
3. Q 是“我想找什么”，K 是“我有什么标签”，V 是“我有什么内容”；用 Q 和 K 的匹配度给 V 加权。就像考生带着问题，按前文词句的标签找内容。
4. 因为生成是因果的，第 4 个 token 还不存在；训练/推理时用 causal mask 屏蔽未来位置。
5. 省下了对历史 token 的 K/V 重复计算；代价是显存占用，上下文越长占用越大。
6. Decode 每步只处理 1 个 token，计算量小，但要把权重和 KV 从显存读出来，所以受带宽限制；prefill 一次处理很多 token，矩阵乘法大，受算力限制。
7. $20 \times 1.5 = 30$ 个并发。
8. P50 是第 50 百分位（中位数），P99 是第 99 百分位（99% 的请求不超过它）；P99 不是“最慢请求”，也不是“最慢 1% 的平均值”。平均值会被少数极慢请求拉高，不能反映大多数用户体验。

---

## 0.10 本章小结

- LLM 做的是“给定前文，预测下一个 token”，并循环生成。
- 训练和推理是同一个模型、同一套前向计算；区别是训练会更新参数，推理则冻结参数。本讲义的重点是推理。
- 文本先被 tokenizer 切成 token；上下文长度、计费、KV 都按 token 算。
- Transformer 由多层“注意力 + MLP”组成；注意力用 Q/K/V 让 token 交换信息。
- 历史 token 的 K/V 可以缓存，这就是 KV Cache；它省计算但占显存。
- GPU 推理有两个瓶颈：算力（prefill）和显存带宽（decode）。
- 服务指标不只有“快”：还有吞吐、并发、成本、P50/P99 和 SLO。
- 后面的所有机制，都可以放回“内存、调度、执行”三条主线中理解。

---

> **继续阅读**：[第 1 章 从一次文本生成到推理服务 →](01-foundations.md)
