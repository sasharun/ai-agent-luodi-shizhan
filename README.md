# AI Agent / RAG 落地实战：选型 + 避坑 + 评估

> 这是我带团队把 Agent / RAG 从 Demo 推到生产过程中整理的一份决策清单，重点在选型、避坑和评估。

<p align="center">
  <a href="https://github.com/sasharun/ai-agent-luodi-shizhan"><img src="https://img.shields.io/github/stars/sasharun/ai-agent-luodi-shizhan?style=social" alt="stars"></a>
  <img alt="PRs Welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen">
  <img alt="License CC0" src="https://img.shields.io/badge/License-CC0--1.0-lightgrey">
  <img alt="Last Update" src="https://img.shields.io/badge/last%20update-2026--12-blue">
</p>

---

我是 Gavin，模酷科技（ModalCube）的主理人。广州模酷科技有限公司主要为出口工厂和外贸公司做外贸独立站和谷歌 SEO，也承接 **AI 应用落地**：给客户做模型选型、Agent 编排、RAG 知识库这些事。

写这份东西的起因很简单：2025 年下半年开始，找我聊"想上个 AI"的客户突然变多，但十个里有八个开口就是"我想做个像 XX 那样的 Agent"，对底下的工程取舍基本没概念。聊多了我发现，大家踩的坑高度重复——选型拍脑袋、RAG 检索糊弄、上线了没法评估好坏、Demo 惊艳生产翻车。

所以把这些反复讲的东西落成文档，主要写给：想给业务接 AI 但不知道从哪下手的老板 / 产品，以及刚上手 Agent 的工程师。

---

## 2026 提醒（写在前面）

1. **Demo ≠ 生产**：会聊天不代表能稳定办业务  
2. **RAG 先于 Agent**：检索质量不行，Agent 只会一本正经胡说  
3. **Eval 从 Day 1**：没有评估集就没有「变好了」  
4. **MCP / 工具调用**是加速器，不是替代需求澄清  
5. 报价务必拆：模型费 / 工程 / 数据清洗 / 评估 / 运维

---

## 目录

- [一、先看清楚：这波到底是不是泡沫](#一先看清楚这波到底是不是泡沫)
- [二、框架选型横评（LangGraph / CrewAI / AutoGen / Dify / RAGFlow）](#二框架选型横评langgraph--crewai--autogen--dify--ragflow)
- [三、选型决策树：30 秒定位你该用哪个](#三选型决策树30-秒定位你该用哪个)
- [四、RAG 实战：检索这一层做不好，全盘皆输](#四rag-实战检索这一层做不好全盘皆输)
- [五、Eval：Day 1 就要建评估集，这是生死线](#五evalday-1-就要建评估集这是生死线)
- [六、MCP：2025-26 的新赛道，资源很散](#六mcp2025-26-的新赛道资源很散)
- [七、十个最常见的坑（附自查清单）](#七十个最常见的坑附自查清单)
- [八、报价锚点：一个 AI 项目大概多少钱](#八报价锚点一个-ai-项目大概多少钱)
- [九、怎么挑外包/技术合作方（避免被"蹭概念"的坑）](#九怎么挑外包技术合作方避免被蹭概念的坑)
- [补充资源包](#补充资源包)
- [数据来源](#数据来源)
- [贡献](#贡献)
- [License](#license)
- [关于 & 服务](#关于--服务)

---

## 一、先看清楚：这波到底是不是泡沫

我不喜欢喊"AI 改变一切"，但有几个数我会拿给客户看，让他判断节奏：

| 指标 | 数据 | 出处 |
|---|---|---|
| 企业应用中集成"任务型 AI Agent"的比例 | 2025 年 **< 5%**，Gartner 预测 **2026 年底达 40%** | [Gartner 2025-08-26 新闻稿](https://www.gartner.com/en/newsroom/press-releases/2025-08-26-gartner-predicts-40-percent-of-enterprise-apps-will-feature-task-specific-ai-agents-by-2026-up-from-less-than-5-percent-in-2025) |
| 全球 AI Agent 市场规模 | 约 **109–118 亿美元** | 多家行业报告区间 |
| 复合增长率（CAGR） | 约 **46%–50%** | 多家行业报告区间 |

我的解读，去掉宣传水分：

- **40% 这个数，是"企业应用里集成了任务型 Agent"，不是"用好了"。** 大多数企业 2026 年的状态会是"接了个 Agent 进来、在跑、但价值待验证"。真正把准确率/效率做出可量化收益的，是少数。这恰恰是机会窗口。
- **别被"全员替代"忽悠。** 现阶段能稳定落地、ROI 算得清的，集中在几个场景：客服/工单、知识库问答（内部 wiki、产品文档、法规手册）、文档处理（合同/报告抽取）、研发提效。其它的，先做 PoC 验证再说。
- **节奏建议**：先用一个**小而真**的场景跑通"检索 → 生成 → 评估 → 上线监控"这条链路，把方法论建起来，再横向铺。一上来就想做"什么都能干的超级 Agent"，基本必翻。

---

## 二、框架选型横评（LangGraph / CrewAI / AutoGen / Dify / RAGFlow）

这五个是我现在做项目最常对比的。先说结论：**没有最好的框架，只有匹配你团队和场景的框架。** 下面都是实打实用下来的体感。

| 框架 | 一句话定位 | 上手难度 | 控制力 | 最适合 | 我踩到的短板 |
|---|---|---|---|---|---|
| **[LangGraph](https://github.com/langchain-ai/langgraph)** | 用「图/状态机」编排复杂 Agent 流程 | 偏高（要写代码） | 强 | 多步骤、有分支/循环/人审的复杂 Agent | 概念偏抽象，学习曲线陡；调试要花时间 |
| **[CrewAI](https://github.com/crewAIInc/crewAI)** | 多 Agent 角色协作（role-based） | 低 | 中 | 快速搭"多个角色分工"的 multi-agent | 抽象封得较死，想做精细控制会顶到天花板 |
| **[AutoGen](https://github.com/microsoft/autogen)**（已归档） | 微软出品，多 Agent 对话范式 | 中 | 中 | 只适合读代码、看思路；新项目请看继任者 [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) | 2026-11-20 起仓库归档、微软不再修 bug 和安全问题（[迁移指南](https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/)） |
| **[Dify](https://github.com/langgenius/dify)** | 可视化低代码，搭 RAG+Agent 应用平台 | 很低 | 中低 | 非深度定制、想快速出活、给业务自助搭 | 深度定制有边界；复杂逻辑迟早要"跳出可视化" |
| **[RAGFlow](https://github.com/infiniflow/ragflow)** | RAG 专精，文档理解/版面解析强 | 中 | 中（聚焦 RAG） | 文档密集型知识库（合同、报告、扫描件） | 不是通用 Agent 框架，编排能力不是它的主场 |

> 社区热度参考：Dify 约 **16 万 star**、RAGFlow 约 **9.5 万 star**（GitHub，2026-12 查询），这俩在国内中文场景的生态和文档都比较友好，是很多团队的起点。

我自己的取舍习惯：

- **要可控、要长期维护、逻辑复杂** → LangGraph。代码即文档，后面交接和迭代最省心。
- **多个角色分工、想快速出 multi-agent 原型** → CrewAI 起手，验证完再决定要不要换更可控的底座。
- **业务方想自己搭、IT 想统一管控** → Dify。把它当"AI 应用的低代码平台"，特别适合先把场景跑起来。
- **核心痛点是"文档读不准"**（PDF、表格、扫描件、版面乱）→ RAGFlow 的解析能力是加分项。
- **AutoGen** 我之前拿来做内部实验；它在 2026-11 已被微软归档，新项目别再选，想走微软这条路线看 Microsoft Agent Framework（官方称其为 AutoGen 的继任者）。

一个常被忽略的点：**框架是可以换的，被锁死的往往不是框架，是数据和评估方法。** 所以下面两章（RAG 检索 + Eval）才是真正决定成败的地方。

---

## 三、选型决策树：30 秒定位你该用哪个

```
你现在最缺的是什么？
│
├─ 我要快速给业务跑个能用的 Demo，团队不强
│   └─→ Dify（可视化先跑起来，验证场景价值）
│
├─ 我的核心痛点是"文档/资料读不准、检索不对"
│   └─→ RAGFlow 做检索层  (+ 上层用 LangGraph/Dify 编排)
│
├─ 我要做多步骤、带分支/循环/人工审核的复杂 Agent
│   └─→ LangGraph（控制力换学习成本，值）
│
├─ 我想搭"多个角色分工协作"的 multi-agent，且要快
│   └─→ CrewAI 起步
│
└─ 我在做研究/探索多 Agent 协作范式，或想走微软技术栈
    └─→ Microsoft Agent Framework（AutoGen 已归档，别新上）

⚠️ 不管选哪个，下面两件事都不能省：
   1) 混合检索 + Reranker（见第四章）
   2) Day 1 就建 Eval 集（见第五章）
```

---

## 四、RAG 实战：检索这一层做不好，全盘皆输

90% 的"AI 答得不准"，根因不在大模型，在**检索召回的内容根本就不对**。喂给模型的料是错的，再强的模型也救不回来。下面是我做 RAG 知识库的五个必做项，按重要性排：

### 1. 混合检索（向量 + BM25），别只用向量

只用向量检索（语义相似）有个致命问题：**精确匹配的词、专有名词、型号、编号经常召不回来。** 比如用户问"X-200 的保修条款"，向量可能给你一堆"语义相近但型号不对"的段落。

正确做法是 **向量检索 + 关键词检索（BM25）混合**，再把两路结果融合（常用 RRF，Reciprocal Rank Fusion）。语义和精确匹配各补各的短板。

- 关键词侧：[Elasticsearch](https://github.com/elastic/elasticsearch) / [OpenSearch](https://github.com/opensearch-project/OpenSearch) 自带 BM25。
- 向量侧：[Milvus](https://github.com/milvus-io/milvus)、[Qdrant](https://github.com/qdrant/qdrant)、或直接用 Postgres 的 [pgvector](https://github.com/pgvector/pgvector)（量不大时这个最省事，一个库搞定）。

### 2. Reranker（重排），性价比最高的一步

混合检索召回 Top 20-50 之后，**用一个 Reranker 模型把最相关的重新排到前面**，再取 Top 3-5 喂给大模型。这一步通常是"花最小力气、提升最明显"的优化。

- 开源：[BAAI bge-reranker（FlagEmbedding）](https://github.com/FlagOpen/FlagEmbedding)，中文效果不错、能私有化。
- 商用 API：[Cohere Rerank](https://docs.cohere.com/docs/rerank-overview)，省事但要走外网/付费。

### 3. 引用追溯（Citation），没有这个就别上生产

每条回答必须能**回链到原文出处**（哪个文档、哪一段）。两个原因：一是用户能核对、信任度直接上一个台阶；二是出了错你能定位是检索错了还是生成错了。**没有引用追溯的 RAG，本质是个不可调试的黑盒**，我一般不让它上线。

### 4. 增量更新，别每次全量重建

知识库是活的——文档天天在改。一定要支持**增量更新**（只重新嵌入变化的部分），并处理好删除/版本问题。我见过不少项目一开始图省事每次全量重建，数据一多就卡死、成本也失控。

### 5. 评估 Benchmark，下一章单独讲

检索准不准、答得好不好，**不能靠人肉拍脑袋说"感觉还行"**。要有量化指标。这是最被忽略、也最致命的一环。

> **RAG 自查表**（每条都该是"是"）
> - [ ] 用了混合检索（向量 + BM25），不是只有向量？
> - [ ] 召回后过了一道 Reranker？
> - [ ] 每条回答都能点开看到原文出处？
> - [ ] 文档更新走的是增量，不是全量重建？
> - [ ] 切块（chunking）策略是按语义/结构切的，不是粗暴按字数硬切？
> - [ ] 有一套固定的评估集能跑分，不是靠"试几条感觉一下"？

---

## 五、Eval：Day 1 就要建评估集，这是生死线

这一章我想重点说，因为它是**最值钱、又最常被跳过**的。

我带项目有个铁规矩：**Eval 集在 Day 1 就建，不是上线前才补。** 原因很简单——没有评估集，你所有的"优化"都是盲目的。换个 prompt、换个 reranker、调个 chunk 大小，到底变好还是变坏？没有量化基准，你只能"感觉"，而感觉在 AI 项目里基本等于赌博。

**怎么建：**

1. **早期靠人工攒**：和业务一起，挑 30-100 条**真实高频问题**，写上"标准答案 / 期望召回的文档"。这步偷不得懒，质量比数量重要。
2. **持续从线上捞**：上线后把真实用户问题、踩雷的 bad case 不断回灌进评估集，让它越来越像真实分布。
3. **每次改动都跑分**：任何改动（模型、prompt、检索参数）先对评估集跑一遍，看分数升降再决定上不上。

**测什么：**

| 维度 | 看什么 |
|---|---|
| 检索质量 | 该召回的文档有没有被召回（命中率 / recall） |
| 答案忠实度 | 回答有没有"编"、是不是严格基于检索到的内容（faithfulness，防幻觉） |
| 答案相关性 | 答得切不切题 |
| 引用正确性 | 标的出处是不是真支撑这句话 |

**趁手的开源工具：**

- [Ragas](https://github.com/explodinggradients/ragas) — RAG 评估几乎是事实标准，忠实度/相关性这些指标开箱即用。
- [DeepEval](https://github.com/confident-ai/deepeval) — 像写单测一样写 LLM 测试，能塞进 CI。
- [promptfoo](https://github.com/promptfoo/promptfoo) — 对比不同 prompt / 模型的输出，做选型实验很顺手。

想看"评估集怎么从第一周建起来"的展开版：[AI 项目的评测从第一周就要建](https://modalcube.com/blog/agent-eval-from-day-one?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)（我们自己的博文）。

**上线后还要继续：** 加监控和可观测（每次调用的检索结果、token、延迟、命中的文档、用户反馈都要能查），这样线上出问题才定位得到，而不是干瞪眼。

> 一句话记住：**Demo 看气质，生产看 Eval。** 区分"玩具"和"产品"的，就是有没有这套评估体系。

---

## 六、MCP：2025-26 的新赛道，资源很散

MCP（Model Context Protocol）是 2025-26 起来的新东西——简单说，它想做"AI 应用连接外部工具/数据源的标准接口"，让 Agent 接外部能力时不用每个都重写一套对接。

我的态度：**值得关注，但别上头。** 现在这块**生态还很散、资源零碎**，标准也还在演进。我的建议：

- 内部探索、做工具集成实验 → 可以试，能省一些重复对接的活。
- 关键生产链路 → 先观望，等生态再稳一点，别拿核心业务当小白鼠。

入门看官方就够：[modelcontextprotocol.io](https://modelcontextprotocol.io)、[GitHub 组织](https://github.com/modelcontextprotocol)。

想看一个真实跑起来的中文场景实例：[FactoryBase](https://factorybase.ai)（我们自己做的项目）挂了个公开可连的 MCP server（`/api/mcp`，三个只读工具：按品类搜工厂、查单家档案、列品类），无状态 streamable-HTTP，能直接在 ChatGPT / Claude 里连上查中国供应商数据，可当作"MCP 怎么落到一个真实业务上"的参照。

---

## 七、十个最常见的坑（附自查清单）

按我见到的频率排，前几个几乎人人中招：

| # | 坑 | 怎么破 |
|---|---|---|
| 1 | **Demo 惊艳，生产翻车** | 因为没 Eval。Day 1 建评估集，按真实分布测。 |
| 2 | **只用向量检索** | 上混合检索（向量 + BM25）+ Reranker。 |
| 3 | **没有引用追溯** | 每条回答必须能回链原文，否则不可调试。 |
| 4 | **切块太粗暴** | 按语义/文档结构切，别只按固定字数硬切。 |
| 5 | **拿大模型当万能** | 检索喂错料，模型再强也白搭。先修检索。 |
| 6 | **没监控/可观测** | 上线即"黑盒"，出错无从查起。从 Day 1 埋点。 |
| 7 | **盲目追最大/最贵的模型** | 先用评估集选"够用且便宜"的，成本差几十倍。 |
| 8 | **想一步到位做超级 Agent** | 先做一个小而真的场景跑通整个流程，再扩。 |
| 9 | **知识库全量重建** | 改成增量更新，否则数据一多就崩。 |
| 10 | **被"蹭概念"的供应商带偏** | 看具名客户 + 具体数字，不看 PPT（见下章）。 |

> **上线前自查清单（打印出来逐条过）**
> - [ ] 有 30+ 条真实问题组成的 Eval 集，且能一键跑分
> - [ ] 检索是"混合 + Reranker"，不是裸向量
> - [ ] 每个回答可回链原文出处
> - [ ] 有幻觉/忠实度指标在盯着
> - [ ] 有线上监控（检索内容、延迟、成本、用户反馈可查）
> - [ ] 知识库支持增量更新
> - [ ] 模型是"按评估选出来的够用款"，不是"听说最强的那款"
> - [ ] 有明确的 bad case 回灌机制

---

## 八、报价锚点：一个 AI 项目大概多少钱

被问最多的问题。下面是我凭做项目的经验给的**粗略区间**（不是报价单，也没有公开统计来源；真实项目按人天、模型调用、硬件、数据整理、运维分项报价，差别可以很大），只用来识别离谱报价：

| 阶段 | 典型范围 | 周期 | 你应该得到什么 |
|---|---|---|---|
| **PoC 验证** | 约 **1–3 万** | 2–4 周 | 一个能验证"这事 AI 到底行不行"的可跑原型 + 评估数据 |
| **落地产品** | 约 **3–8 万** | 2–3 个月 | 能上线给真实用户用的产品，带监控和评估体系 |
| **复杂集成 / 私有化** | **按范围另议** | 看范围 | 私有部署、数据不出域、深度集成、SLA（大客户场景，具体聊）|

几个提醒：

- **强烈建议先做 PoC**。花一两万块两三周，验证"准确率/效率到底能到多少"，比上来就砸大项目理性得多。AI 项目最大的风险是"做出来发现达不到预期"，PoC 就是来排这个雷的。
- **报价里要包含 Eval 和监控**。如果一份方案只字不提"怎么评估好坏、上线怎么监控"，这价是虚的——后期填坑的钱会更多。
- **代码和数据归属写进合同**。这是底线，下一章细说。

---

## 九、怎么挑外包/技术合作方（避免被"蹭概念"的坑）

AI 火了之后，**蹭概念的供应商特别多**。PPT 一个比一个炫，真到交付就露馅。我给个筛选法，照着问，能筛掉一大半：

**该信的信号：**
- ✅ 拿得出**具名客户 + 具体数字**（比如"某平台 N 天上线、注册 N 人、AI 批改 N 次"这种能去网站上核实的数）。能说出名字和数字的，才是真干过。我们自己的例子：赢洲（北京）国际教育的托福 AI 模考平台 [TOEFL Hub](https://toeflhub.com)，55 天上线，截至 2026 年 12 月注册学员 1,800 多人、累计 AI 批改写作和口语 1.7 万次（数据取自[模酷 AI 落地页](https://modalcube.com/ai-luodi?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)）。
- ✅ 主动跟你聊 **Eval 和监控**，而不是只吹模型多强。
- ✅ 愿意先做 **PoC** 验证，而不是逼你一次性签大单。
- ✅ **代码 100% 归你、托管在你自己的 Git**，不锁平台。
- ✅ 报价**透明**，范围、周期、交付物写清楚。

**该警惕的信号：**
- ⚠️ 全程只有概念和 Demo 视频，问案例就含糊其辞。
- ⚠️ 闭口不谈怎么评估效果、上线怎么维护。
- ⚠️ 代码不给、部署在它的平台、想迁走要加钱——典型的平台锁定。
- ⚠️ 报价拍脑袋、不肯拆解。


---

## 补充资源包

- [SaaS/MVP 外包避坑指南](https://github.com/sasharun/saas-mvp-waibao-zhinan) — 报价锚点、合同雷区、签字前清单  
- 只要外贸站不要 AI 中台 → [nextjs-export-starter](https://github.com/sasharun/nextjs-export-starter)



### 官方 / 稳定资源

- [Model Context Protocol Docs](https://modelcontextprotocol.io/docs/getting-started/intro) — MCP 概念、架构、Server / Client / SDK 的官方入口。
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) — 适合看 Agent loop、handoff、guardrails、tracing、session 和 MCP tool calling 的实现边界。
- [Ragas Docs](https://docs.ragas.io/en/stable/) — 从“感觉不错”走向系统化 RAG / LLM 应用评估的工具入口。
- [OWASP ASVS](https://owasp.org/www-project-application-security-verification-standard/) — Agent 项目只要接企业数据、后台、文件或业务系统，就要把安全验收写进交付。

### 可复制模板

| 模板 | 直接复制的字段 |
|---|---|
| Agent 需求 Brief | 业务目标、用户角色、可调用工具、数据源、禁止动作、人工介入点、成功指标 |
| RAG 测试集 | 问题、标准答案、来源文档、难度、必须引用段落、不可接受答案、评估结果 |
| Eval 记录表 | 版本、Prompt、模型、工具、测试集、通过率、失败样例、修复动作、回归结果 |
| 上线守护清单 | 权限边界、日志脱敏、人工确认、失败兜底、限流、成本预算、监控告警、回滚方案 |

---

## 数据来源

- 企业应用集成任务型 AI Agent 的比例（2025 < 5% → 2026 底 40% 预测）：**Gartner** 2025-08-26 新闻稿。
- 全球 AI Agent 市场规模（约 109–118 亿美元）、CAGR（约 46%–50%）：多家行业市场报告区间，数字按公开区间取值。
- 框架 star 数（Dify ≈ 16.3 万、RAGFlow ≈ 9.5 万）：**GitHub**，2026-12-11 查询，会随时间变动。
- AutoGen 归档状态：[microsoft/autogen 仓库首页](https://github.com/microsoft/autogen)（2026-12-11 核对）。
- 工具/框架链接均为各项目**官方 GitHub / 官网**。

> 发现不对的，欢迎提 PR 纠正。

---

## 贡献

这份清单想长期维护，欢迎 PR：

- 框架/工具有新的、或我写错了 → 直接改表格，附上官方链接。
- 你踩过的坑、好用的 Eval 实践 → 加进对应章节。
- star 数等数据过时 → 帮忙更新。

唯一要求：**给真实可用的官方链接，别塞推广软文。** 拿不准的工具，宁可不列也别编。

---

## License

[CC0-1.0](LICENSE) — 公共领域贡献。随便抄、随便改、随便用，不用署名。

---

## 关于 & 服务

广州模酷科技有限公司（ModalCube）主要为出口工厂和外贸公司做外贸独立站和谷歌 SEO，也做企业官网、GEO 优化、微信小程序和 AI 应用落地。Gavin 主理，官网写的是累计交付 50+ 项目。

这份清单里的方法（Day 1 建评估集、上线带监控）也是我们 AI 落地的做法：先流程调研，PoC 第一周建评测集，用评分决定能不能上线，MVP 最快 7 天。除了 AI，也做外贸站/工厂站、企业官网、小程序、SaaS。

AI 落地按人天、模型调用、硬件、数据整理、运维分项报价，先调研、测算投入产出再报价（[AI 落地页](https://modalcube.com/ai-luodi?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)、[价格页](https://modalcube.com/jiage?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)）。上线后 30 天内免费修 bug、调性能；尾款结清后源码和部署账号全部移交。

不确定值不值得上 AI？可以先做一次[AI 机会体检](https://modalcube.com/tools/ai-tijian?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)，或者直接聊：

📧 **qigaoxin@modalcube.com** · 💬 微信 **gav1nq** · 🌐 [modalcube.com](https://modalcube.com/?utm_source=github&utm_medium=readme&utm_campaign=ai-agent-luodi-shizhan)

<table align="center">
  <tr>
    <td align="center"><img src="assets/qr-fuwuhao.png" width="170"><br><b>模酷科技·微信</b></td>
    <td align="center"><img src="assets/qr-gongzhonghao.png" width="170"><br><b>模酷科技·服务号</b></td>
  </tr>
</table>
