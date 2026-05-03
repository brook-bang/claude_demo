# 智能客服升级链路 + 企业知识库 RAG 系统

基于 LangChain + LangGraph 构建的多 Agent 智能客服系统。

## 核心特色

1. **多意图并行处理** — 单条用户消息自动拆解为多个意图，按关系类型动态选择串行/并行策略
2. **RAG 知识库自增长** — 每次解决问题的对话自动沉淀入库，知识库随时间持续增强
3. **人机协作回路** — 按意图维度升降级，低置信度时精准升级到人工坐席
4. **全链路本地化部署** — Embedding + 意图识别 + 质检摘要全部本地运行，回答生成可渐进式本地化
5. **意图识别专项微调** — 本地小模型微调替代通用大模型，延迟 < 50ms，支持多标签输出

---

## 系统架构总览

```
用户问题（可能含多个意图）
  │
  ├─ 意图识别 Agent ──→ 多标签输出 + 意图关系判定
  │                         │
  │     ┌───────────────────┼───────────────────┐
  │     │ independent       │ sequential        │ causal
  │     ▼                  ▼                   ▼
  │  并行子图            串行子图             合并为单一意图
  │  ┌─ RAG检索        意图1→RAG→回答        按主意图处理
  │  ├─ RAG检索              ↓
  │  └─ RAG检索         意图2→RAG→回答
  │     │
  │     ▼
  │  汇总 Agent ──→ 整合多意图回复
  │     │
  │     ▼
  │  质量检查 Agent ──→ 每个子回答独立评分
  │     │
  │     ├─ 高置信度 → 回复用户 → 知识沉淀 Agent
  │     └─ 低置信度 → 人工升级 Agent（按意图维度）→ 知识沉淀 Agent
```

## LangGraph 图结构（核心路由）

```
                          ┌─────────┐
                          │  START  │
                          └────┬────┘
                               │
                        ┌──────▼──────┐
                        │  意图识别    │
                        │  (多标签)   │
                        └──────┬──────┘
                               │
                    ┌──────────┼──────────┐
                    │          │          │
               independent  sequential   causal
                    │          │          │
              ┌─────▼────┐ ┌──▼───┐ ┌───▼────┐
              │ 并行子图  │ │串行  │ │合并意图│
              │ (Send)   │ │子图  │ │        │
              └─────┬────┘ └──┬───┘ └───┬────┘
                    │          │          │
                    └──────────┼──────────┘
                               │
                        ┌──────▼──────┐
                        │  汇总Agent  │
                        └──────┬──────┘
                               │
                        ┌──────▼──────┐
                        │  质量检查    │
                        └──────┬──────┘
                               │
                    ┌──────────┼──────────┐
                    │ 高置信度  │          │ 低置信度
               ┌────▼───┐      │    ┌─────▼──────┐
               │回复用户 │      │    │ 人工升级    │
               └────┬───┘      │    │ (interrupt) │
                    │          │    └─────┬──────┘
                    └────┬─────┘          │
                         │         ┌──────▼──────┐
                         │         │ 人工输入后   │
                         │         │ 重新生成     │
                         │         └──────┬──────┘
                         │                │
                    ┌────▼────┐           │
                    │知识沉淀  │◄──────────┘
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │   END   │
                    └─────────┘
```

---

## 本地模型部署方案

### 分层部署策略

不同 Agent 对模型能力要求差异大，采用多模型分级部署：

| 模型 | 规格 | 负责 Agent | 推理框架 | 延迟 | 显存 |
|------|------|-----------|---------|------|------|
| Qwen2.5-1.5B-Instruct（微调后）| 1.5B | 意图识别 | transformers pipeline | < 50ms | ~3GB |
| BGE-M3 | — | Embedding | sentence-transformers | < 20ms | ~2GB |
| Qwen2.5-7B-Instruct (INT4) | 7B | Query重写 / 质检 / 升级摘要 / 知识沉淀 | vLLM | < 300ms | ~5GB |
| Qwen2.5-32B-Instruct (INT4) | 32B | 回答生成 | vLLM | < 2s | ~20GB |

**总显存需求**：单卡 RTX 4090 24GB 可承载全部模型（需要串行加载，或回答生成降级为 14B）；推荐 RTX 6000 Ada 48GB 可同时加载全部。

### 推理框架选型

```
意图识别       → transformers pipeline（省资源，零网络开销）
Embedding      → sentence-transformers（LangChain HuggingFaceEmbeddings 直接套用）
通用推理       → vLLM（OpenAI 兼容端点，LangChain ChatOpenAI(base_url=...) 无缝切换）
```

### LangChain 集成方式

```python
# 微调后的意图识别模型 — 直接封装为 LangChain Runnable
from transformers import pipeline
from langchain_core.runnables import RunnableLambda

intent_pipe = pipeline("text-generation", model="./fine-tuned-intent-model")
intent_agent = RunnableLambda(lambda x: intent_pipe(x["query"]))

# 本地 vLLM 部署的通用模型 — OpenAI 兼容端点
from langchain_openai import ChatOpenAI

llm_7b = ChatOpenAI(
    model="qwen2.5-7b-instruct",
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)
```

---

## 多意图处理

### 为什么需要多意图

真实客服对话中多意图高发（30%+）：

| 用户原话 | 意图拆解 | 关系类型 |
|---------|---------|---------|
| "显示器有坏点怎么退货，新款什么时候上" | after_sales(退货) + pre_sales(新品) | independent |
| "帮我退了上一单，然后推荐一个替代品" | after_sales(退款) → pre_sales(推荐) | sequential |
| "功能太难用了，我要投诉" | technical → complaint | causal |

### 意图识别状态（多标签扩展）

```python
# 原单标签设计 → 废弃
# intent: str
# intent_confidence: float

# 多标签设计
intents: List[dict]   # [{"label":"after_sales","confidence":0.95,"sub_topic":"退货"},
                      #  {"label":"pre_sales","confidence":0.88,"sub_topic":"新品"}]
primary_intent: str              # 用户最关心的主意图
intent_relations: str            # "independent" | "sequential" | "causal"
```

### 三种路由策略

- **independent**：各意图互不相关 → LangGraph `Send` API 并行分发到多个 RAG 子图 → 汇总 Agent 合并回复
- **sequential**：意图之间有先后依赖 → 串行子图，处理完意图 1 后用"关于XX，我再帮您看YY"过渡到意图 2
- **causal**：A 是 B 的根本原因 → 合并处理，按主意图路由，解决根本问题后派生问题自然消解

### 按意图维度的升降级

```python
# 每个子回答独立质检
# 只升级处理不了的那个意图，其余意图正常回复
# 升级摘要标注是哪个子意图需要人工介入
{
  "escalated_intents": ["complaint"],      # 只升级投诉部分
  "auto_resolved_intents": ["after_sales"], # 退货流程自动处理完毕
  "summary": "..."
}
```

---

## 意图识别微调方案

### 为什么微调

- 意图识别本质是**文本分类任务**，不需要通用生成能力
- 通用大模型做分类是浪费（参数冗余 + 延迟高 + 成本高）
- 微调后的 1.5B 模型在领域内分类准确率可超过通用 7B 模型的 few-shot 效果
- 输出空间封闭（5 类意图 × N 个子主题），适合小模型精调

### 数据准备

**标注量建议**：500 条起步，2000 条达到稳定效果

```jsonl
{"query": "你们这个产品能退货吗", "intents": [{"label": "after_sales", "sub_topic": "退货流程", "confidence": 1.0}], "primary": "after_sales", "relations": "single"}
{"query": "显示器有坏点怎么退货，对了新款什么时候上", "intents": [{"label": "after_sales", "sub_topic": "退货", "confidence": 1.0}, {"label": "pre_sales", "sub_topic": "新品", "confidence": 0.9}], "primary": "after_sales", "relations": "independent"}
{"query": "这个功能太难用了我要投诉，到底怎么配置", "intents": [{"label": "complaint", "sub_topic": "投诉", "confidence": 1.0}, {"label": "technical", "sub_topic": "功能配置", "confidence": 0.9}], "primary": "technical", "relations": "causal"}
```

### 数据获取策略

```
阶段 1：人工标注 200~500 条种子数据
阶段 2：用种子数据微调 v1 → 部署上线
阶段 3：系统运行中收集真实对话 → 人工审核后加入训练集
阶段 4：迭代微调 v2 → v3 → ...
```

### 微调技术选型

| 方法 | 适用场景 | 显存需求 | 推荐度 |
|------|---------|---------|--------|
| LoRA (rank=16~64) | 推荐首选 | ~8GB | ★★★★★ |
| QLoRA (4bit) | 显存受限 | ~4GB | ★★★★ |
| Full fine-tune | 数据充足 + 算力充裕 | ~24GB | ★★★ |

**基座模型**：Qwen2.5-1.5B-Instruct（中文强，轻量，支持 JSON 输出约束）

**训练框架**：LLaMA-Factory（可视化微调，内置多标签分类模板）或 Unsloth（训练快，显存省）

### 输出格式约束

微调时强制 JSON 输出，配合 `guided_json` 或 logits processor 约束输出结构：

```json
{
  "intents": [
    {"label": "after_sales", "confidence": 0.95, "sub_topic": "退货流程"},
    {"label": "pre_sales", "confidence": 0.88, "sub_topic": "新品发布"}
  ],
  "primary_intent": "after_sales",
  "intent_relations": "independent"
}
```

### 评估指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Subset Accuracy | 所有标签完全匹配的比例 | ≥ 0.85 |
| Hamming Loss | 标签级别的错误率 | ≤ 0.05 |
| Intent-level F1 | 每个意图类别的 F1 | ≥ 0.90 |
| Relations Accuracy | 意图关系判定准确率 | ≥ 0.90 |
| P95 推理延迟 | 包括预处理+推理+解析 | ≤ 50ms |

---

## Agent 节点详细设计

### 1. 意图识别 Agent

**模型**：本地 Qwen2.5-1.5B-Instruct（LoRA 微调后），通过 transformers pipeline 直接加载

**输入**：用户文本 + 上一轮对话意图（如有）

**输出**：多标签意图列表 + 主意图 + 关系类型 + 关键词 + 情感极性

**工具**：无（纯分类推理）

### 2. RAG 检索 Agent

**模型**：本地 Qwen2.5-7B-Instruct（Query 重写），BGE-M3（Embedding）

**架构**：
```
用户问题 → Query重写（消除歧义，扩展同义词）
         → 按意图数拆分为 N 个子查询
         → 每个子查询并行检索 3 个向量库：
            ├─ FAQ 向量库（Milvus）
            ├─ 产品文档向量库
            └─ 历史工单向量库
         → RRF 融合 + CrossEncoder 重排序
         → 去重 + Top-K 截断 + 按意图分组
```

**工具**：
- `search_faq(query, top_k=5)` — 检索 FAQ 库
- `search_product_docs(query, top_k=5)` — 检索产品文档
- `search_historical_tickets(query, top_k=3)` — 检索历史工单

### 3. 回答生成 Agent

**模型**：本地 Qwen2.5-32B-Instruct (INT4) / API 兜底

**职责**：综合意图、分意图检索文档、完整对话历史，生成回答

**Prompt 核心约束**：
- 多意图时先告知用户将逐一回答，再用分隔标记区分
- 必须引用来源文档，格式：`[来源: FAQ-xxx]`
- 检索结果不足时诚实告知，不编造
- 保持客服语气：专业、友好、简洁

### 4. 质量检查 Agent

**模型**：本地 Qwen2.5-7B-Instruct

**职责**：对每个子回答独立评估，决定按意图维度的升级策略

**检查维度**：相关性 / 准确性（幻觉检测） / 完整性 / 安全性

**升级条件**：
- 置信度 < 0.7
- 检索结果不足（文档数 < 2 且最高相似度 < 0.8）
- 涉及投诉场景（自动标为高优先级）
- 用户明确要求人工服务

### 5. 人工升级 Agent

**模型**：本地 Qwen2.5-7B-Instruct

**关键实现**：
- 使用 LangGraph `interrupt()` 挂起图执行
- 按意图维度生成升级摘要（标注哪些意图需要人工，哪些已自动处理）
- 人工回复后写回 `human_input` 字段，回到回答生成节点

### 6. 知识沉淀 Agent

**模型**：本地 Qwen2.5-7B-Instruct + BGE-M3

**触发条件**：用户确认解决 / 人工标记解决 / 对话自然结束

**处理流程**：
1. 提取标准 Q&A 对（去隐私、去口语化）
2. 按意图维度提取，多个意图 → 多对 Q&A
3. 查重（与已有 FAQ 相似度 > 0.9 则跳过）
4. 生成 Embedding 写入 FAQ 向量库
5. 注入元数据：时间戳、产品线、意图类型、来源（自动/人工）

---

## LangGraph 状态定义（完整版）

```python
from typing import TypedDict, List, Annotated, Optional
from langgraph.graph.message import add_messages
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

class IntentItem(TypedDict):
    label: str              # pre_sales|after_sales|technical|complaint|general
    confidence: float
    sub_topic: str

class SubAnswer(TypedDict):
    intent_label: str
    response: str
    citations: List[str]
    confidence_score: float

class CustomerServiceState(TypedDict):
    # 对话
    messages: Annotated[List[BaseMessage], add_messages]

    # 多意图
    intents: List[IntentItem]
    primary_intent: str
    intent_relations: str            # independent | sequential | causal | single

    # RAG
    retrieved_docs: List[Document]
    retrieval_sources: List[str]

    # 回答（支持多意图 → 多回答）
    sub_answers: List[SubAnswer]
    merged_response: str

    # 质检
    needs_escalation: bool
    escalated_intents: List[str]     # 只升级这部分意图
    escalation_reason: str

    # 人工
    human_input: str
    escalation_summary: str

    # 会话
    session_id: str
    resolved: bool
    qa_pairs_for_storage: List[dict]
```

---

## 项目文件结构

```
g:/claude_demo/
├── requirements.txt
├── .env.example
├── main.py                       # 入口 + 图编排
├── state.py                      # CustomerServiceState 定义
├── config.py                     # 模型路径、vLLM 端点等配置
│
├── agents/
│   ├── __init__.py
│   ├── intent_agent.py           # 意图识别（多标签 + 关系判定）
│   ├── rag_agent.py              # RAG 检索（多意图分发）
│   ├── response_agent.py         # 回答生成
│   ├── merge_agent.py            # 多意图回答汇总
│   ├── quality_agent.py          # 质量检查（按意图维度）
│   ├── escalation_agent.py      # 人工升级
│   └── knowledge_agent.py        # 知识沉淀
│
├── rag/
│   ├── __init__.py
│   ├── vector_store.py           # Milvus 向量库管理（3 个 collection）
│   ├── document_loader.py        # 文档加载 + 分块
│   ├── retriever.py              # 多源检索 + RRF 融合 + 重排序
│   └── embedding.py              # BGE-M3 Embedding 封装
│
├── finetune/
│   ├── __init__.py
│   ├── data_prep.py              # 微调数据格式转换
│   ├── training_config.yaml      # LLaMA-Factory 训练配置
│   └── eval.py                   # 评估脚本（Subset Accuracy 等）
│
├── models/                       # 本地模型存放（gitignore）
│   ├── intent-model/             # 微调后的意图识别模型
│   ├── bge-m3/                   # Embedding 模型
│   └── ...
│
├── tools/
│   ├── __init__.py
│   ├── rag_tools.py              # RAG 检索工具定义
│   └── escalation_tools.py      # 升级工单工具
│
├── data/
│   ├── faq/                      # FAQ 原始文档
│   ├── product_docs/             # 产品文档
│   ├── sample_tickets/           # 示例历史工单
│   └── training/                 # 意图识别训练/评估数据
│       ├── train.jsonl
│       └── eval.jsonl
│
└── streamlit_app.py              # 可选的 UI
```

---

## 技术栈

| 层 | 技术 | 备注 |
|---|------|------|
| Agent 框架 | LangGraph | StateGraph + Conditional Edges + Send + interrupt |
| LLM 编排 | LangChain | ChatOpenAI(本地 vLLM) / HuggingFacePipeline |
| 本地推理 | vLLM + transformers | 按 Agent 分级选用 |
| RAG 向量库 | Milvus | 3 个 collection：faq / product_docs / tickets |
| Embedding | BGE-M3 (本地) | 1024 维，中英双语 |
| 重排序 | BGE-Reranker-v2 (本地) | CrossEncoder，免 API 调用 |
| 微调框架 | LLaMA-Factory / Unsloth | LoRA 微调意图识别模型 |
| 对话持久化 | LangGraph SqliteSaver | 开发用；生产换 PostgresSaver |
| 前端 | Streamlit / Gradio | 可选 |

---

## 分阶段实现路线

### 阶段一：基础设施 + 混和部署（当前目标）

- [ ] BGE-M3 + Milvus 搭建本地 RAG 管道
- [ ] 意图识别用 API 模型 few-shot 启动（先跑通流程）
- [ ] 其余 Agent 全部挂 API（保证回答质量）
- [ ] 多意图状态 + 三种路由策略实现
- [ ] 完整 LangGraph 图编排 + 端到端验证

### 阶段二：意图识别本地化 + 微调

- [ ] 在阶段一运行中积累标注数据（目标 500~2000 条）
- [ ] LoRA 微调 Qwen2.5-1.5B-Instruct（LLaMA-Factory）
- [ ] 多标签分类评估（Subset Accuracy ≥ 0.85）
- [ ] 本地 transformers pipeline 部署意图 Agent，替换 API
- [ ] 质检 + 摘要 + 知识沉淀 Agent 切到本地 Qwen2.5-7B

### 阶段三：全链路本地化

- [ ] 回答生成 Agent 切到本地 Qwen2.5-32B (INT4)
- [ ] 与阶段一 API 基线做 A/B 评测，差距达标后全量切换
- [ ] 全链路延迟优化 + 吞吐压测

---

## 硬件配置推荐

| 方案 | 配置 | 能同时跑的模型 | 预算 |
|------|------|--------------|------|
| 开发机 | RTX 4090 24GB | BGE-M3 + 1.5B意图 + 7B通用 | ~1.5 万 |
| 推荐 | RTX 6000 Ada 48GB | 上述 + 32B 回答生成 | ~5 万 |
| 企业级 | 双卡 A100 80GB | 全模型全精度 + 并发 | ~15 万+ |

**开发阶段用 RTX 4090 + API 混合方案即可，回答生成暂时挂 API 保证质量。**

---

## 验证方案

1. **单节点验证**：每个 Agent 独立调用，检查输出格式（多标签 JSON、检索文档数、回答引用格式）
2. **路由验证**：输入 6 类测试问题（单意图 / 多意图-independent / 多意图-sequential / 多意图-causal / 投诉升级 / 人工介入），观察 LangGraph 流转路径是否正确
3. **RAG 质量验证**：检索召回率、MRR、人工评判相关性
4. **知识沉淀验证**：模拟一次完整对话 → 确认 Q&A 写入向量库 → 用相似问题验证能被检索到
5. **人工回路验证**：触发 interrupt → 确认挂起 → 输入模拟人工回复 → 确认恢复并重新生成
6. **微调评估**：Subset Accuracy / Hamming Loss / Intent-level F1 / Relations Accuracy / P95 延迟
