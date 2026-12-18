# project_pdfs_RAG

面向大量 PDF 的企业级 RAG 问答系统。

## 设计要点

- **统一语料索引**：所有 PDF 切块后写入同一个 `storage/corpus/` 索引，通过 metadata 区分文档。
- **预计算摘要**：摄取时为每个 PDF 生成并缓存摘要到 `storage/summaries/`。
- **固定能力工具**：工具固定为 `hybrid_search`、`get_document_summary`、`compare_documents`、`list_documents`、`metadata_lookup`。
- **查询路由**：简单问题直接检索，摘要问题读取缓存，比较问题一次合成，复杂问题才进入 Agent。
- **问题改写**：路由前统一注入当前日期和通用相对时间解释规则，让模型自行解析“去年 / 上月 / 近三年 / 同期”等表达，不依赖固定词表，也不把文档里的“比上年”误当成用户问的“去年”。
- **混合检索与重排**：`VectorIndexRetriever` + `BM25Retriever` + `QueryFusionRetriever`，使用 SiliconFlow `BAAI/bge-reranker-v2-m3` 重排。
- **配置安全**：所有 Key 从环境变量或 `.env` 读取，代码不硬编码密钥。
- **服务化**：FastAPI 提供 `/health`、`/documents` 和 `/ask`；CLI 提供 `ingest` / `ask` / `serve`。

## 目录结构

```text
project_pdfs_RAG/
├── data/pdfs/                  # 放入待检索 PDF (注: 此外还有 Questions/期望回答/实际测试回答等文件)
├── storage/
│   ├── corpus/                # 统一语料索引
│   ├── summaries/             # 预计算摘要
│   └── corpus_manifest.json   # 文档清单
├── src/
│   ├── config.py              # 配置
│   ├── logging_conf.py        # 日志
│   ├── models.py              # LLM / Embedding
│   ├── reranker.py            # BGE Reranker
│   ├── corpus.py              # 统一索引与摘要摄取
│   ├── summary_store.py       # 摘要缓存
│   ├── tools.py               # 固定能力型工具
│   ├── router.py              # 查询路由
│   ├── rewriter.py            # 问题改写与相对时间解析
│   ├── service.py             # 问答服务
│   ├── api.py                 # FastAPI
│   └── cli.py                 # 命令行入口
├── .env.example
└── requirements.txt
```

## 快速开始

### 1. 准备环境

```powershell
cd project_pdfs_RAG/
cp .env.example .env
# 编辑 .env，填入 RAG_EMBED_API_KEY / RAG_CHAT_API_KEY / RAG_RERANK_API_KEY。
```

把 PDF 放到 `data/pdfs/` 下，可递归子目录。

### 2. 构建统一索引和摘要

```powershell
$python -m src.cli ingest
```

强制重建：

```powershell
$python -m src.cli ingest --force
```

### 3. 单题问答

```powershell
$python -m src.cli ask --question "What is LoftQ?"
```

输出中的 `Route` 表示本次实际走的链路。


## 查询路由

| 路由 | 触发 | 处理 |
|---|---|---|
| `direct` | 普通事实问题 | 直接混合检索 + 重排 + 合成，不经 Agent |
| `summary` | 摘要/总结/概述 | 读取预计算摘要 |
| `comparison` | 比较/对比/多个文档名 | 服务端一次性多文档检索 + 单次合成 |
| `agent` | 复杂分析或多步问题 | 调用固定能力型工具的 FunctionAgent |

## 常用配置

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RAG_EMBED_MODEL` | `BAAI/bge-m3` | 嵌入模型 |
| `RAG_CHAT_MODEL` | `deepseek-flash` | 对话/工具调用模型 |
| `RAG_CHAT_TIMEOUT` | `20` | 单次 LLM 请求超时 |
| `RAG_CHAT_MAX_RETRIES` | `1` | LLM 重试次数 |
| `RAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | SiliconFlow 重排模型 |
| `RAG_RERANK_ENDPOINT` | `https://api.siliconflow.cn/v1/rerank` | rerank 完整 endpoint |
| `RAG_RERANK_TOP_N` | `3` | 重排后保留节点数 |
| `RAG_VECTOR_TOP_K` | `10` | 向量召回数 |
| `RAG_BM25_TOP_K` | `10` | BM25 召回数 |
| `RAG_FUSION_TOP_K` | `10` | 融合后节点数 |
| `RAG_AGENT_MAX_ITERATIONS` | `5` | Agent 最大轮数 |
| `RAG_AGENT_TIMEOUT` | `180` | Agent 整体超时（秒） |
| `RAG_CORPUS_DIR` | `storage/corpus` | 统一语料索引目录 |
| `RAG_SUMMARIES_DIR` | `storage/summaries` | 预计算摘要目录 |
| `RAG_CORPUS_MANIFEST` | `storage/corpus_manifest.json` | 文档清单 |
| `RAG_SUMMARY_MAX_CHUNKS` | `12` | 摄取时生成摘要使用的最大 chunk 数 |
| `RAG_DIRECT_TOP_K` | `8` | 事实问答直接检索的证据数 |
| `RAG_COMPARE_TOP_K_PER_DOC` | `5` | 比较问题时每篇文档取多少证据 |
| `RAG_ENABLE_ROUTER` | `true` | 是否启用查询路由 |

> 新增或删除 PDF 后需要重新执行 `ingest`。仅更换 rerank 模型不需要重建索引。


