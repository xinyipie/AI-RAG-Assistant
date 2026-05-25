# AI-RAG-Assistant

基于 **FastAPI + LangChain + ChromaDB + 通义千问** 的企业知识库 RAG 问答系统。项目支持上传 PDF/TXT 文档，自动完成清洗、增强切片、向量化、混合检索、RRF 融合排序，并在回答中返回可核验的引用来源。

这个项目适合作为 RAG 应用开发、LLM 工程化、文档问答系统和后端 API 能力的作品集展示。

## 界面预览

![AI RAG 知识库助手界面预览](docs/assets/rag-demo.jpg)

## 项目亮点

- **完整 RAG 链路**：文档上传、解析、切片、向量入库、检索、上下文组装、LLM 回答、前端展示。
- **增强文档切片**：清洗页码/空行等噪声，使用适合中文文档的分隔符和重叠窗口，减少语义断裂。
- **Metadata 溯源**：每个 chunk 写入文件名、页码、文档类型、chunk ID，支持答案引用和后续权限/过滤扩展。
- **轻量混合检索**：结合 Chroma 向量召回与本地关键词召回，再通过 RRF 融合排序，兼顾语义问题和精确术语查询。
- **引用来源展示**：后端返回 `sources`，前端展示文档名和页码，降低 RAG 幻觉风险。
- **Windows 友好更新**：使用 Chroma `delete(ids=...)` 清理旧数据，避免直接删除数据库目录导致文件锁问题。
- **可测试核心逻辑**：将清洗、metadata、RRF、上下文组装抽到 `rag_utils.py`，并提供单元测试。

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 后端 API | FastAPI, Uvicorn |
| RAG 编排 | LangChain |
| 向量数据库 | ChromaDB |
| Embedding | DashScope `text-embedding-v2` |
| LLM | 通义千问 OpenAI Compatible API |
| 文档解析 | PyPDFLoader, TextLoader |
| 前端 | HTML, CSS, Vanilla JavaScript |
| 测试 | Python unittest |

## 系统架构

```text
用户上传 PDF/TXT
      |
      v
FastAPI /upload
      |
      v
文档解析 -> 文本清洗 -> 中文友好重叠切片 -> metadata 增强
      |
      v
DashScope Embedding -> ChromaDB 持久化索引

用户提问
      |
      v
FastAPI /chat
      |
      v
向量召回 + 关键词召回
      |
      v
RRF 融合排序 -> 去重与上下文组装 -> 通义千问生成回答
      |
      v
返回 answer + sources，前端展示引用来源
```

## 项目结构

```text
my_rag_project/
├── 04_app.py              # FastAPI 后端入口
├── rag_utils.py           # 文档清洗、切片增强、混合检索、引用组装
├── index.html             # 原生 JS 前端页面
├── tests/
│   └── test_rag_utils.py  # 核心 RAG 工具函数测试
├── knowledge.txt          # 示例知识文本
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
├── .gitignore             # Git 忽略规则
├── LICENSE                # Apache 2.0
└── README.md
```

## 快速开始

### 1. 创建环境

```bash
python -m venv venv
```

Windows:

```bash
.\venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，填入 DashScope API Key：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

### 4. 启动服务

```bash
python 04_app.py
```

服务启动后：

- API 文档：http://127.0.0.1:8000/docs
- 前端页面：直接用浏览器打开 `index.html`

## API 说明

### 上传文档

`POST /upload`

表单字段：

- `file`: `.pdf` 或 `.txt`

返回示例：

```json
{
  "message": "文档 policy.pdf 已成功上传并更新索引，共生成 12 个片段",
  "chunks": 12,
  "doc_type": "pdf"
}
```

### 文档问答

`POST /chat`

表单字段：

- `question`: 用户问题

返回示例：

```json
{
  "reply": "费用报销需要直属主管审批 [1]。",
  "sources": [
    {
      "id": 1,
      "source": "policy.pdf",
      "page": 4
    }
  ]
}
```

## 测试

```bash
python -m unittest tests.test_rag_utils -v
python -m py_compile 04_app.py rag_utils.py
```

当前测试覆盖：

- 文本清洗
- chunk metadata 生成
- RRF 融合排序
- 上下文去重与引用格式

## 已实现的 RAG 优化

### 1. 文档解析与切片优化

- 上传后清理重复空行、页码等常见噪声。
- 使用 `RecursiveCharacterTextSplitter`，优先按段落、换行、中文句号、分号等边界切片。
- 默认 `chunk_size=800`、`chunk_overlap=120`，兼顾长文档上下文和检索粒度。

### 2. Metadata 增强

每个 chunk 保留：

- `source`: 原始文件名
- `page`: PDF 页码
- `chunk_index`: chunk 序号
- `chunk_id`: 稳定片段 ID
- `doc_type`: 文档类型
- `content_type`: 内容类型

这些字段可继续扩展为权限控制、按文档类型过滤、按时间排序等企业级能力。

### 3. 混合检索与 RRF 融合

问答阶段同时执行：

- Chroma 向量召回：适合语义相似问题。
- 本地关键词召回：适合编号、金额、日期、术语等精确查询。
- RRF 融合排序：降低单一路径漏召回风险。

### 4. 引用溯源

进入 LLM 前会将上下文格式化为带编号的引用块：

```text
[1] 来源: policy.pdf, 第 4 页
费用报销需要直属主管审批。
```

模型回答后，前端同步展示来源列表，方便用户核验答案依据。

## 后续优化方向

- 引入 Cross-Encoder 或 BGE Reranker 做二阶段重排序。
- 支持按文档名、页码、文档类型进行 metadata filter。
- 增加 PDF 表格结构化解析，将表格转为 Markdown/JSON。
- 增加 Query Rewrite，对用户问题进行关键词扩展和复杂问题拆解。
- 增加评估集，统计 Recall@K、MRR、引用准确率和无答案识别能力。
- 将前端升级为 React/Vue，并增加上传历史和知识库管理页面。

## 工程能力体现

这个项目重点展示了从原型 RAG 到可维护应用的工程化过程：

- 将文档清洗、切片增强、混合检索、RRF 融合和引用组装拆分为独立工具模块，降低后端接口复杂度。
- 针对 PDF 文档语义断裂、精确术语召回不足、答案缺少来源等常见 RAG 问题进行定向优化。
- 为核心检索逻辑补充单元测试，覆盖文本清洗、metadata 生成、融合排序和上下文引用格式。
- 保留清晰的后续演进方向，便于继续扩展重排序、Query Rewrite、表格解析和评估体系。

## License

Apache License 2.0
