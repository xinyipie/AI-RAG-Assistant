import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader, PyPDFLoader # 导入 PDF 加载器
from rag_utils import (
    docs_from_vectorstore_snapshot,
    format_context,
    keyword_search,
    reciprocal_rank_fusion,
    split_documents_with_metadata,
)

load_dotenv()
app = FastAPI()

# 允许本地开发跨域（重要！）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 核心组件初始化 ---
api_key = os.getenv("DASHSCOPE_API_KEY")
embeddings = DashScopeEmbeddings(model="text-embedding-v2", dashscope_api_key=api_key)
llm = ChatOpenAI(
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0
)

# 默认加载现有的 db 文件夹
vectorstore = None
if os.path.exists("db"):
    vectorstore = Chroma(persist_directory="db", embedding_function=embeddings)

# --- 接口 1：上传文档并重建索引 ---
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vectorstore
    # 1. 保存上传文件到临时目录
    temp_file = f"temp_{file.filename}"
    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # 2. 根据文件后缀选择不同的加载器
        if file.filename.lower().endswith(".pdf"):
            print(f"检测到 PDF 文件，正在解析: {file.filename}")
            loader = PyPDFLoader(temp_file)
        elif file.filename.lower().endswith(".txt"):
            print(f"检测到 TXT 文件，正在解析: {file.filename}")
            loader = TextLoader(temp_file, encoding="utf-8")
        else:
            return {"message": "目前仅支持 .txt 或 .pdf 格式！"}

        # 3. 读取、清洗、切分，并写入可溯源 metadata
        docs = loader.load()
        doc_type = file.filename.rsplit(".", 1)[-1].lower()
        splits = split_documents_with_metadata(docs, file.filename, doc_type)
        
        # 4. 更新向量数据库数据
        if vectorstore is not None:
            all_ids = vectorstore.get()['ids']
            if all_ids:
                vectorstore.delete(ids=all_ids)
            vectorstore.add_documents(
                documents=splits,
                ids=[doc.metadata["chunk_id"] for doc in splits],
            )
        else:
            vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=embeddings, 
                persist_directory="db",
                ids=[doc.metadata["chunk_id"] for doc in splits],
            )
        
        return {
            "message": f"文档 {file.filename} 已成功上传并更新索引，共生成 {len(splits)} 个片段",
            "chunks": len(splits),
            "doc_type": doc_type,
        }
    
    except Exception as e:
        print(f"解析出错: {e}")
        return {"message": f"解析文件失败: {str(e)}"}
    
    finally:
        # 确保无论成功失败，都尝试删除临时文件
        if os.path.exists(temp_file):
            os.remove(temp_file)


# --- 接口 2：RAG 问答 ---
@app.post("/chat")
async def chat(question: str = Form(...)):
    if not vectorstore:
        return {"reply": "请先上传知识库文档！"}
    
    template = """你是严谨的企业知识库问答助手。请仅根据背景资料回答问题。
如果背景资料中没有答案，请明确说明“资料中未找到相关信息”，不要编造。
回答要简洁，并尽量在关键结论后标注引用编号，例如 [1]。

背景资料：
{context}

问题：{question}
回答："""
    prompt = ChatPromptTemplate.from_template(template)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    vector_docs = retriever.invoke(question)
    all_docs = docs_from_vectorstore_snapshot(vectorstore.get())
    keyword_docs = keyword_search(question, all_docs, top_k=8)
    selected_docs = reciprocal_rank_fusion([vector_docs, keyword_docs], top_k=6)
    context, sources = format_context(selected_docs)

    if not context:
        return {"reply": "资料中未找到相关信息。", "sources": []}

    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "question": question})
    return {"reply": response, "sources": sources}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
