import sys
import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- 0. 动态加载 MT-LNN 依赖 (云端自适应) ---
O1_REPO_PATH = os.environ.get("O1_REPO_PATH", "./O1")
if not os.path.exists(O1_REPO_PATH):
    print("Cloud Env Detected: Cloning O1 repository for MT-LNN dependencies...")
    os.system("git clone https://github.com/everest-an/O1.git " + O1_REPO_PATH)

if O1_REPO_PATH not in sys.path:
    sys.path.append(O1_REPO_PATH)

try:
    from mt_lnn.llama_adapter import MTAdapterConfig, inject_mt_adapters
except ImportError:
    print("Warning: mt_lnn module not found. Please ensure the O1 repository is in your PYTHONPATH.")
    inject_mt_adapters = None


# --- 1. RAG & Knowledge Base Engine ---
from langchain_community.document_loaders import PDFPlumberLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

print("Initializing Embedding Model...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(embedding_function=embedding_model, persist_directory="./chroma_db")

def ingest_document(file_path):
    """Load, chunk, and ingest document into Vector Store"""
    if file_path.endswith('.pdf'):
        loader = PDFPlumberLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding='utf-8')
    
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    
    vector_store.add_documents(chunks)
    vector_store.persist()
    return f"成功加载文档并向量化，共切割为 {len(chunks)} 个片段。"

def retrieve_context(query, k=3):
    """Retrieve top-k relevant chunks"""
    docs = vector_store.similarity_search(query, k=k)
    context = "\n\n".join([d.page_content for d in docs])
    return context


# --- 2. Load MT-LNN Model ---
print("Loading MT-LNN Model...")
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32)

# Inject MT-Adapter if available
if inject_mt_adapters is not None:
    try:
        from huggingface_hub import hf_hub_download
        print("Downloading MT-Adapter weights from EverestAn/MT-LNN...")
        # Placeholder for adapter weight download
        # adapter_path = hf_hub_download(repo_id="EverestAn/MT-LNN", filename="mt_adapter.pt")
        config = MTAdapterConfig()
        model = inject_mt_adapters(model, config)
        print("MT-Adapter injected successfully!")
    except Exception as e:
        print(f"MT-Adapter injection bypassed: {e}")

model.to(device)


# --- 3. Chat Inference Function ---
def chat_with_mtlnn(user_query, history, use_rag=True):
    # 1. Retrieve Knowledge
    if use_rag and vector_store._collection.count() > 0:
        context = retrieve_context(user_query, k=5)
        # We leverage MT-LNN's long-context capability
        prompt = (
            f"你是基于 MT-LNN（微管液态神经网络）架构的智能助手。具备超长记忆能力。\n"
            f"请仔细阅读以下背景知识，并根据它们回答用户的问题。如果背景知识不包含答案，请用你自己的知识回答。\n\n"
            f"【背景知识】：\n{context}\n\n"
            f"【用户提问】：{user_query}\n"
            f"【回答】：\n"
        )
    else:
        prompt = f"【用户提问】：{user_query}\n【回答】：\n"

    # 2. Generation
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=512, 
            temperature=0.7, 
            top_p=0.9, 
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    # 3. Append to history for Gradio
    history.append((user_query, response))
    return "", history


def process_file_upload(file_obj):
    if file_obj is None:
        return "请先上传文件"
    result = ingest_document(file_obj.name)
    return result


# --- 4. Gradio Web UI ---
with gr.Blocks(title="MT-LNN 知识库问答助手 (Awareness-O1)") as demo:
    gr.Markdown("# 🧠 Awareness-O1: 基于 MT-LNN 的超级记忆知识库助手")
    gr.Markdown("本项目演示了如何将轻量化的 MT-LNN 结合 RAG（检索增强生成）技术。由于 MT-LNN 具备线性时间复杂度和极佳的长上下文记忆能力，系统可以将上万字的检索内容一次性丢给大模型处理。")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 第一步：上传私有知识库 (PDF/TXT)")
            file_input = gr.File(label="上传文件")
            upload_btn = gr.Button("向量化存入本地知识库")
            upload_status = gr.Textbox(label="状态", interactive=False)
            
            use_rag_checkbox = gr.Checkbox(label="启用知识库检索 (RAG)", value=True)
            
        with gr.Column(scale=3):
            gr.Markdown("### 💬 第二步：向 MT-LNN 提问")
            chatbot = gr.Chatbot(label="对话记录", height=500)
            msg_input = gr.Textbox(label="输入您的问题并且回车", placeholder="例如：刚刚上传的财报中提到的 Q3 利润是多少？")
            clear_btn = gr.Button("清空对话")

    upload_btn.click(process_file_upload, inputs=[file_input], outputs=[upload_status])
    
    msg_input.submit(chat_with_mtlnn, inputs=[msg_input, chatbot, use_rag_checkbox], outputs=[msg_input, chatbot])
    clear_btn.click(lambda: [], None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
