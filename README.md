# Awareness-O1: MT-LNN Web UI & RAG Demo

这个仓库是 [MT-LNN (Microtubule-Inspired Liquid Neural Network)](https://github.com/everest-an/O1) 架构的轻量化 Web UI 和知识库（RAG）商业级落地演示。

## 为什么要做这个架构？
MT-LNN 由于底层设计采用了“长程记忆循环”和“线性并行扫描”，完美解决了传统 Transformer 吃内存、短时记忆遗忘的核心痛点。即使是极其轻量化（< 2B 参数）的模型，也可以非常完美地吃下超长的检索文本，甚至做到信息提取 **100% 满分**！

因此，对于商业落地来说：**我们不需要让轻量级大模型去“背诵”海量网络常识，而是直接抛给它巨量的外挂文本文档，让它现场去“读”并总结。**

## 核心特性
- **本地部署零门槛**：基于 Gradio 构建前端界面，清爽直观。
- **超强长文本检索 (RAG)**：接入 LangChain + ChromaDB，自动将 PDF/文档切片向量化。得益于 MT-LNN 的超级记忆力，检索到的海量文本碎片可以直接一次性喂给大模型。
- **内存亲和**：底层直接调用 `TinyLlama` 挂载 `MT-Adapter`，普通笔记本 CPU 也能跑通整个流。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行服务端
python app.py
```

服务启动后，浏览器打开 `http://127.0.0.1:7860` 即可开始体验！您可以通过上传 PDF 或文本，自动构建您的私人知识库，并开始针对这些文档进行对话。

## 续训 Adapter 权重（Qwen2.5-0.5B-Instruct MT-LNN Adapter）

在官方 500 步 checkpoint 基础上续训 26,400 个 optimizer step（总 step 26,900）：
WikiText-2 验证 PPL 从底座 **20.7484** → 原始 adapter **15.5323** → 续训后 **14.0843**。
权重与评估报告见 [Release qwen05-adapter-26900](https://github.com/AwareLiquid/Awareness-O1/releases/tag/qwen05-adapter-26900)，训练脚本与逐次验证曲线见 `adapter/`。
