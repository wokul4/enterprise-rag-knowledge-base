# 简历项目经历（按投递岗位微调）

## 企业智能知识库问答系统（RAG）

**技术栈：** Python 3.12、Flask、ChromaDB、Sentence-Transformers、BM25（rank_bm25 + jieba）、加权 RRF、BGE Reranker、DeepSeek API、Docker + NVIDIA CUDA、gunicorn

**项目描述：** 面向企业 PDF 资料的知识库问答系统，解决资料分散、检索靠人工、大模型回答缺少依据的问题。

- 基于 Flask 实现 PDF 知识库应用：单文件/批量上传、逐页文本抽取、500 字切块（80 字重叠）、SHA-256 重复检测、`upload_id` 落盘隔离、文档删除与版本更新（新版本入库成功后再删旧版本，失败回滚）。
- 设计向量检索与 BM25 混合召回：两路各取 Top-10，用加权 RRF（BM25 0.75 / 向量 0.25，k=60）融合，再用 `bge-reranker-base`（GPU fp16）精排取 Top-3；BM25 索引按版本号缓存，避免每次查询重建。
- 增加可靠性层：Reranker 分数门控（无足够证据时停止调用大模型并拒答）、DeepSeek 生成后低温二次证据复核、基于检索元数据的 `[来源：文件名，第X页]` 引用校验，不合法引用直接拦截。
- 产出三个可复现评测脚本：检索质量（Hit@3、Page Recall@3、MRR、门控通过率）、检索性能（分阶段耗时、GPU 显存、不调用大模型）、端到端并发（`/search` 吞吐、P95、失败分类、`nvidia-smi` 采样）。
- 完成 Docker + NVIDIA GPU 部署：`nvidia/cuda:12.6.3` 基础镜像、`requirements-docker.txt` 固定 CUDA 版 PyTorch、compose 挂载 `chroma_db/uploads/model_cache` 并声明 `gpus: all`，gunicorn 单 worker 多线程避免重复加载 GPU 模型。

**实测结果（2026-11-30，单机 RTX 4050 Laptop，非生产环境）：**

- 检索：Hit@3 100%（60/60）、Page Recall@3 100%（60/60）、MRR 0.8917；正向门控通过 60/60，无答案题拒答 6/6；检索平均 119.36 ms、P95 140.63 ms，Reranker 平均 79.48 ms。
- 并发（Docker + DeepSeek 全链路）：10 并发 30/30 成功，1.536 req/s，平均 4.14 s、P95 6.58 s；20 并发 40/40 成功，1.684 req/s，平均 6.71 s、P95 11.41 s。分析结论为瓶颈在外部 API 往返而非本地 GPU。

> 写简历时保留「22 道题 / 17 个文本块 / 单机 / 非生产环境」这些限定，不要把检索指标写成「答案准确率 100%」。

## 一句话版本（简历项目栏）

> 独立完成企业 PDF 知识库 RAG 系统：Flask + ChromaDB + 向量/BM25 混合召回 + 加权 RRF + BGE Reranker + DeepSeek 生成与二次证据复核；自建检索质量、性能与并发评测，完成 Docker + NVIDIA GPU 部署。测试集上 Hit@3 100%、MRR 0.8917，检索 P95 140 ms，10/20 并发全部请求成功。
