# GitHub 发布步骤（Windows）

> 本文假设你已经进入 `enterprise-rag-github` 仓库根目录。仓库尚未 push，公开发布前请先完成下面的安全检查。

## 0. 先确认工具链

```powershell
git --version
gh --version
gh auth status
```

本机当前情况：`git` 已安装（2.47.1）；`gh` 未加入 PATH，需要先安装或使用完整路径（见第 4 节）。

## 1. 发布前安全检查

```powershell
cd path\to\enterprise-rag-github   # 换成你的仓库根目录
git status --short
```

必须满足：

- 不出现 `.env`、`uploads/`、`chroma_db/`、`model_cache/`、`.venv/`；
- 不出现 `test_cases.json`、`concurrency_questions.json`、`results/`、`rag_*.csv`、`rag_*.json`；
- 不出现真实企业 PDF、内部制度原文、个人问答记录；
- `docs/screenshots/` 里的截图确认可以公开（文档名、答案内容是否敏感）。

再扫一遍硬编码密钥：

```powershell
git grep -n -I -E "sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}" -- . ":!*.md"
```

如果没有输出，说明没有明显的 Key 泄漏。

## 2. 初始化仓库并提交

```powershell
cd path\to\enterprise-rag-github   # 换成你的仓库根目录
git init
git add .
git status
git commit -m "feat: enterprise RAG knowledge base with hybrid retrieval and Docker deployment"
git branch -M main
```

如果 `git status` 里出现不该提交的文件，先停下来修 `.gitignore`，不要直接 `git add -f`。

## 3. 在 GitHub 创建仓库

仓库名建议：`enterprise-rag-knowledge-base`

描述（直接复制）：

```
An enterprise knowledge base RAG system built with Flask, ChromaDB, hybrid retrieval, weighted RRF, BGE Reranker and DeepSeek API.
```

Topics 建议（GitHub 仓库页 → About → 齿轮）：

```
rag, llm, flask, chromadb, bm25, rrf, reranker, deepseek, sentence-transformers, docker, nvidia-gpu, python
```

创建时**不要**勾选初始化 README / .gitignore / License，保持空仓库。

## 4. 安装并登录 GitHub CLI（二选一）

**方式 A：winget（推荐）**

```powershell
winget install --id GitHub.cli -e
```

安装后重开终端，再执行：

```powershell
gh auth login
```

选择 `GitHub.com` → `HTTPS` → `Login with a web browser`，浏览器里输入终端显示的一次性代码即可。**全程不需要把密码或 Token 发给任何人，也不要粘贴到聊天窗口。**

**方式 B：scoop**

```powershell
scoop install gh
gh auth login
```

**方式 C：不装 gh，纯 git**

在 GitHub 网页手动创建空仓库，然后：

```powershell
git remote add origin https://github.com/<你的用户名>/enterprise-rag-knowledge-base.git
git push -u origin main
```

首次 push 会弹出浏览器授权（Git Credential Manager），同样不需要手动提供密码。

## 5. 用 gh 创建并推送（需要你本人确认后再执行）

```powershell
gh repo create enterprise-rag-knowledge-base --public --source=. --remote=origin --push --description "An enterprise knowledge base RAG system built with Flask, ChromaDB, hybrid retrieval, weighted RRF, BGE Reranker and DeepSeek API."
```

如果先建私有仓库验证，把 `--public` 换成 `--private`，确认无误后再在网页上改为 Public。

推送后补 Topics：

```powershell
gh repo edit --add-topic rag,llm,flask,chromadb,bm25,rrf,reranker,deepseek,sentence-transformers,docker,nvidia-gpu,python
```

## 6. 推送后验证

```powershell
gh repo view --web
```

检查：

1. README 首屏能正常渲染，两张截图能显示；
2. `evaluation/results/` 里只有 4 个脱敏 JSON；
3. 仓库文件列表没有 `.env`、PDF、数据库目录；
4. Actions 没有报错（本项目未配置 CI，可忽略）。

## 7. 常见问题

| 现象 | 处理 |
| --- | --- |
| `gh: command not found` | gh 未装或未进 PATH，重开终端；或用 `C:\Program Files\GitHub CLI\gh.exe` 全路径 |
| `remote origin already exists` | `git remote set-url origin <新地址>` |
| push 被拒（non-fast-forward） | 空仓库不应出现；若已初始化 README，先 `git pull --rebase origin main` |
| 误提交了 `.env` | 立即轮换 API Key，再用 `git filter-repo` 清理历史；不要只删文件了事 |
| 截图涉及内部文档 | 换成本地示例 PDF 重新截图，或在图片上打码后再提交 |
