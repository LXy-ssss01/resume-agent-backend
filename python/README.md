# Python 简历问答后端

使用 Python 3.11+、FastAPI、LangChain 和 LangChain OpenAI。基础知识库位于 resources/knowledge.tsv。

```sh
cd ~/Desktop/resume-agent-backend/python
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8791
```

默认优先读取项目根目录 `.env` 中的 DEEPSEEK_API_KEY 和 DEEPSEEK_BASE_URL，模型默认使用 deepseek-chat；可用 DEEPSEEK_MODEL 覆盖。LLM_MODEL、LLM_BASE_URL、LLM_API_KEY 环境变量优先级最高。未配置完整时回退到 Codex 本机配置。服务仅供本机开发使用。

POST /api/chat 请求体为 {"question":"你叫什么"}，通过 SSE 返回流式回答。

项目实现问答使用脱敏后的说明文本建立 FastEmbed 与 FAISS 向量索引，不把公司原始源码写入向量库，也不会把源码片段发送给模型。索引覆盖 Singpass、VNPT、CorpID、H5 灰度发布、协商起草工作台、合同填写页、拖拽落章和低代码跨应用联调。首次构建或更新说明后运行 `.venv/bin/python -m app.project_notes`；索引保存在 `python/data/projects`，该目录已加入 Git 忽略规则。
