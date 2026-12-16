# 简历问答 Python 后端

后端使用 Python、FastAPI、LangChain、FastEmbed 和 FAISS。

在项目根目录运行 ./start.sh 启动服务，默认地址为 http://127.0.0.1:8791。
脚本使用 python/.venv 中的 Python；首次安装参见 python/README.md。

- python/app：接口、模型配置及检索逻辑。
- python/resources/knowledge.tsv：基础知识库。
- python/data：简历资料与向量索引。
- .env：本地模型配置，不提交到版本控制。

聊天接口：POST /api/chat，JSON 请求体包含 question 字段，响应使用 SSE。
更新项目知识说明后，在 python 目录运行 .venv/bin/python -m app.project_notes 重建索引。
