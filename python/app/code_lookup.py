"""Project-topic routing only; original source is not read by chat requests."""

import re

TOPICS = (
    r"query.?trace|trace.?id|trace_id|skywalking|调用链|链路图|慢.?span|错误.?span|"
    r"前端详设|frontend.?design|tsign-front-design|详设文档|设计文档|设计交接|"
    r"singpass|vnpt|corpid|认证|签署链路|身份认证|认证回跳|redirect.?uri|怎么实现|如何实现|"
    r"灰度|发布接入|协商起草|合同起草|填写页|合同填写|拖拽落章|印章|必签|选签|低代码物料"
)


def paths_for(question):
    """Keep the existing route signal while ensuring the handler uses notes only."""
    return ["sanitized-project-notes"] if re.search(TOPICS, question, re.I) else None
