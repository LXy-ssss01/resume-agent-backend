"""Embeddings for sanitized project implementation explanations.

Only human-readable descriptions derived from the provided resume and local
project analysis are stored here. Original company source is never persisted
to this vector index or forwarded as model context.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

DATA = Path(__file__).resolve().parents[1] / "data" / "projects"
MODEL = os.getenv("PROJECT_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# These are compact, searchable implementation notes, not source excerpts.
# They combine the user's resume description with behavior verified in the
# supplied project collection where applicable.
NOTES = [
    {
        "id": "esx-query-trace-skill",
        "topics": ["ESX", "query-trace", "traceId", "SkyWalking", "分布式调用链", "慢 span", "错误 span", "链路图", "跨环境查询", "Skill安装", "技能安装", "安装调用", "ESX接入"],
        "text": (
            "query-trace 通过 ESX 的 Skill 安装机制接入：ESX 按 Skill key 准备 Skill，安装到探测到的 AI 工具目录，更新时覆盖已安装版本。"
            "独立安装按 key 安装；研发阶段则由 stage execute 获取节点配置、下载校验并覆盖所需 Skill，把 Skill key 加入节点提示词；stage status 不安装 Skill。"
            "安装产物包含 SKILL.md、scripts、references 和 evals。安装后由宿主刷新 Skill 发现，或 Agent 读取本次安装结果中的 SKILL.md 和必要引用。"
            "安装和执行是两个步骤：Agent 根据名称与描述判断是否匹配用户问题，读取 Skill 说明、提取参数，再通过宿主工具运行查询脚本并整理结果；不是把脚本直接导入大模型。"
            "安装本身不代表立即执行，也不扩大用户授权。该接入方式由用户确认，安装机制依据本机 ESX 文档；未通过远程查询确认当前平台发布状态、具体研发阶段绑定或安装器内部下载校验算法。"

            "query-trace 是 eSign Global 内部研发 Agent 的调用链查询 Skill。用户提供 traceId 后，"
            "流程提取必填 trace_id 和可选 env；没有 traceId 时先要求补充，不猜测。随后由脚本调用"
            "skywalking.trace.query。环境未明确时查询所有环境，各环境相互隔离，单个环境失败不阻断其它环境。"
            "结果聚合为统一结构，包含查询环境、traceId、matches、命中环境数、失败列表、计划及完成环境数和执行失败数；"
            "通过 matches 是否为空区分未命中和执行异常。每条链路摘要包括环境、总耗时、经过的服务、span 数量和错误 span。"
            "默认输出 JSON，也支持 sequence、flowchart、url 和 url-flowchart；图示之外保留文字摘要，帮助定位最慢 span 和错误 span。"
            "该 Skill 负责 SkyWalking trace 查询与展示，不负责 SLS 原始日志查询、告警配置或泛化平台运维。"
            "若链路包含低代码基座且要继续定位业务源码，后续按应用日志 traceId、软件包 key、代码仓库信息继续追踪。"
            "这是对 Skill 工作流的说明，不代表已确认其底层使用特定 Agent 框架或向量检索实现。"
        ),
    },
    {
        "id": "esx-frontend-d内部工程",
        "topics": ["ESX", "前端详设", "frontend-design", "tsign-front-design", "设计文档", "Markdown详设", "前端设计流程", "模块职责", "数据模型", "交互边界"],
        "text": (
            'ESX 前端详设阶段的交付物是设计文档，页面和组件编码属于后续开发阶段。标准产品线的阶段键为 frontend-design，天印为 tsign-front-design。ESX 根据产品线和当前阶段取得节点配置及提示词，准备对应专业 Skill，再由 Agent 结合需求上下文、已有材料和可用工具完成现状分析并产出前端详设。具体模板、文档同步位置及验收要求以本次节点提示词和专业 Skill 为准。详设应说明需求范围、现状与拟改内容、模块和组件职责、数据结构、状态流转、交互与事件传递、接口及提交字段、异常处理和验证方案，为后续开发提供交接依据。分析现状时保留可追溯来源；设计方案应区分已实现能力、计划改动和待确认项，避免把方案描述成已完成实现。这些内容描述 ESX 的阶段编排、提示词和 Skill 协作流程，不代表已确认其底层采用某个特定 Agent 框架。'
        ),
    },
    {
        "id": "international-identity-overview",
        "topics": ["国际站", "第三方身份认证", "TSP", "跨应用联调", "全栈"],
        "text": (
            "国际站按地区接入第三方身份认证服务，覆盖新加坡 Singpass、越南 VNPT 和香港 CorpID。"
            "整体工作包括 PC/H5 发起页认证方式配置、签署人身份信息适配、认证回跳承接、签署提交和结果处理，"
            "并结合高代码应用与低代码物料完成跨应用联调。Singpass 涉及全栈身份认证接入、认证签署链路开发，"
            "以及签署完成后对签名有效性和合规性的验证。VNPT 与 CorpID 涉及认证签署功能、异常流程处理和回归测试。"
        ),
    },
    {
        "id": "singpass-identity-callback",
        "topics": ["Singpass", "新加坡", "身份认证", "OAuth", "PKCE", "回调", "签署人信息"],
        "text": (
            "Singpass 认证由前端认证方式配置和身份信息采集开始。后端初始化认证记录并绑定业务、任务和会话信息；"
            "前端请求授权地址后跳转到 Singpass。用户完成身份授权后，回调处理会校验授权码与错误结果互斥、"
            "state 和 issuer，并核对账号、认证记录、业务任务与会话上下文的一致性；通过后再获取第三方身份信息并保存认证结果。"
            "认证成功时向业务流程返回配置的回跳地址及身份核验结果，前端据此衔接签署。流程将认证与签署请求关联，"
            "签署完成后验证签名有效性与合规性。"
        ),
    },
    {
        "id": "vnpt-auth-sign",
        "topics": ["VNPT", "越南", "SmartCA", "认证", "签署", "回跳", "异常"],
        "text": (
            "VNPT SmartCA 的认证入口由当前 TSP 配置选择。PC 与 H5 页面采集证件类型及证件号码，"
            "前端校验号码非空且为最多 15 位数字，再通过统一授权能力发起服务授权校验，传递 TSP、授权范围、"
            "认证回跳信息、语言和账号标识。认证信息在浏览器会话内复用；认证失败时提示用户完成 VNPT 注册或证书申请。"
            "进入签署后使用统一授权签署流程。H5 会唤起 VNPT SmartCA，提示用户完成签署后返回；签署返回异步任务时继续查询状态，"
            "按剩余文档批次续签，全部完成后更新签署会话状态。相关工作包括认证签署接入、异常流程处理和回归测试。"
        ),
    },
    {
        "id": "corpid-auth-sign",
        "topics": ["CorpID", "香港", "身份认证", "签署", "TSP", "回跳", "异常"],
        "text": (
            "香港 CorpID 作为国际站第三方身份认证服务接入统一 TSP 签署流程。发起侧配置认证方式并适配签署人身份信息，"
            "认证完成后将回跳结果衔接到签署流程，再处理签署提交和结果状态。相关开发覆盖认证签署功能、异常流程处理、"
            "PC/H5 与低代码物料的跨应用联调及回归测试。"
        ),
    },
    {
        "id": "h5-gray-release",
        "topics": ["灰度发布", "灰度流量", "H5", "发布命令", "静态资源", "异步分包", "部署注入", "回滚"],
        "text": (
            "国际站 H5 高代码应用的灰度实现分为构建分组、静态资源隔离和部署环境注入。"
            "构建命令接收灰度分组参数，显式参数优先于环境变量；省略分组时生成普通包。"
            "脚本将分组统一为灰度路径后缀，拒绝无值、重复或非法分组，保留合法的 Vue CLI 参数，默认使用生产模式和固定输出目录。"
            "首屏 HTML 在构建时就引用所属分组的资源目录；应用启动时使用构建注入的同一资源前缀加载异步分包，避免首页和懒加载资源跨组。"
            "普通包和灰度包的资源根路径不同，目录内仍使用应用版本区分产物。构建成功后才把版本资源整理到 CDN 目录，"
            "并在部署目录生成多环境配置；构建失败时不继续生成配置。"
            "部署前脚本按目标环境选出单份配置，生成运行时环境文件，将运行配置注入主 HTML 并生成区域首页变体；"
            "这一步保留构建时确定的资源前缀，环境配置和灰度分组是两个不同维度。"
            "进入灰度后验证首页及异步资源均来自正确分组，并回归签署发起、第三方认证回跳与签署提交。"
            "仓库可确认产物隔离与部署注入，不足以确认发布平台按什么比例或条件分配用户，也不能确认平台回滚操作。"
        ),
    },
    {
        "id": "contract-drafting-workbench",
        "topics": ["协商起草", "合同起草", "协商", "草稿", "邀请成员", "文档修订", "协商记录"],
        "text": (
            "负责协商起草任务管理和文档协商工作台开发。工作台支持草稿创建、协商成员邀请、在线文档修订和协商记录展示；"
            "前端按任务、文件、成员、修订、批注等业务对象组织页面状态与交互，并通过业务接口完成协商数据加载和提交。"
        ),
    },
    {
        "id": "contract-fill-page",
        "topics": ["合同填写", "填写页", "PC", "H5", "任务加载", "文档预览", "控件", "提交校验"],
        "text": (
            '合同填写预览分为填写初始化和纯预览初始化。填写初始化包含首屏预取和后台补齐，先呈现首图再补全模板与控件状态；初始化时不直接进行值的必填校验，提交前再验证。纯预览先获取配置及渲染详情，过滤无阅读或预览权限的文件，全部无权限时进入错误页；按渲染方式选择前端渲染或后端预览，后端模式建立模板列表并优先填充当前文件，切换时加载其他文件。初始化同时处理字体、依赖规则以及配置控制的水印。PC与H5使用不同视图组织文档底稿和控件交互，纯预览不能等同于可编辑填写。'
        ),
    },
    {
        "id": "drag-stamp-placement",
        "topics": ["拖拽落章", "印章", "签署位置", "必签", "选签", "提交规则", "签章"],
        "text": (
            '拖拽控件使用Draggabilly驱动通用拖拽组件。开始时记录位置并生成body下的可视预览副本，保留原节点计算职责以避免侧栏裁剪。释放时按配置使用中心或左下角命中文档目标，优先检查高优先级目标并支持备用目标；骑缝区支持矩形重叠命中。非法落点触发失败事件；合法落点恢复页码，读取页面边界及缩放，把视口坐标还原为文档坐标：横向偏移除以单页缩放与模板缩放的乘积，纵向用页面真实高度减去按总缩放还原的距页顶偏移。成功事件携带页码、坐标和目标信息，填写业务层接收后创建添加控件并清理拖拽状态，结束时移除预览副本。新增控件拖放和已有控件编辑是不同流程，印章的选签提示、指定印章校验及提交规则由业务层另行处理。'
        ),
    },
    {
        "id": "lowcode-cross-app-integration",
        "topics": ["低代码", "物料包", "跨应用", "PC", "H5", "联调", "插件", "复用方式", "复用规则", "高代码", "Vue.use", "loadConfig", "extension point", "扩展点"],
        "text": (
            "低代码物料包复用有两种模式：组件物料以 npm 包提供组件及样式，高代码工程显式导入组件并按需导入对应 CSS，"
            "再通过 Vue.use 注册组件插件；已验证的 H5 例子在统一安装模块集中导入多个 @内部工程 组件包，"
            "随后在 install(Vue) 中逐一注册，避免页面重复安装。另一种模式是平台远程软件包：高代码应用先初始化低代码运行时，"
            "传入 Vue、appKey、语言/i18n、HTTP baseUrl 与请求拦截器等运行配置；需要特定能力时再按配置 key 加载软件包，"
            "通过扩展点名称取得逻辑对象，然后调用其公开方法和设置项。示例流程为 initPlugin(Vue, 配置) → loadConfig(能力 key) →"
            " $esExtensionPointLogic({name: 能力 key}) → 对返回对象执行公开 API（如 setOptions）。"
            "工程接入规则：先确认物料包类型及其 README、package.json、导出入口和版本；按包文档使用默认导出、具名导出或 Vue 插件安装，"
            "不要臆测 API。组件包的 JS 与 CSS 版本应匹配，版本应在依赖清单中锁定并通过统一安装入口注册；"
            "远程物料需先初始化 runtime/plugin-core，传入正确的 appKey、服务 baseUrl、鉴权/业务请求拦截器、语言配置，"
            "再按平台配置标识加载并取扩展点；处理加载失败、配置缺失和能力不可用的降级路径。"
            "区分组件包直接 import 与远程物料运行时加载，不能把两种机制混为一谈；复用边界应明确由物料提供的 UI/可配置能力，"
            "以及由高代码页面负责的业务状态、流程编排、认证回跳和提交处理。修改或升级前核对调用方参数、返回值、生命周期、样式副作用、"
            "多语言及 PC/H5 差异，并进行集成回归。低代码物料包属于项目实现载体和组件体系，可作为项目技术实践描述，"
            "与 Vue、React、TypeScript 等框架技术区分。以上为根据本地工程接入代码整理的脱敏说明，不保存内部源码片段。"
        ),
    },
]


@lru_cache(maxsize=1)
def embedding():
    return TextEmbedding(model_name=MODEL)


def _paths():
    return DATA / "index.faiss", DATA / "notes.json"


def _safe_text(text):
    patterns = [r"\b(import|export|const|function|return|class|public|private|async|await)\b", r"[{};]{2}", r"=>"]
    return sum(bool(re.search(pattern, text)) for pattern in patterns) < 2


def build():
    resume_path = DATA.parent / "resume" / "notes.json"
    resume_notes = json.loads(resume_path.read_text(encoding="utf-8")) if resume_path.exists() else []
    all_notes = NOTES + resume_notes
    if any(not _safe_text(note["text"]) for note in NOTES):
        raise ValueError("Project index accepts sanitized prose only")
    index_path, notes_path = _paths()
    passages = ["主题：" + "、".join(n["topics"]) + "\n" + n["text"] for n in all_notes]
    vectors = np.asarray(
        list(embedding().embed(["passage: " + p for p in passages])), dtype=np.float32
    )
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    DATA.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path.with_suffix(".faiss.tmp")))
    notes_path.with_suffix(".json.tmp").write_text(
        json.dumps({"model": MODEL, "notes": all_notes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(index_path.with_suffix(".faiss.tmp"), index_path)
    os.replace(notes_path.with_suffix(".json.tmp"), notes_path)
    return len(all_notes)


def search(question, limit=5):
    index_path, notes_path = _paths()
    metadata = json.loads(notes_path.read_text(encoding="utf-8"))
    if metadata.get("model") != MODEL:
        raise ValueError("Project notes embedding model changed; rebuild required")
    notes = metadata.get("notes", [])
    if not notes or any(not _safe_text(note.get("text", "")) for note in notes):
        raise ValueError("Project index contains content outside sanitized prose")
    index = faiss.read_index(str(index_path))
    if index.ntotal != len(notes):
        raise ValueError("Project note metadata does not match index")
    query = np.asarray(list(embedding().query_embed(["query: " + question])), dtype=np.float32)
    faiss.normalize_L2(query)
    scores, ids = index.search(query, min(len(notes), max(limit * 2, 8)))
    q = question.lower()
    explicit_ids = set()
    if re.search(r"query.?trace|trace.?id|trace_id|调用链|链路图|skywalking|span", q, re.I):
        explicit_ids.add("esx-query-trace-skill")
    if re.search(r"前端详设|frontend.?design|tsign-front-design|详设文档|设计文档|设计交接", q, re.I):
        explicit_ids.add("esx-frontend-d内部工程")
    if re.search(r"singpass|新加坡", q):
        explicit_ids.add("singpass-identity-callback")
    if re.search(r"\bvnpt\b|越南", q):
        explicit_ids.add("vnpt-auth-sign")
    if re.search(r"corpid|corp.?id|香港", q):
        explicit_ids.add("corpid-auth-sign")
    if re.search(r"灰度|灰度发布|灰度流量", q):
        explicit_ids.add("h5-gray-release")
    if re.search(r"协商起草|合同起草|草稿|协商工作台", q):
        explicit_ids.add("contract-drafting-workbench")
    if re.search(r"合同填写|填写页|填签", q):
        explicit_ids.add("contract-fill-page")
    if re.search(r"拖拽控件|拖动控件|拖拽落章|落章|拖拽.*印章|印章.*拖拽|必签|选签", q):
        explicit_ids.add("drag-stamp-placement")
    if re.search(r"低代码|物料包|跨应用联调", q):
        explicit_ids.add("lowcode-cross-app-integration")
    if len(explicit_ids) == 1:
        only_id = next(iter(explicit_ids))
        if only_id in {"singpass-identity-callback", "vnpt-auth-sign", "corpid-auth-sign"}:
            explicit_ids.add("international-identity-overview")
    elif len(explicit_ids) > 1 and explicit_ids & {
        "singpass-identity-callback", "vnpt-auth-sign", "corpid-auth-sign"
    }:
        explicit_ids.add("international-identity-overview")
    ranked = []
    for idx, score in zip(ids[0], scores[0]):
        if idx < 0:
            continue
        note = notes[int(idx)]
        if explicit_ids and note["id"] not in explicit_ids:
            continue
        alias_hits = sum(1 for alias in note["topics"] if alias.lower() in q)
        lexical_hits = sum(1 for term in re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]{2,}", q)
                           if term in note["text"].lower() or term in " ".join(note["topics"]).lower())
        combined = float(score) + min(alias_hits, 4) * 0.12 + min(lexical_hits, 5) * 0.025
        ranked.append((combined, note))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [note for score, note in ranked[:limit] if score >= 0.18]


if __name__ == "__main__":
    print(f"Indexed {build()} sanitized project notes")
