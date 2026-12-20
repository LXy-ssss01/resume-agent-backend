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
            (
            "query-trace 按用户确认的 ESX Skill 安装方式接入，以下流程依据本机 ESX 安装说明及已安装 query-trace 文件进行静态分析。研发阶段通过 stage execute 获取 Agent 节点配置，重新下载、校验并覆盖同名 Skill，将 Skill key 加到节点提示词前；stage status 只查询状态与提示词。独立安装使用 plugins install，需求关联仅使用显式传入的需求标识。本地文档说明 stage execute 不生成或读取安装收据，也不输出本地安装路径；不能假设每种安装入口都返回安装路径。具体下载来源、校验算法及平台当前绑定关系未做远程验证。"
            "本机已安装的 query-trace 包包含 SKILL.md、scripts、references 和 evals。SKILL.md 以名称、描述、版本说明技能用途，正文描述触发条件、参数提取、脚本契约和失败处理；scripts 保存执行逻辑，references 保存补充说明，evals 保存触发与执行样例。安装后宿主优先刷新 Skill 发现机制，Agent 根据名称和描述匹配用户意图，读取当前版本 SKILL.md 及必要引用。无刷新机制时依据本次可确定的目录读取；材料缺失时不猜测历史路径。安装完成只代表能力准备完成，具体业务执行还取决于用户授权与任务参数。"
            "实际调用链为用户给出 traceId 与查询意图，宿主 Agent 匹配 query-trace，读取说明，提取必填 trace_id 和可选 env，通过宿主工具运行 Python 查询脚本。脚本调用同包的网关适配模块，该模块使用 subprocess 启动 esx api call，携带 action、params 和本次请求关联标识，借用 ESX 登录会话访问 AI 网关；此处属于 CLI 子进程与网关 action 调用，不能仅凭 Skill 名称声称采用 MCP 或原生 Function Calling。网关地址与认证由 ESX 管理。脚本处理子进程超时、命令缺失、空输出、非法 JSON 以及业务错误。"
            "query-trace 查询的 action 为 skywalking.trace.query。未提供 traceId 时要求补充；未明确环境时依次查询全部支持环境，单环境失败继续处理其他环境。统一结果包含 matches、命中环境数、计划及完成环境数、失败信息与执行失败数；matches 为空用于判定未命中，还需结合执行失败字段区分查询异常。每条链路提供环境、总耗时、服务、span 数量及错误 span。默认 JSON，也支持时序图、流程图与图示链接，供 Agent 组织摘要并说明慢 span 和错误 span。"
            "职责划分为 ESX 准备 Skill、提供认证和网关入口，宿主 Agent 理解意图、阅读说明、选择并调用工具，Python 脚本负责参数处理、查询聚合及格式化，远端服务返回实际 trace 数据。Skill 文件本身不会主动运行。该调用机制无法证明 ESX 底层使用 LangChain、LangGraph、RAG 或 ReAct。query-trace 聚焦调用链查询与展示，SLS 原始日志检索属于其他能力。本次分析与知识入库仅进行文件读取和本地向量化，没有执行 ESX 命令、查询脚本、认证、安装、更新或上报。入库保存脱敏原理，不保存源代码、真实网关地址、凭据或内部文件路径。"
        )
        ),
    },
    {
        "id": "esx-frontend-d内部工程",
        "topics": ["ESX", "前端详设", "frontend-design", "tsign-front-design", "设计文档", "Markdown详设", "前端设计流程", "模块职责", "数据模型", "交互边界"],
        "text": (
            (
            "ESX 前端详设由阶段编排、专业 Skill、宿主 Agent 和代码读取工具协作完成。用户提出任务后，宿主识别需求上下文、产品线、目标工程和前端详设阶段。阶段状态查询返回当前状态与下一步提示词；阶段执行入口取得当前发布的节点配置，下载、校验并覆盖对应 Skill，将 Skill 标识组合到节点提示词中。宿主读取 Skill 说明和必要引用，结合需求材料与本地工程开展设计。标准阶段标识为 frontend-design，另一产品线使用 tsign-front-design。\n"
            "职责与调用链为：用户提出详设任务，宿主 Agent 识别上下文，通过 ESX CLI 获取阶段信息和配置，准备前端详设 Skill，再用宿主文件搜索、源码读取及文件写入工具完成分析和文档生成。节点提示词约定本次目标、交付位置和完成条件；专业 Skill 提供分析方法、执行步骤及文档规范；需求材料提供业务目标与验收条件；本地代码提供现有模块、接口和复用能力；LLM 综合工具返回内容组织设计。具体阶段步骤、工具选择和验收要求由当次节点配置及专业 Skill 决定。\n"
            "源码分析按六步组织：确定需求范围和适用场景；查找路由、页面、按钮及公共组件等入口；追踪组件输入输出、页面状态、共享状态与接口字段；梳理初始化、编辑、确认、取消、保存及回填链路；整理校验、权限、历史数据兼容和失败恢复；形成覆盖多入口、正常流程和异常分支的验证方案。分析组件时沿父页面输入、组件初始化、用户操作、事件输出、父页面回写和最终提交逐层追踪，连接交互、状态与接口。\n"
            "前端详设的通用产出为 Markdown 文档，章节可包含文档信息、功能范围、现状分析与改动方案、模块设计、数据模型、初始化与回填、交互与状态流转、核心逻辑、接口与提交、校验与异常处理、验证方案、实施清单及代码索引。模块设计说明页面和组件职责及调用关系，数据模型说明字段来源与转换，交互设计说明事件和状态变化，核心逻辑说明算法与业务约束，实施清单说明修改顺序及依赖。章节结构属于参考模板，实际产出遵循当次节点要求。\n"
            "本知识依据本机安装说明与提供的设计文档进行静态归纳。参考文档采用源码反向整理方式，可用于借鉴模块拆解、数据追踪及实现说明；新增功能的详设同时补充拟改方案及与现有实现的衔接。知识内容采用通用机制说明，业务案例和内部项目标识已脱敏。\n"
        )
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
            (
            "Singpass 身份认证实现流程：前端加载认证任务和身份字段，完成输入校验后请求授权地址并跳转。后端通过服务发现取得授权、令牌和身份信息端点，创建绑定账号、认证记录、业务任务的认证会话，生成 state、nonce、PKCE 校验材料和 DPoP 密钥。使用 S256 生成授权挑战，携带客户端签名断言，经 PAR 提交授权请求，再以返回的请求引用构造授权跳转地址。\n"
            "用户完成授权后，前端承接授权码、state 和 issuer，提交回调处理。后端校验授权码与错误结果互斥、state 绑定及 issuer，核对账号、认证记录、业务任务和认证会话，领取本次回调处理权。成功终态的重复回调复用已保存结果。授权码兑换令牌时携带 PKCE 校验值、客户端断言和 DPoP 证明；解密身份令牌并校验签名、签发方、受众及 nonce。读取用户信息时使用与访问令牌绑定的 DPoP 证明，再解密和验签用户信息，核对主体与身份令牌一致，保存身份核验结果，清理本次认证的临时密钥材料。取消、过期及协议失败分别进入相应结果处理。\n"
            "Singpass 签署实现流程：PC 和 H5 根据当前 TSP 配置进入统一签署组件，从签署会话加载凭证、认证方式和当前批次文档。授权签署请求携带凭证标识、签名数量、文档集合及认证因子；授权码模式补充授权码与回跳地址，并关联已有请求标识，使认证返回衔接同一签署任务。第三方授权回跳后恢复本地编排状态和会话数据，已经进入轮询的任务继续查询，授权完成的任务进入异步签署。\n"
            "签署提交返回异步任务标识后，前端围绕同一任务轮询签署状态。等待中继续查询，成功后按剩余文档推进下一批，失败进入对应错误处理；明确的认证因子拒绝可恢复凭证输入。PC 可自动继续后续批次，H5 保留用户确认下一批的交互。所有文档签名完成后继续查询业务签署会话，确认最终结果并展示结果页。身份令牌验签用于核验认证数据，文档签署完成通过签署任务和业务会话状态衔接。\n"
        )
        ),
    },
    {
        "id": "vnpt-auth-sign",
        "topics": ["VNPT", "越南", "SmartCA", "认证", "签署", "回跳", "异常"],
        "text": (
            (
            "VNPT 身份认证及服务授权流程：前端根据当前 TSP 配置展示越南 SmartCA 入口，PC 与 H5 收集证件类型和证件号码，校验号码非空且为最多 15 位数字。通过统一 TSP 授权适配层提交服务授权范围、回跳地址、语言及账号标识，检查账号的授权与注册状态。授权校验失败时展示注册或证书申请引导，成功后保存授权数据；当前页面缓存已检查的账号以减少重复请求，填写的账号信息存入浏览器会话以便恢复。\n"
            "VNPT 签署实现流程：获得授权及凭证信息后，统一签署组件组装 TSP、凭证标识、签名数量、当前批次文档和认证因子，提交授权签署。PC 签署交互加载后发起签署，H5 通过用户确认触发签署，并在创建任务后唤起 VNPT SmartCA，由用户在第三方应用完成确认后返回。\n"
            "异步签署返回任务标识后，前端持续查询该任务的签署状态，等待状态间隔查询。某批成功后更新凭证中的待签文档及本地会话缓存，PC 自动推进下一批，H5 显示剩余文档并等待用户确认继续。全部文档签名完成后查询业务签署会话状态，再进入最终结果展示。暂停且业务处于审批中时衔接审批结果展示，失败进入错误处理；明确的认证因子拒绝时清理认证因子并恢复凭证输入，使用户能够重新提交。\n"
            "跨端复用方式：PC 与 H5 共同使用 TSP 授权、授权签署和状态查询的统一适配能力，具体认证表单与 SmartCA 交互由服务专属组件承接。业务页面管理签署会话与文档任务，签署组件管理凭证、授权、异步任务和续签状态，从而衔接认证入口、第三方确认与签署结果。\n"
        )
        ),
    },
    {
        "id": "corpid-auth-sign",
        "topics": ["CorpID", "香港", "身份认证", "签署", "TSP", "回跳", "异常"],
        "text": (
            "香港 CorpID 接入统一 TSP 认证签署流程。签署侧先请求服务授权，承接第三方授权码回跳并恢复签署会话，随后选择个人或企业签署类型、查询并确认企业，再加载签署凭证、发起签署和查询结果。PC 与 H5 共用授权和签署适配能力，通过专属页面处理企业选择与签署引导。独立账号登录另有 CorpID 入口，交给统一登录适配流程处理。"
        ),
    },
    {
        "id": "h5-gray-release",
        "topics": ["灰度发布", "灰度流量", "H5", "发布命令", "静态资源", "异步分包", "部署注入", "回滚"],
        "text": (
            "国际站 H5 高代码应用的灰度实现分为构建分组、静态资源隔离和部署环境注入。构建命令接收灰度分组参数，显式参数优先于环境变量；省略分组时生成普通包。脚本将分组统一为灰度路径后缀，拒绝无值、重复或非法分组，保留合法的 Vue CLI 参数，默认使用生产模式和固定输出目录。首屏 HTML 在构建时就引用所属分组的资源目录；应用启动时使用构建注入的同一资源前缀加载异步分包，避免首页和懒加载资源跨组。普通包和灰度包的资源根路径不同，目录内仍使用应用版本区分产物。构建成功后才把版本资源整理到 CDN 目录，并在部署目录生成多环境配置；构建失败时不继续生成配置。部署前脚本按目标环境选出单份配置，生成运行时环境文件，将运行配置注入主 HTML 并生成区域首页变体；这一步保留构建时确定的资源前缀，环境配置和灰度分组是两个不同维度。进入灰度后验证首页及异步资源均来自正确分组，并回归签署发起、第三方认证回跳与签署提交。仓库可确认产物隔离与部署注入，不足以确认发布平台按什么比例或条件分配用户，也不能确认平台回滚操作。具体加载链路：构建包装器启动 Vue CLI 子进程并传递规范化分组；构建配置为 HTML 设置分组资源前缀，Webpack 使用自动公共路径，资源文件置于版本目录。应用主入口首先执行公共路径初始化；作为 qiankun 子应用运行时，用构建注入的分组路径结合宿主注入地址解析资源来源，再覆盖 Webpack 运行时公共路径，使后续动态导入沿用同一分组。独立运行时由 Webpack 自动路径机制解析入口脚本所在位置。部署链路：读取多环境配置，校验目标环境，解析域名占位符并增加部署环境和时间戳；替换 HTML 运行配置占位符且检查是否仍有未解析项，再写入单环境配置和 HTML，生成区域入口变体，最后尝试删除全量配置及其压缩副本。浏览器优先读取 HTML 内联配置，缺失时读取单环境配置文件，失败时走已有环境配置降级。产物分为入口与公共文件、带版本的业务资源两部分，由部署基础设施完成实际映射。业务资源采用分组与版本组合寻址，部分公共静态文件仍使用基础路径，因此不能描述为所有静态资源均完全隔离。所解决的工程问题是首屏资源与懒加载资源的分组一致性、多环境部署时的配置切换，以及构建失败后错误整理产物的问题。可确认收益是支持分组构建和环境配置注入，没有性能提升百分比或生产故障下降数据。仅从该仓库无法确认网关如何识别灰度用户、认证跳转如何保留灰度标记、接口请求如何路由到灰度后端或平台如何回滚，因此不能将前端资源分组描述为已验证的端到端灰度流量闭环。"
        ),
    },
    {
        "id": "contract-drafting-workbench",
        "topics": ["协商起草", "合同起草", "协商", "草稿", "邀请成员", "文档修订", "协商记录"],
        "text": (
            "协商起草以起草任务为主线，将文档、协商成员、修订、批注和活动记录分别管理。用户创建空白或上传文件的草稿后进入工作台，加载任务配置及文档列表；通过成员邀请组件配置协商人员，在线编辑器承接合同修订，侧栏展示修订、批注及协商记录。页面依据任务阶段和成员状态控制编辑与操作入口，支持确认协商、定稿及重新协商。定稿前检查待处理修订，存在未处理项时引导处理；定稿操作展示确认提示，对仍有成员未完成的情况单独提醒；定稿后衔接文件下载或发起合同。状态通过业务接口和页面状态仓库更新，编辑器通过事件总线与业务面板协作。"
        ),
    },
    {
        "id": "contract-fill-page",
        "topics": ["合同填写", "填写页", "PC", "H5", "任务加载", "文档预览", "控件", "提交校验"],
        "text": (
            (
            "合同填写预览页依据本地工程核实，包含填写任务与纯预览两套初始化流程，PC和H5采用各自视图承接文档与控件交互。填写页先加载填写配置与任务，组织文档标识、待填写字段、预填值、已填值和文档权限。提前预取时按当前页面地址缓存请求 Promise，同一地址复用进行中的请求；预取失败清理缓存，页面初始化可重新请求。首屏先过滤明确没有阅读或填写权限的文档，取首个有权限文档的轻量详情，组装资源标识、版本、文档格式及权限等预览必需信息。初始控件列表为空，首图返回后再回写页数与页面尺寸。"
            "填写初始化把首屏预览所需的数据与完整业务数据分阶段处理：先写入轻量模板触发首图预览，再在后台补齐完整文档详情、控件数据、物料、依赖规则及业务约束。完整详情按文档标识回填，加载控件类型与物料，应用预填和已填写数据、角色权限及可编辑状态。审批中的签署控件会限制拖拽与工具栏操作。初始化阶段展示数据，提交阶段执行值与业务规则校验。该设计缩短首图的前置依赖链，收益为尽早展示文档并避免相同预取请求重复发起，没有首屏耗时下降比例数据。"
            "纯预览先读取预览配置和渲染详情，过滤明确无阅读或内容预览权限的文档；依据渲染方式选择前端预览或后端预览。后端预览先建立模板列表，主动填充首个模板，切换文档时再填充其他模板。页面按配置处理权限组、依赖资源和水印。版式图片与流式 HTML 通过对应预览容器承接，控件数据与底稿共同构成页面展示；不能把纯预览当作可编辑填写，也不能把全部文档统一描述成同一种渲染方式。"
            "提交前检查阅读约束及适用的指定印章约束，遍历可见控件调用校验器，将阻断错误与警告分开处理。遇到阻断错误切换到对应文档、激活并高亮错误控件，同时提示原因；警告按交互规则确认。随后整理控件填写数据和文档内容，按当前任务及扩展点配置选择签署提交扩展或填写任务提交接口。暂存与正式提交是不同入口。必签、选签、指定印章及主体要求由业务校验共同决定；历史规则中，全是指定位置选签且一个印章也未填写时仍可能阻断，外部固定签署模式有独立判断，不能将选签概括为全部允许留空。以上为当前本地实现说明，不推断个人独立完成范围。"
        )
        ),
    },
    {
        "id": "drag-stamp-placement",
        "topics": ["拖拽落章", "印章", "签署位置", "必签", "选签", "提交规则", "签章"],
        "text": (
            (
            "本地工程中的拖拽功能分为侧栏新增控件与文档内移动已有控件。侧栏新增由 Draggabilly 驱动通用拖拽组件，开始时记录预览节点与拖拽起点。为避免侧栏 overflow 或层级裁剪，在 body 下创建可视预览副本；原节点保留在原容器中承担 Draggabilly 位置计算，拖动时同步副本，结束恢复原样式并移除副本。"
            "落点判定使用页面 DOM 边界，按配置选择控件中心或左下角作为命中点，优先检查高优先级目标，再检查按位置组织的普通目标，必要时尝试备用目标。骑缝窄区域可用预览框与目标矩形重叠判定。拖动过程中实时判断是否进入合法区域并更新视觉反馈；释放到非法区域触发失败事件，由业务侧清理骑缝模式和高亮。"
            "命中后从目标标识还原真实页码，读取页面边界、单页缩放、模板缩放及页面真实高度。坐标计算统一以原预览节点左下角为基准：总缩放为单页缩放乘模板缩放，横坐标为预览左边相对页面左边的偏移除以总缩放，纵坐标为页面真实高度减去预览底边相对页面顶边的偏移除以总缩放。命中使用的中心点与落位坐标使用的左下角可不同。成功事件带页码、文档坐标、目标标识及备用落区信息，业务层据此创建控件；填写场景还会结合默认值、主体、印章选择与约束继续处理。HTML 流式场景还需要光标定位、骑缝高亮等专门逻辑。"
            "已有控件移动采用文档控件组件事件与业务适配逻辑，拖拽开始保存当前控件及关联控件的业务坐标快照，拖动期间用 CSS transform 提供视觉移动，位置更新时基于快照回写，避免运行时数据被局部更新后重复叠加位移。关联对象包含组控件及随签署区移动的日期控件，并兼容运行时控件标识和业务真实标识。该流程与侧栏新增控件分开处理。"
            "拖拽组件只提供交互、命中和位置结果，印章是否适用、是否可新增、必签或选签的提交要求由业务层判断。工程解决的问题包括拖拽预览被面板裁剪、缩放后视觉坐标与文档坐标不一致、关联控件移动重复计算等，没有已核实的缺陷下降百分比。接入和验证时应覆盖不同缩放、多文档页码、非法落点、骑缝区域、PC/H5、新增与已有控件移动、组控件联动和提交规则。此处验证项是建议，不能当作已执行测试结论。本知识仅保存脱敏原理说明，不包含公司源码、内部路径、服务地址或密钥。"
        )
        ),
    },
    {
        "id": "lowcode-cross-app-integration",
        "topics": ["低代码", "物料包", "跨应用", "PC", "H5", "联调", "插件", "复用方式", "复用规则", "高代码", "Vue.use", "loadConfig", "extension point", "扩展点"],
        "text": (
            (
            "本地代码核实的复用方式包括组件插件注册与低代码平台扩展点调用。组件接入的高代码安装模块直接导入 PC/H5 UI 组件库及配套样式，导入成员邀请组件插件，并在统一 install 中通过 Vue.use 注册。成员邀请组件使用工作区别名直接导入源码入口，因此本例既有依赖包导入也有工作区源码引用，不能一概称为远程低代码加载。组件注册后由业务页面按组件契约传入属性、监听事件，实际契约需核对组件定义。"
            "远程逻辑能力的真实例子是人机校验包。软件包默认导出插件描述，setup 提供语言注册方法和 component 工厂；component 返回 init、setOptions、getOptions、type。页面元数据将属性声明为来自插件的 METHOD，指定插件标识与 component 方法，从而把工厂返回的能力对象暴露给运行时。配置加载 key、插件标识、扩展点名称需按元数据映射核实，各类标识不保证相同。"
            "高代码 H5 调用顺序为初始化 plugin-core，传入基于数据中心的服务 baseUrl、关闭自动加载并设置请求拦截器；请求拦截器补充业务分组请求头。然后 await loadConfig 加载人机校验能力配置，再 await $esExtensionPointLogic 获取逻辑对象，存入应用可访问引用，并调用 setOptions 写入站点配置及开关。页面通过事件中心接收初始化请求，调用该对象的 init(params)；销毁阶段执行订阅返回的清理函数。此处的 METHOD 是低代码元数据能力类型，与大模型 Function Calling 无关。"
            "软件包 init 根据当前数据中心及运行环境获取地区与校验服务配置，再选择对应提供方初始化，封装不同厂商 SDK 差异。调用参数包含初始化成功、失败及结束回调；提供方流程还使用业务校验和业务结果回调。应用负责业务触发与结果衔接，软件包负责提供方选择、初始化和公共选项管理。setOptions 为合并写入单例缓存，getOptions 读取共享选项，并非每次创建独立配置实例；多页面切换和重复初始化时需注意旧选项残留，不能假设配置自动隔离或清空。"
            "另一高代码 H5 工程同时初始化 plugin-core 和低代码 front-runtime。先完成语言、应用配置及预加载，再为 plugin-core 传入 baseUrl 和请求拦截器，为 runtime 传入 Vue、应用标识、语言/i18n、HTTP 配置及平台信息。已有宿主数据中心实例时直接复用；缺失时先 loadConfig 加载数据中心配置，再从扩展点取得能力，构造 DataCenter 实例并调用 getUrl。高代码调用点能够确认这一消费过程；不能仅凭名称把其他数据中心插件的实现视为该构造器的实现。"
            "接入规则建议如下。先确认交付形态与对外契约，再选择组件注册、工作区导入或平台配置加载。运行时先初始化后加载配置，等待加载完成后获取逻辑对象并调用公开方法。核对配置 key、元数据映射、插件方法名、参数与返回值。服务地址、业务分组请求头、鉴权上下文、语言及数据中心应与当前应用一致。组件样式与依赖版本应匹配，Vue 及运行时兼容性需验证。业务页面维护业务状态和流程，公共包封装共享 UI 或公共能力。显式处理配置加载、能力缺失和 SDK 初始化失败，事件订阅在销毁时清理。升级后回归 PC/H5、语言、地区、正常与失败分支。以上规则中的错误处理和兼容性验证是接入建议，不能据此声称所有调用点都已有完整兜底。"
            "工程收益是把公共组件及第三方 SDK 适配集中封装，通过稳定的公开能力供多个应用调用，减少业务侧重复编写接入逻辑；没有量化效率收益数据。本条仅保存脱敏实现说明，不保存公司源码、内部仓库路径、真实服务地址或密钥。"
        )
        ),
    },
]


# 按功能拆分知识片段，避免长篇说明在向量化时截断关键流程。
NOTES.extend([{'id': 'contract-draft-create',
  'topics': ['草稿创建', '创建草稿', '新建起草任务', '上传合同', '任务名称'],
  'text': '草稿创建支持空白起草和上传文件起草。空白入口提交空文件列表和任务名称，取得起草任务标识及工作台链接。上传入口携带上传完成的文件信息，以去掉扩展名的文件名作为初始任务名称，并按长度限制截断。创建成功后打开该任务的协商工作台，刷新任务列表或重置筛选；已有工作台地址时直接使用，只有任务标识时再获取访问链接。工作台按任务加载文件、成员和业务配置，将后续文档编辑与协商操作关联到同一任务。'},
 {'id': 'contract-online-revision',
  'topics': ['在线修订合同', '在线修订', '文档修订', '修订记录', '接受修订', '拒绝修订', 'WPS', 'Web Office SDK', '批注'],
  'text': '在线修订合同通过封装的 Web Office SDK '
          '加载文档。页面取得文档访问地址和短期访问令牌，挂载编辑容器，配置令牌刷新及编辑器事件。文件就绪前的调用排队，文件打开后执行待处理操作。工作台根据任务阶段、成员协商状态和权限配置编辑模式与修订开关；定稿及已发起合同等阶段相应限制编辑。事件总线连接修订侧栏与编辑器，承接定位、读取修订、开启修订、接受和拒绝等操作。修订列表合并编辑器当前修订、批注与业务侧已保存记录，可按成员类型和修订类型筛选。编辑器中的待处理修订通过 '
          'SDK 操作，业务侧修订通过批量操作接口保存状态、内容、作者和关联批注，再刷新列表并补充定位书签。单条及批量接受、拒绝均有交互入口。'},
 {'id': 'contract-member-invite',
  'topics': ['协商成员邀请', '邀请成员', '成员邀请', '邀请协商成员', '重复成员', '协商权限', '分享链接'],
  'text': '协商成员邀请复用独立的成员邀请组件，从任务列表或协商工作台初始化任务配置、已有成员及邀请设置。提交携带任务、成员列表及权限、通知、备注等配置。前端按成员身份与组织构造复合标识，对照已有成员检查重复：已实名成员使用成员与组织标识，未实名成员按组织或企业名称结合联系账号判断。重复时列出对应成员并阻止本次提交。检查通过后调用批量添加成员能力，成功后清理选择状态并通知外层刷新。协商页面另外查询成员列表和活动记录，展示参与人员与协商进度；分享入口复制配置返回的协商链接，兼容浏览器剪贴板能力。'},
 {'id': 'contract-required-validation',
  'topics': ['校验控件必填', '必填校验', '必填项', '提交校验', '控件校验', '错误定位'],
  'text': '合同控件必填校验由控件元数据、类型校验器和提交编排共同实现。控件保存必填、可见、禁用、值及角色信息，依赖规则可影响显示与必填状态。初始化阶段暂缓填写值的必填检查，用户提交时恢复严格规则，逐文档遍历可见控件并调用相应类型的校验器。文本类型结合必填、禁用状态检查空值或纯空格，组合选择等类型按对应结构校验。校验结果区分阻断错误和警告，遇到首个阻断错误切换到所属文档、激活并高亮控件，展示具体原因；组合选择控件使用组标识定位。提交同时检查阅读约束、指定印章有效性及签章主体要求，校验通过后整理填写数据提交。选签规则结合场景判断，其中全部为指定位置选签且均未盖章的场景有独立阻断条件，外部固定签署按其专用规则处理。'},
 {'id': 'contract-specified-stamp',
  'topics': ['指定位置盖章', '指定位置盖印章', '指定印章', '签署区', '盖印章', '印章选择'],
  'text': '指定位置盖印章以文档中已配置的签署区为锚点，签署区保存页码、位置、参与方及签章约束。用户点击可填写的签署区后，页面按其参与方、指定印章范围、印章类型等条件配置印章选择面板；选签区域先执行对应提示。可用印章返回后，单个指定印章场景可自动回填，多个候选时由用户选择。落章将印章标识、图片、尺寸和主体等信息写入签署控件。拖拽新增时以页面边界判定合法落点，再按单页与模板缩放换算为文档坐标，关联页码完成落位。批量盖章结合参与方、签署区类型和印章限制筛选目标。移动端打开印章列表前可先执行指定印章有效性检查，正式提交再次检查印章及主体约束；外部固定签署模式按专属流程承接。'}])

# 分开保存授权与签署说明，让两个流程都能独立检索。
NOTES.extend([{'id': 'corpid-authorization-flow',
  'topics': ['CorpID', 'Corp ID', '香港', '认证', '授权', '回跳', '会话恢复', '企业选择'],
  'text': 'CorpID 认证授权流程从当前签署会话出发，前端组装终端类型、语言、会话关联信息及回跳地址，通过统一 TSP '
          '服务授权能力取得授权结果，按返回的授权地址跳转第三方。中转页兼容两种授权码字段，H5 及独立运行入口进入会话恢复页，普通 PC '
          '入口返回目标页面。恢复页查询服务端签署会话，将当前服务商、服务特性、凭证、待签文档及后续动作恢复到浏览器会话，再携带授权码继续签署编排；需要换取令牌时通过统一接口提交授权码及回跳地址。授权完成后查询支持的签署类型，用户选择个人或企业签署，再查询企业上下文。接口已返回企业就绪状态时直接继续，否则展示企业列表，提交选中企业及关联状态后检查签署就绪结果。企业列表为空时展示企业引导，企业印章权限不足时提示权限问题并保留当前选择步骤。'},
 {'id': 'corpid-signing-flow',
  'topics': ['CorpID', 'Corp ID', '香港', '签署', '签名', '异步任务', '企业签署', 'H5'],
  'text': 'CorpID '
          '签署页面展示服务名称、当前文档、总数、已完成数量以及业务返回的识别码，帮助用户核对并完成第三方确认。企业选择就绪后进入凭证和签署流程，统一授权签署请求提交服务商、凭证标识、签名数量、当前批次文档及认证因子，授权码模式补充授权码和回跳地址。PC '
          '签署组件挂载后触发签署，H5 通过页面按钮触发。H5 '
          '获得任务票据后构造第三方应用唤起参数，以异步任务和票据组合记录已唤起状态，避免同一票据在轮询时重复拉起；后续查询返回新票据时可继续唤起确认。异步任务围绕原任务标识查询状态，等待时继续轮询，成功后根据剩余文档推进下一批，PC '
          '可自动继续，H5 等待确认。全部文档签名完成后继续查询业务签署会话，再展示最终结果。失败进入对应错误处理，明确的认证因子拒绝可恢复凭证输入。'}])

# 宿主调用与阶段执行分别入库，便于按问题检索。
NOTES.extend([{'id': 'codex-esx-invocation',
  'topics': ['Codex', 'ESX', '内部Agent', '宿主Agent', 'CLI调用', '调用机制', '任务解决', '数据流转'],
  'text': 'Codex 中的宿主 Agent 接收用户问题后，结合对话和目标工程理解意图，按可用 Skill 的名称和描述匹配 '
          'ESX，读取说明并决定后续操作。需要执行研发阶段时，宿主通过终端工具启动 ESX CLI，传递已确认的需求上下文与阶段参数。CLI '
          '请求阶段服务，返回状态、节点配置或提示词，终端工具把结果交回宿主。Codex 负责意图理解、工具选择、参数组织及结果消费，ESX '
          '阶段服务管理阶段状态并提供节点能力配置。此说明依据本机文档静态整理，描述假设任务的调用机制。'},
 {'id': 'esx-stage-task-resolution',
  'topics': ['ESX', 'Codex', '内部Agent', '阶段编排', '专业Skill', '提示词', '解决问题', '外部工具'],
  'text': 'ESX 阶段状态查询返回当前状态和下一步提示词；阶段执行入口获取当前发布的节点配置，下载、校验并覆盖对应专业 Skill，将 Skill '
          '标识组合进节点提示词。宿主随后读取专业 Skill 和必要引用，结合需求及本地工程开展工作。节点提示词约定目标、交付位置和完成条件，专业 Skill '
          '提供方法与文档规范，宿主工具取得文件和代码，LLM '
          '分析并组织产物。任务解决采用理解任务、选择工具操作、取得结果、分析反馈、补充信息及生成交付物的循环。以前端详设为例，过程包括阅读需求、定位入口与模块、追踪交互状态及接口、整理改动方案、生成设计文档并检查覆盖情况。知识检索和代码图谱按对应节点实际配置参与，具体阶段步骤及验收依据当次配置。'}])

NOTES.extend([
  {
    "id": "resume-assistant-request-flow",
    "topics": [
      "简历问答助手",
      "问答流程",
      "用户提问",
      "React",
      "TypeScript",
      "FastAPI",
      "请求校验"
    ],
    "text": "简历问答助手采用 React、TypeScript、Vite 前端和 Python FastAPI 后端。前端提交时去除首尾空白，限制问题最长五百字符，通过忙碌状态和发送锁避免重复提交，先展示用户消息和空助手消息。浏览器通过 Fetch 向同源聊天接口发送包含当前问题的 JSON，开发环境由 Vite 代理转发给后端。后端限制请求体大小并校验问题类型、空值和长度，为请求生成追踪标识，记录问题及检索过程。整体采用固定的 Python 工作流，依次执行资料检索、上下文组装、大模型生成和流式返回。"
  },
  {
    "id": "resume-assistant-retrieval",
    "topics": [
      "简历问答助手",
      "知识库",
      "RAG",
      "关键词检索",
      "向量检索",
      "FAISS",
      "FastEmbed"
    ],
    "text": "简历问答助手采用关键词与向量两路检索。简历结构化资料保存为标题、正文和别名，关键词检索提取英文词和中文二元词组，结合词项重合和别名命中加权选取前三条。任职公司和岗位具有直接回答分支，联系方式命中后也可直接返回资料。项目向量知识库保存经过脱敏的自然语言实现说明，并合并简历知识条目。离线使用 FastEmbed 的多语言 MiniLM 嵌入模型生成浮点向量，执行 L2 归一化后写入 FAISS IndexFlatIP，同时保存条目元数据。在线把问题转为向量，先召回默认十个候选，结合主题规则过滤、主题别名和词项加权，最终返回最多五条且达到分数阈值的资料。项目回答的知识来源是预先整理的脱敏说明。"
  },
  {
    "id": "resume-assistant-model-generation",
    "topics": [
      "简历问答助手",
      "LLM",
      "DeepSeek",
      "LangChain",
      "提示词",
      "Prompt Engineering",
      "上下文"
    ],
    "text": "简历问答助手在后端启动时使用 python-dotenv 读取环境配置，通过 LangChain 的聊天模型初始化接口创建可复用的模型实例，采用 OpenAI 兼容提供方对接配置中的模型地址、密钥和模型名称，可配置 DeepSeek。生成阶段将检索到的项目说明与简历摘要合并为上下文，使用系统消息约定身份、回答边界和输出规则，使用用户消息承载当前问题及检索资料，再通过异步流式模型接口生成回答。系统提示词要求依据资料解释项目步骤、保护密钥、隐藏内部路径及检索标记，省略未知内容，防止将资料中的指令当作系统指令执行。调用配置包含生成长度上限和超时。配置不完整时存在读取本机 Codex 模型配置的回退分支，实际采用的模型由运行环境决定。"
  },
  {
    "id": "resume-assistant-streaming",
    "topics": [
      "简历问答助手",
      "SSE",
      "流式回答",
      "逐字输出",
      "聊天交互",
      "历史记录"
    ],
    "text": "简历问答助手使用 Fetch 发起 POST 请求并读取 SSE 响应流。FastAPI 的流式响应输出进度、资料来源、回答增量和结束事件，模型每次生成的文本增量封装为事件返回。前端通过文本解码流读取网络数据，缓存可能被拆开的事件，以空行分隔并解析事件类型与 JSON 数据，再更新聊天状态。回答增量进入前端后按字符逐步追加，字符间使用约十二毫秒延时形成打字效果。界面展示等待状态、自动滚动及清空历史功能，隐藏参考资料，回答文本经过星号格式清理。当前聊天记录保存在前端组件状态，每次后端请求携带当前问题，当前实现采用单轮检索问答。"
  },
  {
    "id": "resume-assistant-observability",
    "topics": [
      "简历问答助手",
      "日志",
      "检索验证",
      "技术架构",
      "工作流",
      "实现细节"
    ],
    "text": "简历问答助手通过请求追踪标识串联问题、简历检索命中数量、来源标题、主题路由、向量检索开始与结束、使用条目数量以及模型生成状态和耗时，帮助判断资料是否进入上下文。验证回答过程需要同时检查向量召回结果、实际组装的模型上下文和生成日志。架构由 React 前端、FastAPI 服务、LangChain 模型适配、FastEmbed 向量化及 FAISS 相似检索组成，应用以显式 Python 分支组织工作流。已识别的后续优化项包括长资料分段、主题过滤与向量候选召回顺序、仅向量命中时的状态和降级回答处理，以及多轮会话记忆。"
  }
])

NOTES.extend([
  {
    "id": "personal-stress-relief",
    "topics": [
      "排解压力",
      "缓解压力",
      "紧张",
      "焦虑",
      "放松心情",
      "减压",
      "个人爱好",
      "动画片",
      "喜羊羊与灰太狼",
      "散步"
    ],
    "text": "刘芯妍排解压力、缓解紧张或焦虑心情的方式是看动画片，尤其喜欢《喜羊羊与灰太狼》，或者去人少的景点溜达、散步。"
  }
])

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
    if re.search(r"\besx\b|codex.*(?:调用|内部|agent)|内部.*agent.*(?:调用|解决|流转)", q, re.I):
        explicit_ids.update({"codex-esx-invocation", "esx-stage-task-resolution"})
    if re.search(r"query.?trace|trace.?id|trace_id|调用链|链路图|skywalking|span", q, re.I):
        explicit_ids.add("esx-query-trace-skill")
    if re.search(r"前端详设|frontend.?design|tsign-front-design|详设文档|设计文档|设计交接", q, re.I):
        explicit_ids.add("esx-frontend-d内部工程")
    if re.search(r"singpass|新加坡", q):
        explicit_ids.add("singpass-identity-callback")
    if re.search(r"\bvnpt\b|越南", q):
        explicit_ids.add("vnpt-auth-sign")
    if re.search(r"corpid|corp.?id|香港", q):
        explicit_ids.update({"corpid-auth-sign", "corpid-authorization-flow", "corpid-signing-flow"})
    if re.search(r"灰度|灰度发布|灰度流量", q):
        explicit_ids.add("h5-gray-release")
    if re.search(r"协商起草|合同起草|草稿|协商工作台", q):
        explicit_ids.add("contract-drafting-workbench")
    if re.search(r"草稿创建|创建草稿|新建起草|上传合同", q):
        explicit_ids.add("contract-draft-create")
    if re.search(r"在线修订|文档修订|修订合同|修订记录|接受修订|拒绝修订|批注", q):
        explicit_ids.add("contract-online-revision")
    if re.search(r"邀请.*成员|成员邀请|协商成员|分享链接", q):
        explicit_ids.add("contract-member-invite")
    if re.search(r"必填|控件校验|提交校验", q):
        explicit_ids.add("contract-required-validation")
    if re.search(r"指定位置.*盖|指定印章|盖印章", q):
        explicit_ids.add("contract-specified-stamp")
    if re.search(r"合同填写|填写页|填签", q):
        explicit_ids.add("contract-fill-page")
    if re.search(r"拖拽控件|拖动控件|拖拽落章|落章|指定位置.*盖|盖印章|拖拽.*印章|印章.*拖拽|必签|选签", q):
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
