"""Explicit fictional teaching data. Never presented as actual research."""

from .db import now
from .documents import add_document


def seed_demo(store):
    for project in store.projects():
        if project.get("demo"):
            return project["id"]
    project = store.create_project(
        "示例 · 中文文档检索研究",
        "如何比较中文技术文档的检索方案？",
        "本课题所有材料均为软件演示而编写，不是论文、真实实验或模型生成的调研结果。",
    )
    project = store.update_project(project["id"], {"demo": True})
    pid = project["id"]
    doc = add_document(
        store,
        pid,
        dict(
            title="示例资料 A · 评测设计笔记",
            kind="text",
            content="本文是演示用的虚构研究笔记，不是公开论文。\n\n"
            "比较检索策略时，应在相同的数据划分、查询集合和候选数量下进行。"
            "需要记录每个查询的相关文档标注，分别评估召回与排序。\n\n"
            "演示研究问题：将关键词检索与语义检索组合，是否有助于处理术语与口语表达的差异？"
            "这个问题仍然是假设，需要通过实际实验验证。",
        ),
    )
    add_document(
        store,
        pid,
        dict(
            title="示例资料 B · 实验边界",
            kind="text",
            content="本文是演示用的虚构实验计划，未开展实际实验。\n\n"
            "任何排序模型都应按查询分组划分训练集、验证集和测试集，防止相同查询跨集合出现。"
            "最终测试集不参与参数调整。\n\n"
            "检索准确率与回答质量需要分别评估。相关段落出现不代表生成的每条结论都有依据。",
        ),
    )
    chunk = next(c for c in store.list(pid, "chunk") if c["document_id"] == doc["id"])
    quote = "比较检索策略时，应在相同的数据划分、查询集合和候选数量下进行。"
    claim = store.put(
        pid,
        "claim",
        dict(
            run_id="demo",
            text="检索策略对比应控制数据划分与候选数量。",
            status="unreviewed",
            reason="示例展示证据定位；尚未经模型或人工评审。",
            evidence=[
                dict(document_id=doc["id"], chunk_id=chunk["id"], quote=quote, locator=chunk["locator"])
            ],
            reviewed_by="none",
        ),
    )
    store.put(
        pid,
        "memory",
        dict(
            kind="context",
            content="示例课题只演示软件流程，尚未开展真实研究。",
            status="active",
            source_ids=[],
            supersedes_id=None,
        ),
    )
    store.put(
        pid,
        "memory",
        dict(
            kind="question",
            content="关键词与语义检索结合是否改善同义表达召回？",
            status="proposed",
            source_ids=[doc["id"]],
            supersedes_id=None,
        ),
    )
    store.put(
        pid,
        "report",
        dict(
            run_id="demo",
            title="示例 · 检索方案研究提纲",
            version=1,
            body="# 示例 · 检索方案研究提纲\n\n> 本报告是预置教学示例，不是自动生成的真实调研。\n\n"
            "## 研究问题\n\n如何在相同预算下提高中文技术文档的检索质量？\n\n"
            "## 已整理的依据\n\n控制数据划分和候选数量，再比较检索策略。[C1]\n\n"
            f"> {quote}\n\n来源：示例资料 A · {chunk['locator']}\n\n"
            "## 待完成的实验\n\n- 制作真实查询与相关性标注。\n- 分别评价召回、排序和引用支持关系。\n"
            "- 保留独立测试集。\n\n没有真实实验结果可以报告。\n",
            metadata={"demo": True, "claim_ids": [claim["id"]], "source_ids": [doc["id"]]},
        ),
    )
    store.put(
        pid,
        "experiment",
        dict(
            title="示例 · 检索对照实验计划",
            hypothesis="混合检索可能改善同义表达查询。",
            config={"split": "按查询分组", "baseline": "BM25"},
            metrics={},
            notes="尚未执行，等待真实标注数据。",
        ),
    )
    store.put(
        pid,
        "message",
        dict(
            role="assistant",
            content="欢迎查看示例课题。这里的资料均为教学示例；你可以查看证据、编辑记忆和导出报告。使用自己的资料进行问答时，请导入资料并配置回答模型。",
            citations=[],
            created_at=now(),
        ),
    )
    return pid
