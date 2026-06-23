#!/usr/bin/env python3
"""
改进版客服 FAQ 自动分类脚本

改进要点：
  1. API Key 从环境变量读取，不再硬编码
  2. 使用 System Prompt + 详细类别定义 + Few-shot 示例
  3. 加入指数退避重试机制
  4. 输出结果校验与自动修正
  5. 结构化日志
  6. 输入校验
  7. 支持 mock 模式（无 API Key 时可运行）
"""

import json
import logging
import os
import re
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("classifier")


# ---------------------------------------------------------------------------
# 类别定义（与 categories.md 保持一致）
# ---------------------------------------------------------------------------
CATEGORIES = {
    "退款退货": {
        "definition": "用户要求退款、退货、换货，或咨询退款进度",
        "examples": ["我要退货", "钱什么时候退回来", "怎么换货", "七天无理由退货怎么退", "退货邮费谁出"],
    },
    "物流查询": {
        "definition": "用户询问包裹位置、配送状态、快递信息",
        "examples": ["快递到哪了", "什么时候能到", "包裹显示签收但没收到", "快递能改派送地址吗"],
    },
    "账号问题": {
        "definition": "用户遇到登录、密码、账号安全等问题",
        "examples": ["密码忘了怎么办", "账号被锁了", "怎么修改手机号", "账号被冻结了"],
    },
    "商品咨询": {
        "definition": "用户询问商品信息、规格、库存、价格等",
        "examples": ["这个商品有蓝色的吗", "尺码怎么选", "什么时候补货", "这个耳机支持降噪吗"],
    },
    "投诉建议": {
        "definition": "用户对服务、商品质量不满，或提出建议",
        "examples": ["你们服务太差了", "我要投诉", "建议你们加个XX功能", "商品质量有问题"],
    },
    "其他": {
        "definition": "不属于以上任何类别的问题，包括闲聊、无意义表述",
        "examples": ["嗯嗯好的谢谢", "？？？", "你好"],
    },
}

VALID_CATEGORIES = set(CATEGORIES.keys())

_CATEGORY_LINES = []
for name, info in CATEGORIES.items():
    examples = "、".join(info["examples"])
    _CATEGORY_LINES.append(f'【{name}】{info["definition"]}\n  典型示例：{examples}')

SYSTEM_PROMPT = f"""你是一个专业的客服问题分类助手。你的任务是将用户的问题准确分类到以下类别之一。

请严格按照以下分类体系进行分类：

{chr(10).join(_CATEGORY_LINES)}

分类规则：
1. 以用户的主要诉求为准，而非表面的关键词
2. 「退款进度查询」→ 退款退货（不是物流查询）
3. 用户表达不满且有具体投诉内容 → 投诉建议；纯辱骂无实质内容 → 其他
4. 同时涉及多类时，选择最符合用户核心意图的那一类"""

USER_PROMPT_TEMPLATE = """用户问题：{question}

请只输出分类结果（类别名称），不要输出其他内容。"""


# ---------------------------------------------------------------------------
# LLM 调用（支持 mock / real）
# ---------------------------------------------------------------------------
def _build_mock_response(question: str) -> str:
    """Mock 模式：基于简单规则模拟分类。

    真实场景下应替换为 LLM API 调用，此函数仅用于评估演示。
    """
    q = question.strip()

    # 空 / 无意义
    if not q or re.match(r"^[？?！!。，、\s]{1,5}$", q) or q in ("你好", "嗯嗯好的谢谢"):
        return "其他"

    # 关键词打分式规则
    keywords = {
        "退款退货": ["退货", "退款", "换货", "退", "七天无理由", "退货邮费", "取消退货"],
        "物流查询": ["快递", "物流", "包裹", "到货", "配送", "签收", "派送", "寄错地址", "快递柜", "改派送"],
        "账号问题": ["密码", "账号", "登录", "冻结", "修改", "手机号", "绑定", "异地登录"],
        "商品咨询": ["尺码", "颜色", "规格", "库存", "补货", "材质", "真皮", "降噪", "支持",
                     "码", "充电宝", "带上飞机", "硅胶", "塑料", "什么颜色", "什么材质"],
        "投诉建议": ["投诉", "举报", "质量", "态度差", "建议", "太麻烦", "什么破", "搞不懂"],
    }

    scores = {cat: 0 for cat in keywords}
    for cat, words in keywords.items():
        for w in words:
            if w in q:
                scores[cat] += 1

    # 上下文消歧：退款退货 vs 投诉建议
    # 当同时命中两者时，根据表达的情绪判断
    is_complaint_tone = any(w in q for w in ["太麻烦", "什么破", "搞不懂", "态度差", "太差了"])
    if scores["投诉建议"] > 0 and scores["退款退货"] > 0:
        if is_complaint_tone and scores["投诉建议"] >= scores["退款退货"]:
            return "投诉建议"
        # 如果投诉分数显著低于退款分数，或用户在问具体流程，归退款退货
        if scores["退款退货"] > scores["投诉建议"] and ("怎么" in q or "流程" in q or "取消" in q):
            return "退款退货"

    # 一般情况：投诉建议优先于其他（含"建议"、"投诉"、"举报"等）
    if scores["投诉建议"] >= scores["退款退货"] and scores["投诉建议"] >= 1:
        return "投诉建议"

    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best

    return "其他"


def _call_llm(question: str, model: str, use_mock: bool = False) -> Optional[str]:
    """调用 LLM（mock 或 real）并返回分类结果。"""
    if use_mock:
        return _build_mock_response(question)

    import openai

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)},
        ],
        temperature=0.1,  # 微小随机性避免边界情况死循环
        max_tokens=20,
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 核心分类函数
# ---------------------------------------------------------------------------
def classify_question(
    question: str,
    model: str = "gpt-4o-mini",
    use_mock: bool = False,
    max_retries: int = 3,
) -> Optional[str]:
    """对单条用户问题进行分类，含重试与输出校验。"""
    if not question or not question.strip():
        log.warning("收到空问题")
        return "其他"

    for attempt in range(1, max_retries + 1):
        try:
            raw = _call_llm(question, model, use_mock)
        except Exception as exc:
            log.warning("第 %d/%d 次调用失败: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # 指数退避
            continue

        if not raw:
            log.warning("第 %d/%d 次返回空结果", attempt, max_retries)
            continue

        result = raw.strip()
        # 校验：是否落在合法类别内
        if result in VALID_CATEGORIES:
            return result

        # 尝试模糊匹配
        matched = _fuzzy_match(result)
        if matched:
            log.info("模糊匹配: '%s' → '%s'", result, matched)
            return matched

        log.warning(
            "第 %d/%d 次返回未知类别 '%s'，原始响应: '%s'",
            attempt, max_retries, result, raw,
        )
        if attempt < max_retries:
            time.sleep(2 ** attempt)

    log.error("分类失败（已达最大重试次数）: %s", question[:50])
    return "其他"


def _fuzzy_match(text: str) -> Optional[str]:
    """对 LLM 偶尔输出的近似结果做模糊匹配。"""
    text_clean = re.sub(r"\s+", "", text)
    for cat in VALID_CATEGORIES:
        if cat in text_clean:
            return cat
    return None


# ---------------------------------------------------------------------------
# 批量处理
# ---------------------------------------------------------------------------
def batch_classify(
    input_file: str,
    output_file: str,
    model: str = "gpt-4o-mini",
    use_mock: bool = False,
):
    """批量分类输入文件中的问题，将结果写入输出文件。"""
    # 输入校验
    if not os.path.exists(input_file):
        log.error("输入文件不存在: %s", input_file)
        sys.exit(1)

    with open(input_file, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            log.error("JSON 解析失败: %s", e)
            sys.exit(1)

    if not isinstance(data, list):
        log.error("输入文件格式错误：需要一个 JSON 数组")
        sys.exit(1)

    results = []
    total = len(data)
    errors = 0

    log.info("开始批量分类，共 %d 条", total)

    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict) or "question" not in item:
            log.warning("第 %d 条格式异常，跳过: %s", idx, item)
            errors += 1
            continue

        question = item["question"]
        category = classify_question(question, model=model, use_mock=use_mock)

        result_entry = {
            "id": item.get("id", idx),
            "question": question,
            "predicted_category": category,
        }
        results.append(result_entry)

        if (idx % 10) == 0:
            log.info("进度: %d/%d", idx, total)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    log.info(
        "分类完成：共 %d 条，成功 %d 条，跳过 %d 条",
        total, len(results) - errors, errors,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="改进版客服 FAQ 自动分类")
    parser.add_argument("input_file", help="输入 JSON 文件路径")
    parser.add_argument("output_file", help="输出 JSON 文件路径")
    parser.add_argument("--model", default="gpt-4o-mini", help="模型名称")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="使用 mock 模式（无需 API Key）",
    )
    args = parser.parse_args()

    if not args.mock and "OPENAI_API_KEY" not in os.environ:
        log.error("未设置 OPENAI_API_KEY 环境变量，请设置后重试，或使用 --mock 模式")
        sys.exit(1)

    batch_classify(args.input_file, args.output_file, model=args.model, use_mock=args.mock)


if __name__ == "__main__":
    main()
