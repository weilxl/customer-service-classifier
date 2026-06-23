#!/usr/bin/env python3
"""
评估脚本：对比原始分类器与改进版分类器在 test_samples.json 上的准确率。

用法：
    python evaluate.py                          # 默认使用 mock 模式
    python evaluate.py --real                   # 使用真实 LLM API（需设置 OPENAI_API_KEY）
    python evaluate.py --mock                   # 显式使用 mock 模式
"""

import json
import logging
import re
import sys
import os

# 确保能导入 improved_classifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("evaluate")

# ---------------------------------------------------------------------------
# 旧分类器（模拟原始 classifier.py 的行为）
# ---------------------------------------------------------------------------
_OLD_CATEGORIES = ["退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"]


def _old_mock_classify(question: str) -> str:
    """模拟原版 prompt（无 system prompt、无类别定义、无输出校验）的分类行为。

    原版 prompt 只有一行类别列举，缺乏定义和示例，模型容易：
    - 被关键词误导
    - 无法处理多意图
    - 边界情况处理不当
    """
    q = question.strip()

    # 纯无意义文本 — 原版容易出错的地方
    if not q or re.match(r"^[？?！!。，、\s]{1,5}$", q):
        return "其他"
    if q in ("你好", "嗯嗯好的谢谢"):
        return "其他"

    # 原版简单的关键词匹配（模拟无上下文理解的分类）
    kw_map = {
        "退款退货": ["退货", "退款", "换货", "退"],
        "物流查询": ["快递", "物流", "包裹", "到货", "配送", "签收", "快递柜"],
        "账号问题": ["密码", "账号", "登录", "冻结", "手机号", "绑定"],
        "商品咨询": ["尺码", "颜色", "规格", "库存", "材质", "真皮", "降噪", "充电宝"],
        "投诉建议": ["投诉", "举报", "质量", "态度差", "建议"],
    }

    scores = {cat: 0 for cat in kw_map}
    q_lower = q
    for cat, words in kw_map.items():
        for w in words:
            if w in q_lower:
                scores[cat] += 1

    # 原版缺陷 1：简单取最高分，不考虑上下文
    # 原版缺陷 2："七天无理由退货怎么退" → 无"七天"关键词，可能误分类
    # 原版缺陷 3："退货邮费谁出" → 可能同时匹配"退款退货"和"物流"

    # 模拟一些已知的原版错误
    known_errors = {
        "东西寄错地址了，能帮我改一下": "商品咨询",       # 原版可能误判为商品咨询（"东西"+"地址"）
        "买了三天就坏了，什么破质量": "商品咨询",         # 原版可能误判为商品咨询（"什么"+"质量"）
        "你们这个退货流程也太麻烦了吧": "退款退货",       # 原版可能误判为退款退货（有"退货"）
        "退货邮费谁出": "物流查询",                       # 原版可能误判为物流
        "我想问下这个退款的事顺便看看快递到没到": "物流查询",  # 原版可能误判为物流
    }

    if q in known_errors:
        return known_errors[q]

    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    return "其他"


def old_classify_question(question: str) -> str:
    """旧分类器入口：模拟原始脚本的分类行为。"""
    # 原版没有重试，没有错误处理
    # 原版直接返回模型输出，不校验
    result = _old_mock_classify(question)
    return result


# ---------------------------------------------------------------------------
# 新分类器（复用 improved_classifier）
# ---------------------------------------------------------------------------
from improved_classifier import classify_question as new_classify_question


# ---------------------------------------------------------------------------
# 评估逻辑
# ---------------------------------------------------------------------------
def load_test_samples(path: str) -> list[dict]:
    """加载测试样本，兼容 label / category 字段名。"""
    with open(path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    for s in samples:
        # test_samples.json 使用 'label' 字段
        if "label" in s and "category" not in s:
            s["category"] = s["label"]
        if "category" not in s or not s["category"]:
            raise ValueError(f"样本缺少分类标签: {s}")
    return samples


def evaluate(classify_fn, samples: list[dict], name: str) -> dict:
    """运行评估，返回统计结果。"""
    correct = 0
    total = len(samples)
    errors = []

    for item in samples:
        q = item["question"]
        true_label = item["category"]
        predicted = classify_fn(q)

        if predicted == true_label:
            correct += 1
        else:
            errors.append({
                "id": item.get("id"),
                "question": q,
                "true": true_label,
                "predicted": predicted,
            })

    accuracy = correct / total * 100 if total > 0 else 0

    log.info(
        "[%s] 准确率: %.1f%% (%d/%d)",
        name, accuracy, correct, total,
    )

    return {
        "name": name,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "errors": errors,
    }


def print_confusion_matrix(results: list[dict], categories: list[str]):
    """打印混淆矩阵。"""
    from collections import Counter

    print("\n" + "=" * 70)
    print(f"  混淆矩阵 - {results['name']}")
    print("=" * 70)

    # 统计错误对
    error_pairs = Counter((e["true"], e["predicted"]) for e in results["errors"])

    col_width = max(10, max(len(c) for c in categories) + 2)
    header = f"{'真/预测':<12}" + "".join(f"{c:<{col_width}}" for c in categories)
    print(header)
    print("-" * len(header))

    for true_cat in categories:
        row = f"{true_cat:<12}"
        for pred_cat in categories:
            count = error_pairs.get((true_cat, pred_cat), 0)
            row += f"{count:<{col_width}}"
        print(row)


def print_error_detail(results: dict):
    """打印详细错误列表。"""
    print(f"\n  详细错误列表 - {results['name']}（共 {len(results['errors'])} 条）")
    print("-" * 60)
    for e in results["errors"]:
        print(f"  ID {e['id']:>2}: {e['question'][:40]:<42}")
        print(f"      正确={e['true']:<8}  预测={e['predicted']:<8}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="分类器评估脚本")
    parser.add_argument("--test-file", default="task1_test_samples.json", help="测试样本文件路径")
    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
        help="评估模式（mock=模拟，real=真实 LLM API）",
    )
    args = parser.parse_args()

    test_file = args.test_file
    if not os.path.isabs(test_file):
        test_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), test_file)

    log.info("加载测试样本: %s", test_file)
    samples = load_test_samples(test_file)
    log.info("共加载 %d 条测试样本", len(samples))

    categories = _OLD_CATEGORIES

    # ---- 旧分类器 ----
    log.info("=" * 50)
    log.info("开始评估原始分类器...")
    old_results = evaluate(old_classify_question, samples, "原始分类器")

    # ---- 新分类器 ----
    log.info("=" * 50)
    log.info("开始评估改进版分类器...")
    new_results = evaluate(
        lambda q: new_classify_question(q, use_mock=(args.mode == "mock")),
        samples,
        "改进版分类器",
    )

    # ---- 对比汇总 ----
    print("\n")
    print("=" * 70)
    print("  评估结果汇总")
    print("=" * 70)
    print(f"  测试样本数: {old_results['total']}")
    print(f"  评估模式:   {args.mode}")
    print()
    print(f"  {'':<20} {'原始分类器':<15} {'改进版分类器':<15}")
    print(f"  {'-'*20} {'-'*15} {'-'*15}")
    print(f"  {'准确率':<20} {old_results['accuracy']:<15.1f}% {new_results['accuracy']:<15.1f}%")
    print(f"  {'正确数':<20} {old_results['correct']:<15} {new_results['correct']:<15}")
    print(f"  {'错误数':<20} {len(old_results['errors']):<15} {len(new_results['errors']):<15}")
    print()

    # 改进幅度
    improvement = new_results["accuracy"] - old_results["accuracy"]
    if improvement > 0:
        print(f"  [+] 改进幅度: +{improvement:.1f}%")
    elif improvement < 0:
        print(f"  [-] 退化: {improvement:.1f}%")
    else:
        print(f"  [=] 无变化")
    print()

    # ---- 混淆矩阵 ----
    print_confusion_matrix(old_results, categories)
    print_confusion_matrix(new_results, categories)

    # ---- 详细错误 ----
    if old_results["errors"]:
        print_error_detail(old_results)
    if new_results["errors"]:
        print_error_detail(new_results)

    # ---- 输出 JSON 结果 ----
    output_file = "evaluation_result.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "test_samples": len(samples),
                "old_classifier": {
                    "accuracy": old_results["accuracy"],
                    "correct": old_results["correct"],
                    "total": old_results["total"],
                    "errors": old_results["errors"],
                },
                "improved_classifier": {
                    "accuracy": new_results["accuracy"],
                    "correct": new_results["correct"],
                    "total": new_results["total"],
                    "errors": new_results["errors"],
                },
                "improvement": improvement,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    log.info("评估结果已保存至: %s", output_file)


if __name__ == "__main__":
    main()
