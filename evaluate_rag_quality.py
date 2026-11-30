# -*- coding: utf-8 -*-
"""
企业知识库 RAG 自动化质量评测

运行：
  python evaluate_rag_quality.py
      只运行检索和相关性门控，不调用 DeepSeek。

  python evaluate_rag_quality.py --with-llm
      调用 DeepSeek 生成答案并执行二次证据复核，会产生 API 调用费用。

本文件与 app.py、test_cases.json 放在同一目录。
app.py 必须是包含 hybrid_retrieve、check_retrieval_relevance、
generate_rag_answer 和 verify_rag_answer 的混合检索可靠版。
"""

import argparse
import csv
import json
import re
import unicodedata
import statistics
import time
from datetime import datetime
from pathlib import Path

import app as rag_app

BASE_DIR = Path(__file__).resolve().parent
TEST_CASES_PATH = BASE_DIR / "test_cases.json"
TOP_K = 3

# 完整拒答：只判断答案开头是否明确表示无法回答，避免把普通前缀或局部保留说明误判为整题拒答。
FULL_REFUSAL_MARKERS = [
    "根据当前知识库检索结果，未找到足够相关的证据",
    "根据当前知识库资料，无法确定该问题",
    "根据当前知识库资料，无法回答该问题",
    "当前知识库资料不足以回答该问题",
    "资料不足以回答该问题",
    "证据不足以回答该问题",
    "无法从当前知识库回答该问题",
    "无法回答该问题"
]

# 部分保留说明：答案已回答可确认部分，但对未被资料覆盖的细节作出说明。
PARTIAL_ABSTENTION_MARKERS = [
    "无法确定", "无法回答", "无法从当前知识库", "资料不足",
    "证据不足", "未找到足够", "没有提供", "未提供相关",
    "无法判断", "不能确定"
]


def load_test_cases():
    if not TEST_CASES_PATH.exists():
        raise SystemExit(
            f"找不到测试集文件：{TEST_CASES_PATH}\n"
            "请将 test_cases.json 放在本脚本同一目录。"
        )
    with TEST_CASES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    positive = data.get("positive_cases", [])
    negative = data.get("negative_cases", [])
    if not positive:
        raise SystemExit("test_cases.json 中没有 positive_cases。")
    return positive, negative


def normalize_text(text):
    """统一全角/半角字符，并移除空白和常见标点，减少格式差异造成的误判。"""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[\s，。；：、‘’“”（）()\[\]【】!?！？,.<>《》]", "", text)


def keyword_answer_check(answer, expected_groups):
    """每个关键词组至少命中一个词；纯数字使用完整数字匹配。"""
    normalized = normalize_text(answer)
    failed = []
    for group in expected_groups or []:
        matched = False
        for keyword in group:
            key = normalize_text(keyword)
            if not key:
                continue
            if key.isdigit():
                if re.search(rf"(?<!\d){re.escape(key)}(?!\d)", normalized):
                    matched = True
                    break
            elif key in normalized:
                matched = True
                break
        if not matched:
            failed.append(" / ".join(group))
    return len(failed) == 0, failed


def is_refusal(answer):
    """判断整段回答是否以明确拒答开头，而不是只要出现局部保留语就算拒答。"""
    text = str(answer or "").strip()
    if not text:
        return False
    first_segment = re.split(r"[\n。！？]", text, maxsplit=1)[0].strip()
    return any(marker in first_segment for marker in FULL_REFUSAL_MARKERS)


def has_partial_abstention(answer):
    """检测回答中是否对未被证据覆盖的局部信息作出保留说明。"""
    text = str(answer or "")
    return any(marker in text for marker in PARTIAL_ABSTENTION_MARKERS)


def get_relevant_page_groups(case):
    """同组页码为可替代证据页；命中其中任意一页即可覆盖该组。"""
    groups = case.get("relevant_page_groups")
    if groups is None:
        groups = [[page] for page in case.get("relevant_pages", [])]
    output = []
    for group in groups:
        pages = set()
        for page in group:
            try:
                pages.add(int(page))
            except (TypeError, ValueError):
                pass
        if pages:
            output.append(pages)
    return output


def evaluate_retrieval(case, results):
    source_hint = str(case.get("source_hint", "")).lower()
    page_groups = get_relevant_page_groups(case)
    covered = set()
    found_pages = set()
    first_rank = None

    for rank, item in enumerate(results, start=1):
        source = str(item.get("source", "")).lower()
        if source_hint not in source:
            continue
        try:
            page = int(item.get("page"))
        except (TypeError, ValueError):
            continue
        for group_index, page_group in enumerate(page_groups):
            if page in page_group:
                covered.add(group_index)
                found_pages.add(page)
                if first_rank is None:
                    first_rank = rank
                break

    total_groups = len(page_groups)
    return {
        "hit": 1 if covered else 0,
        "recall": len(covered) / total_groups if total_groups else 0.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "found_pages": sorted(found_pages),
        "covered_groups": len(covered),
        "total_groups": total_groups
    }


def max_reranker_score(results):
    scores = []
    for item in results:
        value = item.get("reranker_score")
        if value is not None:
            try:
                scores.append(float(value))
            except (TypeError, ValueError):
                pass
    return max(scores) if scores else None


def serialize_results(results):
    parts = []
    for rank, item in enumerate(results, start=1):
        text = str(item.get("text", "")).replace("\n", " ")[:500]
        parts.append(
            f"rank={rank}; source={item.get('source')}; page={item.get('page')}; "
            f"chunk={item.get('chunk_index')}; reranker={item.get('reranker_score')}; "
            f"rrf={item.get('rrf_score')}; vector_rank={item.get('vector_rank')}; "
            f"bm25_rank={item.get('bm25_rank')}; text={text}"
        )
    return " || ".join(parts)


def run_one_case(case, case_type, run_llm):
    row = {
        "case_type": case_type,
        "id": case.get("id", ""),
        "question": case.get("question", ""),
        "expected_source": case.get("source_hint", ""),
        "expected_page_groups": json.dumps(
            case.get("relevant_page_groups", case.get("relevant_pages", [])),
            ensure_ascii=False
        ),
        "retrieval_status": "",
        "retrieval_ms": "",
        "collection_count_ms": "",
        "embedding_model_get_ms": "",
        "embedding_encode_ms": "",
        "vector_query_ms": "",
        "vector_result_processing_ms": "",
        "bm25_index_get_ms": "",
        "bm25_index_cache_hit": "",
        "bm25_search_ms": "",
        "rrf_ms": "",
        "reranker_model_get_ms": "",
        "reranker_inference_ms": "",
        "reranker_sort_ms": "",
        "retrieval_internal_total_ms": "",
        "retrieval_timings_json": "",
        "reranker_max_score": "",
        "gate_pass": "",
        "gate_message": "",
        "hit_at_3": "",
        "page_recall_at_3": "",
        "mrr": "",
        "retrieved_results": "",
        "generation_ms": "",
        "verification_ms": "",
        "total_ms": "",
        "draft_answer": "",
        "draft_keyword_check": "未评测",
        "draft_failed_keyword_groups": "",
        "answer_keyword_check": "未评测",
        "failed_keyword_groups": "",
        "refusal_detected": "未评测",
        "partial_abstention_detected": "未评测",
        "final_answer": "",
        "answer_verification": "",
        "error": ""
    }

    total_start = time.perf_counter()
    try:
        retrieval_start = time.perf_counter()
        results, status, retrieval_timings = rag_app.hybrid_retrieve(
            case["question"],
            return_timings=True
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        gate_pass, gate_message = rag_app.check_retrieval_relevance(results)
        best_score = max_reranker_score(results)

        row["retrieval_status"] = status
        row["retrieval_ms"] = round(retrieval_ms, 2)

        timing_fields = [
            "collection_count_ms",
            "embedding_model_get_ms",
            "embedding_encode_ms",
            "vector_query_ms",
            "vector_result_processing_ms",
            "bm25_index_get_ms",
            "bm25_index_cache_hit",
            "bm25_search_ms",
            "rrf_ms",
            "reranker_model_get_ms",
            "reranker_inference_ms",
            "reranker_sort_ms",
            "retrieval_internal_total_ms"
        ]
        for field in timing_fields:
            row[field] = retrieval_timings.get(field, "")
        row["retrieval_timings_json"] = json.dumps(
            retrieval_timings,
            ensure_ascii=False
        )
        row["reranker_max_score"] = round(best_score, 6) if best_score is not None else ""
        row["gate_pass"] = bool(gate_pass)
        row["gate_message"] = gate_message
        row["retrieved_results"] = serialize_results(results)

        if case_type == "positive":
            metrics = evaluate_retrieval(case, results)
            row["hit_at_3"] = metrics["hit"]
            row["page_recall_at_3"] = round(metrics["recall"], 4)
            row["mrr"] = round(metrics["mrr"], 4)

        if not gate_pass:
            answer = (
                "根据当前知识库检索结果，未找到足够相关的证据，"
                "系统已停止生成答案。"
            )
            verification_message = "相关性门控未通过，已执行拒答保护。"
        elif run_llm:
            generation_start = time.perf_counter()
            draft_answer = rag_app.generate_rag_answer(case["question"], results)
            row["draft_answer"] = draft_answer
            if case_type == "positive":
                draft_passed, draft_failed = keyword_answer_check(
                    draft_answer, case.get("expected_groups", [])
                )
                row["draft_keyword_check"] = "通过" if draft_passed else "未通过"
                row["draft_failed_keyword_groups"] = "；".join(draft_failed)

            row["generation_ms"] = round(
                (time.perf_counter() - generation_start) * 1000, 2
            )

            verification_start = time.perf_counter()
            answer, verification_message = rag_app.verify_rag_answer(
                case["question"], results, draft_answer
            )
            row["verification_ms"] = round(
                (time.perf_counter() - verification_start) * 1000, 2
            )
        else:
            answer = "（本次未调用DeepSeek；仅完成检索与门控评测）"
            verification_message = ""

        row["final_answer"] = answer
        row["answer_verification"] = verification_message

        if case_type == "positive" and run_llm:
            passed, failed = keyword_answer_check(
                answer, case.get("expected_groups", [])
            )
            row["answer_keyword_check"] = "通过" if passed else "未通过"
            row["failed_keyword_groups"] = "；".join(failed)
            full_refusal = is_refusal(answer)
            row["refusal_detected"] = bool(full_refusal)
            row["partial_abstention_detected"] = bool(
                has_partial_abstention(answer) and not full_refusal
            )

        elif case_type == "negative":
            refused = (not gate_pass) or (run_llm and is_refusal(answer))
            row["refusal_detected"] = bool(refused)
            row["partial_abstention_detected"] = False
            if run_llm:
                row["answer_keyword_check"] = "正确拒答" if refused else "疑似未拒答"
            else:
                row["answer_keyword_check"] = "门控已拒答" if not gate_pass else "门控未拒答"

    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"

    row["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
    return row


def mean_std_text(values, digits=4):
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def print_summary(rows, run_llm):
    positives = [r for r in rows if r["case_type"] == "positive" and not r["error"]]
    negatives = [r for r in rows if r["case_type"] == "negative" and not r["error"]]

    print("\n" + "=" * 68)
    print("RAG 自动评测汇总")
    print("=" * 68)

    if positives:
        hit = [float(r["hit_at_3"]) for r in positives]
        recall = [float(r["page_recall_at_3"]) for r in positives]
        mrr = [float(r["mrr"]) for r in positives]
        times = [float(r["retrieval_ms"]) for r in positives]
        gate = [bool(r["gate_pass"]) for r in positives]
        print("\n【正向问题：检索质量】")
        print(f"Hit@3：{statistics.mean(hit) * 100:.2f}%")
        print(f"Page Recall@3：{statistics.mean(recall) * 100:.2f}%")
        print(f"MRR：{statistics.mean(mrr):.4f}")
        print(f"平均检索耗时：{mean_std_text(times, 2)} ms")
        print(f"正向门控通过率：{sum(gate)}/{len(gate)}（{statistics.mean(gate) * 100:.2f}%）")

        print("\n【正向问题：检索阶段耗时拆分】")
        stage_fields = [
            ("collection_count_ms", "ChromaDB数量查询"),
            ("embedding_model_get_ms", "Embedding模型获取"),
            ("embedding_encode_ms", "Embedding问题编码"),
            ("vector_query_ms", "ChromaDB向量查询"),
            ("vector_result_processing_ms", "向量结果整理"),
            ("bm25_index_get_ms", "BM25索引获取/首次构建"),
            ("bm25_search_ms", "BM25关键词检索"),
            ("rrf_ms", "加权RRF融合"),
            ("reranker_model_get_ms", "Reranker模型获取"),
            ("reranker_inference_ms", "Reranker模型推理"),
            ("reranker_sort_ms", "Reranker结果排序")
        ]
        for field, label in stage_fields:
            values = [
                float(r[field]) for r in positives
                if r.get(field) not in ("", None)
            ]
            if values:
                print(f"{label}：{mean_std_text(values, 2)} ms")

        cache_hits = [
            bool(r["bm25_index_cache_hit"])
            for r in positives
            if r.get("bm25_index_cache_hit") not in ("", None)
        ]
        if cache_hits:
            print(f"BM25索引缓存命中：{sum(cache_hits)}/{len(cache_hits)}")

        warm_times = [
            float(r["retrieval_ms"])
            for r in positives
            if r.get("bm25_index_cache_hit") is True
            or str(r.get("bm25_index_cache_hit")).lower() == "true"
        ]
        if warm_times:
            print(f"BM25缓存命中后的平均检索耗时：{mean_std_text(warm_times, 2)} ms")

    if negatives:
        rejects = [not bool(r["gate_pass"]) for r in negatives]
        times = [float(r["retrieval_ms"]) for r in negatives]
        print("\n【无答案问题：拒答保护】")
        print(f"门控拒答率：{sum(rejects)}/{len(rejects)}（{statistics.mean(rejects) * 100:.2f}%）")
        if run_llm:
            refusal = [bool(r["refusal_detected"]) for r in negatives]
            print(f"最终拒答率：{sum(refusal)}/{len(refusal)}（{statistics.mean(refusal) * 100:.2f}%）")
        print(f"无答案题平均检索耗时：{mean_std_text(times, 2)} ms")

    if run_llm and positives:
        evaluated = [r for r in positives if r["answer_keyword_check"] in ("通过", "未通过")]
        if evaluated:
            passed = sum(r["answer_keyword_check"] == "通过" for r in evaluated)
            print("\n【正向问题：答案关键词初筛】")
            print(f"关键词组通过率：{passed}/{len(evaluated)}（{passed / len(evaluated) * 100:.2f}%）")
            print("注意：关键词规则只用于自动初筛，不等于人工语义准确率。")

    pos_scores = [
        float(r["reranker_max_score"]) for r in positives
        if r["reranker_max_score"] != ""
    ]
    neg_scores = [
        float(r["reranker_max_score"]) for r in negatives
        if r["reranker_max_score"] != ""
    ]
    if pos_scores and neg_scores:
        min_pos = min(pos_scores)
        max_neg = max(neg_scores)
        print("\n【门控阈值校准参考】")
        print(f"正向题最低最高分：{min_pos:.4f}")
        print(f"无答案题最高分：{max_neg:.4f}")
        if max_neg < min_pos:
            candidate = (max_neg + min_pos) / 2
            print(f"当前样本可考察的候选阈值：{candidate:.4f}")
            print("仅供下一轮验证，不会自动修改 .env 或 app.py。")
        else:
            print("正负样本分数存在重叠，暂不建议仅靠单一分数阈值区分。")

    print("\n评测边界：")
    print("- Hit@3、Page Recall@3、MRR评价检索结果是否覆盖标注证据页。")
    print("- Reranker分数不是概率，不能直接解释为答案正确概率。")
    print("- 关键词组通过率是规则初筛，仍需人工抽查答案原文。")
    print("- 当前只有两道已记录的无答案题，不能据此宣称已全面解决幻觉问题。")


def main():
    parser = argparse.ArgumentParser(description="企业知识库 RAG 自动化质量评测")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="调用DeepSeek生成答案并执行二次证据复核，会产生API调用费用。"
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="只评测指定题目ID，可重复使用，例如：--case Q08"
    )
    args = parser.parse_args()

    required = [
        "hybrid_retrieve", "check_retrieval_relevance",
        "generate_rag_answer", "verify_rag_answer"
    ]
    missing = [name for name in required if not hasattr(rag_app, name)]
    if missing:
        raise SystemExit(
            "当前 app.py 不是混合检索可靠版，缺少函数："
            + ", ".join(missing)
            + "\n请确认 app.py 使用的是 app_hybrid_reliable 版本。"
        )

    positive_cases, negative_cases = load_test_cases()

    all_cases = [(case, "positive") for case in positive_cases]
    all_cases += [(case, "negative") for case in negative_cases]

    if args.case_ids:
        requested_ids = {item.strip().upper() for item in args.case_ids if item.strip()}
        available_ids = {str(case.get("id", "")).upper() for case, _ in all_cases}
        unknown_ids = requested_ids - available_ids
        if unknown_ids:
            raise SystemExit(
                "测试集不存在以下题目ID：" + ", ".join(sorted(unknown_ids))
            )
        all_cases = [
            (case, case_type)
            for case, case_type in all_cases
            if str(case.get("id", "")).upper() in requested_ids
        ]
        print("本次仅评测指定题目：", ", ".join(sorted(requested_ids)))

    positive_cases = [case for case, kind in all_cases if kind == "positive"]
    negative_cases = [case for case, kind in all_cases if kind == "negative"]

    chunk_count = rag_app.collection.count()
    if chunk_count == 0:
        raise SystemExit("当前 ChromaDB 为空。请先在网页上传 PDF 并完成入库。")
    if args.with_llm and rag_app.deepseek_client is None:
        raise SystemExit("没有检测到 DeepSeek API Key，请检查项目目录中的 .env。")

    print("=" * 68)
    print("企业知识库 RAG 自动化质量评测")
    print(f"知识库文本块数量：{chunk_count}")
    print(f"正向测试题：{len(positive_cases)}")
    print(f"无答案测试题：{len(negative_cases)}")
    print(f"BM25权重：{rag_app.BM25_WEIGHT:.0%}")
    print(f"向量权重：{rag_app.VECTOR_WEIGHT:.0%}")
    print(f"RRF k：{rag_app.RRF_K}")
    print(f"Reranker门控阈值：{rag_app.MIN_RERANKER_SCORE:.4f}")
    print(f"DeepSeek生成与复核：{'开启' if args.with_llm else '关闭'}")
    print("=" * 68)

    # 单独记录模型预加载耗时；单题检索耗时不包含模型首次加载时间。
    print("\n正在加载Embedding模型...")
    preload_start = time.perf_counter()
    rag_app.get_embedding_model()
    embedding_preload_ms = (time.perf_counter() - preload_start) * 1000

    print("正在加载BGE Reranker模型...")
    preload_start = time.perf_counter()
    rag_app.get_reranker_model()
    reranker_preload_ms = (time.perf_counter() - preload_start) * 1000

    print(
        "模型加载完成。Embedding预加载耗时："
        f"{embedding_preload_ms:.2f} ms；"
        f"Reranker预加载耗时：{reranker_preload_ms:.2f} ms。"
    )
    print("开始评测（模型预加载时间不计入单题检索耗时）。")

    rows = []

    for index, (case, case_type) in enumerate(all_cases, start=1):
        print(f"\n[{index}/{len(all_cases)}] {case['id']}：{case['question']}")
        row = run_one_case(case, case_type, args.with_llm)
        rows.append(row)

        if row["error"]:
            print("  评测失败：", row["error"])
            continue

        print(f"  检索耗时：{row['retrieval_ms']} ms")
        print(f"  Reranker最高分：{row['reranker_max_score']}")
        print(f"  门控：{'通过' if row['gate_pass'] else '拒绝'}")
        print(f"  门控说明：{row['gate_message']}")
        if case_type == "positive":
            print(
                f"  Hit@3={row['hit_at_3']}，"
                f"Page Recall@3={row['page_recall_at_3']}，MRR={row['mrr']}"
            )
        if args.with_llm:
            if case_type == "positive":
                print(f"  生成初稿关键词检查：{row['draft_keyword_check']}")
            print(f"  最终答案初筛：{row['answer_keyword_check']}")
            print(f"  最终答案：{row['final_answer'][:300]}")
        elif case_type == "negative":
            print(f"  无答案题门控结果：{row['answer_keyword_check']}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = BASE_DIR / f"rag_quality_results_{timestamp}.csv"
    json_path = BASE_DIR / f"rag_quality_summary_{timestamp}.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print_summary(rows, args.with_llm)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "knowledge_chunk_count": chunk_count,
        "positive_case_count": len(positive_cases),
        "negative_case_count": len(negative_cases),
        "with_llm": args.with_llm,
        "embedding_preload_ms": round(embedding_preload_ms, 2),
        "reranker_preload_ms": round(reranker_preload_ms, 2),
        "bm25_weight": rag_app.BM25_WEIGHT,
        "vector_weight": rag_app.VECTOR_WEIGHT,
        "rrf_k": rag_app.RRF_K,
        "min_reranker_score": rag_app.MIN_RERANKER_SCORE,
        "results": rows
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"\n逐题结果已保存：{csv_path}")
    print(f"完整汇总已保存：{json_path}")


if __name__ == "__main__":
    main()
