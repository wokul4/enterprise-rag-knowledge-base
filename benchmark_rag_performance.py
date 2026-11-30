# -*- coding: utf-8 -*-
"""
RAG 标准化性能基准测试
- 不调用 DeepSeek，不产生 LLM API 调用费用
- 先预加载模型并进行完整检索预热
- 再对全部正向题和无答案题重复测试
- 输出 CSV 明细和 JSON 汇总
"""

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import app as rag_app
import evaluate_rag_quality as quality_eval

BASE_DIR = Path(__file__).resolve().parent


def gpu_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def mean_std(values):
    values = [float(v) for v in values if v is not None and v != ""]
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.2f} ± {std:.2f} ms"


def percentile(values, p):
    values = sorted(float(v) for v in values)
    if not values:
        return None
    index = max(0, math.ceil((p / 100) * len(values)) - 1)
    return values[index]


def get_max_reranker_score(results):
    scores = []
    for item in results:
        value = item.get("reranker_score")
        if value is not None:
            try:
                scores.append(float(value))
            except (TypeError, ValueError):
                pass
    return max(scores) if scores else None


def main():
    parser = argparse.ArgumentParser(
        description="RAG 标准化性能基准测试（不调用 DeepSeek）"
    )
    parser.add_argument(
        "--runs", type=int, default=3,
        help="完整测试轮数，默认 3 轮"
    )
    args = parser.parse_args()

    if args.runs < 1:
        raise SystemExit("--runs 必须大于等于 1")

    positive_cases, negative_cases = quality_eval.load_test_cases()
    if rag_app.collection.count() == 0:
        raise SystemExit("ChromaDB 为空，请先启动网页并上传 PDF 完成入库。")

    print("=" * 68)
    print("RAG 标准化性能基准测试")
    print(f"知识库文本块数量：{rag_app.collection.count()}")
    print(f"正向测试题：{len(positive_cases)}")
    print(f"无答案测试题：{len(negative_cases)}")
    print(f"重复轮数：{args.runs}")
    print(f"GPU 可用：{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU：{torch.cuda.get_device_name(0)}")
    print("DeepSeek 调用：关闭")
    print("=" * 68)

    # 模型加载时间单独记录，不混入稳态查询延迟。
    gpu_sync()
    t0 = time.perf_counter()
    rag_app.get_embedding_model()
    gpu_sync()
    embedding_load_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    rag_app.get_reranker_model()
    gpu_sync()
    reranker_load_ms = (time.perf_counter() - t0) * 1000

    print(f"\nEmbedding 模型加载耗时：{embedding_load_ms:.2f} ms")
    print(f"Reranker 模型加载耗时：{reranker_load_ms:.2f} ms")

    # 完整链路预热：首次调用建立 BM25 索引，同时初始化 CUDA 推理上下文。
    warmup_question = positive_cases[0]["question"]
    warmup_records = []
    print("\n开始完整链路预热（不计入正式测试）...")
    for i in range(2):
        gpu_sync()
        t0 = time.perf_counter()
        _, status, timings = rag_app.hybrid_retrieve(
            warmup_question, return_timings=True
        )
        gpu_sync()
        elapsed = (time.perf_counter() - t0) * 1000
        warmup_records.append({
            "warmup": i + 1,
            "elapsed_ms": round(elapsed, 2),
            "bm25_index_get_ms": timings.get("bm25_index_get_ms", ""),
            "bm25_index_cache_hit": timings.get("bm25_index_cache_hit", ""),
            "reranker_inference_ms": timings.get("reranker_inference_ms", ""),
            "status": status,
        })
        print(
            f"预热 {i + 1}/2：{elapsed:.2f} ms；"
            f"BM25缓存命中：{timings.get('bm25_index_cache_hit', '')}；"
            f"Reranker推理：{timings.get('reranker_inference_ms', '')} ms"
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    all_cases = (
        [(case, "positive") for case in positive_cases]
        + [(case, "negative") for case in negative_cases]
    )

    rows = []
    print("\n开始正式测试...")
    for run_index in range(1, args.runs + 1):
        print(f"\n================ 第 {run_index}/{args.runs} 轮 ================")
        for case_index, (case, case_type) in enumerate(all_cases, start=1):
            gpu_sync()
            t0 = time.perf_counter()
            results, status, timings = rag_app.hybrid_retrieve(
                case["question"], return_timings=True
            )
            gpu_sync()
            elapsed_ms = (time.perf_counter() - t0) * 1000

            gate_pass, gate_message = rag_app.check_retrieval_relevance(results)
            best_score = get_max_reranker_score(results)

            metrics = {}
            if case_type == "positive":
                metrics = quality_eval.evaluate_retrieval(case, results)

            row = {
                "run": run_index,
                "case_id": case.get("id", ""),
                "case_type": case_type,
                "question": case.get("question", ""),
                "retrieval_ms": round(elapsed_ms, 2),
                "retrieval_internal_total_ms": timings.get(
                    "retrieval_internal_total_ms", ""
                ),
                "embedding_encode_ms": timings.get("embedding_encode_ms", ""),
                "vector_query_ms": timings.get("vector_query_ms", ""),
                "bm25_index_get_ms": timings.get("bm25_index_get_ms", ""),
                "bm25_index_cache_hit": timings.get(
                    "bm25_index_cache_hit", ""
                ),
                "bm25_search_ms": timings.get("bm25_search_ms", ""),
                "rrf_ms": timings.get("rrf_ms", ""),
                "reranker_inference_ms": timings.get(
                    "reranker_inference_ms", ""
                ),
                "reranker_max_score": (
                    round(best_score, 6) if best_score is not None else ""
                ),
                "gate_pass": bool(gate_pass),
                "gate_message": gate_message,
                "hit_at_3": metrics.get("hit", ""),
                "page_recall_at_3": metrics.get("recall", ""),
                "mrr": metrics.get("mrr", ""),
                "retrieval_status": status,
            }
            rows.append(row)

            print(
                f"[{case_index}/{len(all_cases)}] {case.get('id', '')} "
                f"{elapsed_ms:.2f} ms | "
                f"Reranker {timings.get('reranker_inference_ms', 'N/A')} ms | "
                f"门控 {'通过' if gate_pass else '拒绝'}"
            )

    positive_rows = [r for r in rows if r["case_type"] == "positive"]
    negative_rows = [r for r in rows if r["case_type"] == "negative"]

    retrieval_times = [r["retrieval_ms"] for r in positive_rows]
    reranker_times = [
        r["reranker_inference_ms"] for r in positive_rows
        if r["reranker_inference_ms"] not in ("", None)
    ]
    cache_hits = [
        str(r["bm25_index_cache_hit"]).lower() == "true"
        for r in positive_rows
        if r["bm25_index_cache_hit"] not in ("", None)
    ]

    hit_values = [float(r["hit_at_3"]) for r in positive_rows]
    recall_values = [float(r["page_recall_at_3"]) for r in positive_rows]
    mrr_values = [float(r["mrr"]) for r in positive_rows]
    positive_gate_pass = sum(bool(r["gate_pass"]) for r in positive_rows)
    negative_gate_reject = sum(not bool(r["gate_pass"]) for r in negative_rows)

    print("\n" + "=" * 68)
    print("RAG 标准化性能测试汇总")
    print("=" * 68)
    print(f"正式检索请求数：{len(rows)}")
    print(f"正向请求数：{len(positive_rows)}")
    print(f"无答案请求数：{len(negative_rows)}")

    print("\n【稳态检索性能：正向问题】")
    print(f"平均检索耗时：{mean_std(retrieval_times)}")
    print(f"P50 检索耗时：{percentile(retrieval_times, 50):.2f} ms")
    print(f"P95 检索耗时：{percentile(retrieval_times, 95):.2f} ms")
    print(f"最小检索耗时：{min(retrieval_times):.2f} ms")
    print(f"最大检索耗时：{max(retrieval_times):.2f} ms")
    print(f"Reranker 平均推理耗时：{mean_std(reranker_times)}")
    if cache_hits:
        print(f"BM25 缓存命中：{sum(cache_hits)}/{len(cache_hits)}")

    print("\n【检索质量】")
    print(f"Hit@3：{statistics.mean(hit_values) * 100:.2f}%")
    print(f"Page Recall@3：{statistics.mean(recall_values) * 100:.2f}%")
    print(f"MRR：{statistics.mean(mrr_values):.4f}")
    print(
        f"正向门控通过率：{positive_gate_pass}/{len(positive_rows)} "
        f"({positive_gate_pass / len(positive_rows) * 100:.2f}%)"
    )
    print(
        f"无答案门控拒答率：{negative_gate_reject}/{len(negative_rows)} "
        f"({negative_gate_reject / len(negative_rows) * 100:.2f}%)"
        if negative_rows else "无答案测试题：0"
    )

    if torch.cuda.is_available():
        current_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print("\n【GPU 显存】")
        print(f"当前 PyTorch 显存占用：{current_mb:.2f} MB")
        print(f"本轮峰值 PyTorch 显存占用：{peak_mb:.2f} MB")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = BASE_DIR / f"rag_performance_benchmark_{timestamp}.csv"
    json_path = BASE_DIR / f"rag_performance_benchmark_{timestamp}.json"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runs": args.runs,
        "knowledge_chunk_count": rag_app.collection.count(),
        "positive_case_count": len(positive_cases),
        "negative_case_count": len(negative_cases),
        "embedding_device": "由 app.py 配置决定",
        "reranker_gpu": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "embedding_load_ms": round(embedding_load_ms, 2),
        "reranker_load_ms": round(reranker_load_ms, 2),
        "warmup": warmup_records,
        "positive_retrieval_mean_ms": statistics.mean(retrieval_times),
        "positive_retrieval_std_ms": (
            statistics.stdev(retrieval_times) if len(retrieval_times) > 1 else 0
        ),
        "positive_retrieval_p50_ms": percentile(retrieval_times, 50),
        "positive_retrieval_p95_ms": percentile(retrieval_times, 95),
        "reranker_mean_ms": (
            statistics.mean(reranker_times) if reranker_times else None
        ),
        "hit_at_3": statistics.mean(hit_values),
        "page_recall_at_3": statistics.mean(recall_values),
        "mrr": statistics.mean(mrr_values),
        "positive_gate_pass_rate": positive_gate_pass / len(positive_rows),
        "negative_gate_reject_rate": (
            negative_gate_reject / len(negative_rows) if negative_rows else None
        ),
        "gpu_current_allocated_mb": (
            torch.cuda.memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available() else None
        ),
        "gpu_peak_allocated_mb": (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available() else None
        ),
        "results": rows,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nCSV 明细已保存：{csv_path}")
    print(f"JSON 汇总已保存：{json_path}")
    print("\n注意：本测试只统计检索链路，不包含 DeepSeek 生成和网页网络响应时间。")


if __name__ == "__main__":
    main()
