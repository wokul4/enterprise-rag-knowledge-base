# -*- coding: utf-8 -*-
"""
企业知识库 RAG 并发压力测试
适配当前 app.py：
- POST /search
- 表单字段 question
- Flask 返回 HTML
- 统计完整检索 + DeepSeek生成 + 二次证据复核链路

测试问题默认从脚本目录的 test_cases.json（或 concurrency_questions.json）
读取 positive_cases，也可以用 --questions-file 显式指定；都找不到时使用
内置示例问题，仅用于连通性验证。

本脚本只发送测试请求，不修改 app.py、ChromaDB 或知识库数据。
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# 内置通用示例问题：仅用于没有提供测试问题文件时的连通性/压力验证。
# 这类问题不保证在任意知识库中命中，门控拒答会被单独统计为 gate_rejected，
# 不会被误判为服务故障。真实压测请通过 --questions-file 指定自己知识库的问题。
DEFAULT_QUESTIONS = [
    "示例员工手册规定，连续请假超过三个工作日需要经过谁审批？",
    "示例设备说明书里，温湿度数据默认多久记录一次？",
    "示例平台文档中，动态分数题目应选择哪种题目类型？",
    "示例制度里，员工对考勤记录有异议应在几天内提出？",
]

QUESTIONS = list(DEFAULT_QUESTIONS)

# 显式指定则该路径必须存在；未指定时按文件名在脚本目录依次探测。
QUESTION_FILE_CANDIDATES = ("test_cases.json", "concurrency_questions.json")


def load_questions(questions_file=None):
    """读取压测问题列表。

    支持三种 JSON 结构：
    1. evaluate_rag_quality.py 的 {"positive_cases": [{"question": "..."}]}
    2. {"questions": ["...", "..."]}
    3. ["...", "..."]
    找不到任何文件时返回 None，由调用方回退到内置示例问题。
    """
    if questions_file:
        candidates = [Path(questions_file)]
    else:
        base_dir = Path(__file__).resolve().parent
        candidates = [base_dir / name for name in QUESTION_FILE_CANDIDATES]

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法解析测试问题文件 {candidate}：{exc}") from exc

        if isinstance(payload, dict):
            if isinstance(payload.get("positive_cases"), list):
                raw_questions = [
                    item.get("question") for item in payload["positive_cases"]
                    if isinstance(item, dict)
                ]
            elif isinstance(payload.get("questions"), list):
                raw_questions = payload["questions"]
            else:
                raise ValueError(
                    f"测试问题文件 {candidate} 需要 positive_cases 或 questions 字段"
                )
        elif isinstance(payload, list):
            raw_questions = payload
        else:
            raise ValueError(f"测试问题文件 {candidate} 的顶层必须是对象或数组")

        cleaned = [str(item).strip() for item in raw_questions if str(item or "").strip()]
        if not cleaned:
            raise ValueError(f"测试问题文件 {candidate} 中没有有效问题")
        return cleaned, str(candidate)

    if questions_file:
        raise ValueError(f"指定的测试问题文件不存在：{questions_file}")
    return None


def percentile(values, p):
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def classify_response(http_status, html, transport_error=None):
    if transport_error:
        return "transport_error"

    if http_status != 200:
        return "http_error"

    if "知识库检索失败" in html:
        return "retrieval_error"

    if "AI回答生成失败" in html:
        return "generation_error"

    if (
        "相关性门控未通过" in html
        or "系统已停止生成答案" in html
        or "未找到足够相关的证据" in html
    ):
        return "gate_rejected"

    if (
        "二次核验服务暂不可用" in html
        or "二次核验未返回有效内容" in html
        or "来源引用校验未通过" in html
        or "未检测到标准来源标注" in html
        or "Reranker暂不可用" in html
    ):
        return "partial"

    if "DeepSeek已完成回答生成流程" in html:
        return "success"

    return "unexpected_response"


def send_request(url, question, timeout, barrier=None, phase="test",
                 level=None, round_no=None, worker=None):
    if barrier is not None:
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            return {
                "phase": phase,
                "concurrency": level,
                "round": round_no,
                "worker": worker,
                "question": question,
                "status": "barrier_error",
                "http_status": None,
                "latency_ms": None,
                "error": "并发同步屏障等待失败",
            }

    start = time.perf_counter()
    http_status = None
    html = ""
    error_text = ""

    payload = urlencode({"question": question}).encode("utf-8")
    request = Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "User-Agent": "RAG-Concurrency-Benchmark/1.0",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            http_status = response.status
            charset = response.headers.get_content_charset() or "utf-8"
            html = response.read().decode(charset, errors="replace")
    except HTTPError as exc:
        http_status = exc.code
        try:
            html = exc.read().decode("utf-8", errors="replace")
        except Exception:
            html = ""
        error_text = f"HTTP {exc.code}: {exc.reason}"
    except (URLError, TimeoutError, OSError) as exc:
        error_text = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"

    elapsed_ms = (time.perf_counter() - start) * 1000
    status = classify_response(http_status, html, error_text or None)

    return {
        "phase": phase,
        "concurrency": level,
        "round": round_no,
        "worker": worker,
        "question": question,
        "status": status,
        "http_status": http_status,
        "latency_ms": round(elapsed_ms, 2),
        "error": error_text,
    }


class GpuSampler:
    """在压力测试期间周期性采集 nvidia-smi 指标；不可用时自动跳过。"""

    def __init__(self, interval=0.5):
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = []
        self.available = True

    def _sample_once(self):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if result.returncode != 0 or not result.stdout.strip():
                self.available = False
                return

            first_line = result.stdout.strip().splitlines()[0]
            parts = [item.strip() for item in first_line.split(",")]
            if len(parts) < 4:
                self.available = False
                return

            self.samples.append({
                "gpu_util_percent": float(parts[0]),
                "memory_used_mb": float(parts[1]),
                "memory_total_mb": float(parts[2]),
                "temperature_c": float(parts[3]),
            })
        except Exception:
            self.available = False

    def _run(self):
        while not self.stop_event.is_set():
            self._sample_once()
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def summary(self):
        if not self.available or not self.samples:
            return {"available": False, "message": "未能读取 nvidia-smi 采样数据"}

        return {
            "available": True,
            "sample_count": len(self.samples),
            "max_gpu_util_percent": max(x["gpu_util_percent"] for x in self.samples),
            "avg_gpu_util_percent": round(
                statistics.mean(x["gpu_util_percent"] for x in self.samples), 2
            ),
            "max_memory_used_mb": max(x["memory_used_mb"] for x in self.samples),
            "memory_total_mb": self.samples[-1]["memory_total_mb"],
            "max_temperature_c": max(x["temperature_c"] for x in self.samples),
        }


def parse_levels(value):
    try:
        levels = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("并发级别必须是逗号分隔的正整数，例如 1,2,5")

    if not levels or any(item < 1 for item in levels):
        raise argparse.ArgumentTypeError("并发级别必须是正整数")
    if len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("并发级别不能重复")
    return levels


def summarize_stage(level, results, wall_seconds):
    latencies = [
        item["latency_ms"]
        for item in results
        if item["latency_ms"] is not None
    ]

    counts = {}
    for item in results:
        counts[item["status"]] = counts.get(item["status"], 0) + 1

    total = len(results)
    success = counts.get("success", 0)
    partial = counts.get("partial", 0)
    rejected = counts.get("gate_rejected", 0)
    failures = sum(
        value for key, value in counts.items()
        if key not in ("success", "partial", "gate_rejected")
    )

    return {
        "concurrency": level,
        "requests": total,
        "wall_time_seconds": round(wall_seconds, 2),
        "throughput_requests_per_second": round(total / wall_seconds, 3)
        if wall_seconds > 0 else 0,
        "success": success,
        "partial": partial,
        "gate_rejected": rejected,
        "failures": failures,
        "status_counts": counts,
        "latency_avg_ms": round(statistics.mean(latencies), 2) if latencies else None,
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_min_ms": round(min(latencies), 2) if latencies else None,
        "latency_max_ms": round(max(latencies), 2) if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="对当前 Flask RAG 的 /search 接口进行并发压力测试"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5000/search",
        help="问答接口地址，默认 http://127.0.0.1:5000/search",
    )
    parser.add_argument(
        "--levels",
        type=parse_levels,
        default=parse_levels("1,2,5"),
        help="并发用户数，例如 1,2,5；确认稳定后再加入10",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="每个并发级别重复多少轮，默认1",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="正式测试前串行预热请求数，默认1；设为0可跳过",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="单个请求超时秒数，默认180",
    )
    parser.add_argument(
        "--output-prefix",
        default="rag_concurrency",
        help="CSV和JSON结果文件名前缀",
    )
    parser.add_argument(
        "--questions-file",
        default=None,
        help=(
            "测试问题 JSON 文件；不指定时按 test_cases.json、"
            "concurrency_questions.json 的顺序在脚本目录探测，仍找不到则使用内置示例问题"
        ),
    )
    args = parser.parse_args()

    if args.rounds < 1 or args.warmup < 0 or args.timeout < 1:
        parser.error("--rounds和--timeout必须大于0，--warmup不能小于0")

    global QUESTIONS
    try:
        loaded = load_questions(args.questions_file)
    except ValueError as exc:
        parser.error(str(exc))
    if loaded:
        QUESTIONS = loaded[0]
        question_source = f"{loaded[1]}（{len(QUESTIONS)} 条）"
    else:
        question_source = f"内置示例问题（{len(QUESTIONS)} 条）"

    total_test_requests = sum(args.levels) * args.rounds
    estimated_llm_calls = (total_test_requests + args.warmup) * 2

    print("=" * 68)
    print("企业知识库 RAG 并发压力测试")
    print("=" * 68)
    print(f"测试接口：{args.url}")
    print(f"测试问题来源：{question_source}")
    print(f"并发级别：{args.levels}")
    print(f"每级重复轮数：{args.rounds}")
    print(f"预热请求数：{args.warmup}")
    print(f"正式测试请求数：{total_test_requests}")
    print(f"预计最多触发 DeepSeek 调用：约 {estimated_llm_calls} 次")
    print("说明：每个正常问答请求通常调用 DeepSeek 两次（生成+复核）。")
    print("本脚本不会修改 app.py 或知识库数据。")
    print("=" * 68)

    all_results = []

    # 预热模型、BM25缓存和DeepSeek连接。预热不计入正式性能统计。
    for index in range(args.warmup):
        question = QUESTIONS[index % len(QUESTIONS)]
        print(f"\n预热请求 {index + 1}/{args.warmup}：{question}")
        result = send_request(
            args.url, question, args.timeout,
            phase="warmup", worker=index + 1
        )
        all_results.append(result)
        print(
            f"  状态：{result['status']}；"
            f"HTTP：{result['http_status']}；"
            f"耗时：{result['latency_ms']} ms"
        )

    sampler = GpuSampler(interval=0.5)
    sampler.start()

    stage_summaries = []
    print("\n开始正式并发测试……")

    for level in args.levels:
        stage_results = []
        print(f"\n{'-' * 60}")
        print(f"并发用户数：{level}")
        print(f"{'-' * 60}")

        stage_start = time.perf_counter()

        for round_no in range(1, args.rounds + 1):
            print(f"  第 {round_no}/{args.rounds} 轮：同时发起 {level} 个请求")
            barrier = threading.Barrier(level)

            with ThreadPoolExecutor(max_workers=level) as executor:
                futures = []
                for worker in range(1, level + 1):
                    question_index = (
                        (round_no - 1) * level + worker - 1
                    ) % len(QUESTIONS)
                    question = QUESTIONS[question_index]
                    futures.append(
                        executor.submit(
                            send_request,
                            args.url,
                            question,
                            args.timeout,
                            barrier,
                            "test",
                            level,
                            round_no,
                            worker,
                        )
                    )

                wave_results = []
                for future in as_completed(futures):
                    result = future.result()
                    wave_results.append(result)
                    stage_results.append(result)
                    all_results.append(result)
                    print(
                        f"    用户{result['worker']}：{result['status']}，"
                        f"{result['latency_ms']} ms"
                    )

        stage_seconds = time.perf_counter() - stage_start
        summary = summarize_stage(level, stage_results, stage_seconds)
        stage_summaries.append(summary)

        print(
            f"  汇总：平均 {summary['latency_avg_ms']} ms；"
            f"P50 {summary['latency_p50_ms']} ms；"
            f"P95 {summary['latency_p95_ms']} ms；"
            f"吞吐量 {summary['throughput_requests_per_second']} req/s；"
            f"成功 {summary['success']}/{summary['requests']}；"
            f"部分成功 {summary['partial']}；"
            f"拒答 {summary['gate_rejected']}；"
            f"异常 {summary['failures']}"
        )

    sampler.stop()
    gpu_summary = sampler.summary()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"{args.output_prefix}_{timestamp}.csv"
    json_path = f"{args.output_prefix}_{timestamp}.json"

    fieldnames = [
        "phase", "concurrency", "round", "worker", "question",
        "status", "http_status", "latency_ms", "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    summary_data = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "endpoint": args.url,
        "levels": args.levels,
        "rounds": args.rounds,
        "warmup_requests": args.warmup,
        "formal_test_requests": total_test_requests,
        "estimated_max_deepseek_calls": estimated_llm_calls,
        "stage_summaries": stage_summaries,
        "gpu_sampling": gpu_summary,
        "results_csv": csv_path,
        "notes": [
            "测试通过POST表单字段question访问当前Flask的/search路由。",
            "每个正常问答请求通常触发DeepSeek生成和二次证据复核两次调用。",
            "warmup请求用于预加载Embedding、Reranker并建立BM25缓存，不计入正式性能统计。",
            "partial表示HTTP请求完成，但二次复核、引用校验或Reranker存在降级提示。",
            "gate_rejected表示系统按相关性门控拒答，不应直接视为服务器故障。",
            "本测试结果反映当前单机、当前网络和当前DeepSeek API条件，不代表Docker或生产环境性能。",
        ],
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary_data, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print("RAG 并发压力测试完成")
    print("=" * 68)
    print("并发级别 | 请求数 | 平均耗时(ms) | P95(ms) | 吞吐(req/s) | 成功 | 部分 | 异常")
    for item in stage_summaries:
        print(
            f"{item['concurrency']:>8} | "
            f"{item['requests']:>6} | "
            f"{str(item['latency_avg_ms']):>12} | "
            f"{str(item['latency_p95_ms']):>7} | "
            f"{item['throughput_requests_per_second']:>11} | "
            f"{item['success']:>4} | "
            f"{item['partial']:>4} | "
            f"{item['failures']:>4}"
        )

    print("\nGPU采样：")
    print(json.dumps(gpu_summary, ensure_ascii=False, indent=2))
    print(f"\nCSV明细：{csv_path}")
    print(f"JSON汇总：{json_path}")
    print("\n注意：不要在第一次测试未确认稳定前直接提高到10个以上并发用户。")


if __name__ == "__main__":
    main()
