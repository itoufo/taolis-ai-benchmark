#!/usr/bin/env python3
"""
ベンチマーク結果の集計・分析スクリプト
usage: python3 analyze_results.py <results_dir>
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

def load_results(results_dir: Path) -> list[dict]:
    """個別結果JSONを全て読み込む"""
    results = []
    for f in sorted(results_dir.glob("T*_*.json")):
        with open(f, "r", encoding="utf-8") as fp:
            results.append(json.load(fp))
    return results


def analyze(results: list[dict]):
    # --- モデル別・タスク別集計 ---
    by_model_task = defaultdict(list)
    by_model = defaultdict(list)
    by_task = defaultdict(list)

    for r in results:
        key = (r["model_label"], r["task_id"])
        by_model_task[key].append(r)
        by_model[r["model_label"]].append(r)
        by_task[r["task_id"]].append(r)

    # タスク表示順
    task_order = ["T1_info_gathering", "T2_data_analysis", "T3_multistep_workflow", "T4_code_debug", "T5_decision_support"]
    task_short = {
        "T1_info_gathering": "T1 情報収集",
        "T2_data_analysis": "T2 データ分析",
        "T3_multistep_workflow": "T3 マルチステップ",
        "T4_code_debug": "T4 コード",
        "T5_decision_support": "T5 意思決定",
    }

    # モデル表示順 (Tier1 → Tier2)
    model_order = [
        "Claude Opus 4.5", "GPT-5.2", "Gemini 3 Pro",
        "Claude Sonnet 4.5", "GPT-5 mini", "Gemini 3 Flash",
    ]

    def avg(vals):
        valid = [v for v in vals if v is not None]
        return round(sum(valid) / len(valid), 1) if valid else None

    def safe_sum(vals):
        return sum(v for v in vals if v is not None)

    # =====================================================
    # 1. レイテンシ比較表
    # =====================================================
    print("=" * 80)
    print("1. 平均レイテンシ（秒）")
    print("=" * 80)
    header = f"{'モデル':<22}" + "".join(f"{task_short[t]:>16}" for t in task_order) + f"{'全体平均':>12}"
    print(header)
    print("-" * len(header.encode('utf-8')))

    for model in model_order:
        row = f"{model:<20}"
        all_latencies = []
        for task in task_order:
            trials = by_model_task.get((model, task), [])
            latencies = [r["latency_sec"] for r in trials if r.get("latency_sec")]
            # VPN影響の外れ値除外（平均の5倍以上）
            if latencies:
                mean = sum(latencies) / len(latencies)
                latencies_clean = [l for l in latencies if l < mean * 5] or latencies
            else:
                latencies_clean = []
            a = avg(latencies_clean)
            row += f"{a:>16.1f}" if a else f"{'N/A':>16}"
            all_latencies.extend(latencies_clean)
        total_avg = avg(all_latencies)
        row += f"{total_avg:>12.1f}" if total_avg else f"{'N/A':>12}"
        print(row)

    # =====================================================
    # 2. 出力トークン数比較表
    # =====================================================
    print()
    print("=" * 80)
    print("2. 平均出力トークン数")
    print("=" * 80)
    header = f"{'モデル':<22}" + "".join(f"{task_short[t]:>16}" for t in task_order) + f"{'合計':>12}"
    print(header)
    print("-" * len(header.encode('utf-8')))

    for model in model_order:
        row = f"{model:<20}"
        total_out = 0
        for task in task_order:
            trials = by_model_task.get((model, task), [])
            out_tokens = [r.get("output_tokens") for r in trials]
            a = avg(out_tokens)
            row += f"{a:>16.0f}" if a else f"{'N/A':>16}"
            total_out += safe_sum(out_tokens)
        row += f"{total_out:>12,}"
        print(row)

    # =====================================================
    # 3. 出力の一貫性分析（同一タスク5試行間のばらつき）
    # =====================================================
    print()
    print("=" * 80)
    print("3. 出力トークン数の変動係数 (CV%) — 低いほど一貫性が高い")
    print("=" * 80)
    header = f"{'モデル':<22}" + "".join(f"{task_short[t]:>16}" for t in task_order) + f"{'平均CV%':>12}"
    print(header)
    print("-" * len(header.encode('utf-8')))

    for model in model_order:
        row = f"{model:<20}"
        cvs = []
        for task in task_order:
            trials = by_model_task.get((model, task), [])
            out_tokens = [r.get("output_tokens") for r in trials if r.get("output_tokens") is not None]
            if len(out_tokens) >= 2:
                mean = sum(out_tokens) / len(out_tokens)
                if mean > 0:
                    std = (sum((x - mean) ** 2 for x in out_tokens) / len(out_tokens)) ** 0.5
                    cv = round(std / mean * 100, 1)
                else:
                    cv = 0
            else:
                cv = None
            if cv is not None:
                row += f"{cv:>15.1f}%"
                cvs.append(cv)
            else:
                row += f"{'N/A':>16}"
        avg_cv = avg(cvs)
        row += f"{avg_cv:>11.1f}%" if avg_cv else f"{'N/A':>12}"
        print(row)

    # =====================================================
    # 4. コスト効率（トークン/秒）
    # =====================================================
    print()
    print("=" * 80)
    print("4. 出力速度（出力トークン/秒）— 高いほど効率的")
    print("=" * 80)
    header = f"{'モデル':<22}" + "".join(f"{task_short[t]:>16}" for t in task_order) + f"{'全体平均':>12}"
    print(header)
    print("-" * len(header.encode('utf-8')))

    for model in model_order:
        row = f"{model:<20}"
        all_speeds = []
        for task in task_order:
            trials = by_model_task.get((model, task), [])
            speeds = []
            for r in trials:
                ot = r.get("output_tokens")
                lat = r.get("latency_sec")
                if ot and lat and lat > 0:
                    speeds.append(ot / lat)
            a = avg(speeds)
            row += f"{a:>15.1f}" if a else f"{'N/A':>16}"
            all_speeds.extend(speeds)
        total_avg = avg(all_speeds)
        row += f"{total_avg:>11.1f}" if total_avg else f"{'N/A':>12}"
        print(row)

    # =====================================================
    # 5. Tier1 vs Tier2 比較サマリー
    # =====================================================
    print()
    print("=" * 80)
    print("5. Tier1（ハイエンド） vs Tier2（コスパ）サマリー")
    print("=" * 80)

    tier1 = ["Claude Opus 4.5", "GPT-5.2", "Gemini 3 Pro"]
    tier2 = ["Claude Sonnet 4.5", "GPT-5 mini", "Gemini 3 Flash"]

    for tier_name, tier_models in [("Tier1 ハイエンド", tier1), ("Tier2 コスパ", tier2)]:
        tier_results = [r for r in results if r["model_label"] in tier_models]
        latencies = [r["latency_sec"] for r in tier_results if r.get("latency_sec") and r["latency_sec"] < 300]
        out_tokens = [r.get("output_tokens") for r in tier_results if r.get("output_tokens")]
        in_tokens = [r.get("input_tokens") for r in tier_results if r.get("input_tokens")]
        print(f"\n  {tier_name}:")
        print(f"    試行数:           {len(tier_results)}")
        print(f"    平均レイテンシ:   {avg(latencies):.1f}s")
        print(f"    平均出力トークン: {avg(out_tokens):.0f}")
        print(f"    合計入力トークン: {safe_sum(in_tokens):,}")
        print(f"    合計出力トークン: {safe_sum(out_tokens):,}")

    # =====================================================
    # 6. プロバイダ別サマリー
    # =====================================================
    print()
    print("=" * 80)
    print("6. プロバイダ別サマリー")
    print("=" * 80)

    providers = {
        "Anthropic": ["Claude Opus 4.5", "Claude Sonnet 4.5"],
        "OpenAI": ["GPT-5.2", "GPT-5 mini"],
        "Google": ["Gemini 3 Pro", "Gemini 3 Flash"],
    }

    for prov, models in providers.items():
        prov_results = [r for r in results if r["model_label"] in models]
        latencies = [r["latency_sec"] for r in prov_results if r.get("latency_sec") and r["latency_sec"] < 300]
        out_tokens = [r.get("output_tokens") for r in prov_results if r.get("output_tokens")]
        print(f"\n  {prov}:")
        print(f"    平均レイテンシ:   {avg(latencies):.1f}s")
        print(f"    平均出力トークン: {avg(out_tokens):.0f}")
        print(f"    合計出力トークン: {safe_sum(out_tokens):,}")

    # =====================================================
    # 7. max_tokens到達率（4096打ち切り）
    # =====================================================
    print()
    print("=" * 80)
    print("7. max_tokens到達率（出力4096トークンで打ち切り）")
    print("=" * 80)

    for model in model_order:
        model_results = by_model[model]
        truncated = sum(1 for r in model_results if r.get("output_tokens") == 4096)
        total = len(model_results)
        pct = round(truncated / total * 100) if total else 0
        print(f"  {model:<22} {truncated}/{total} ({pct}%)")


def main():
    if len(sys.argv) < 2:
        # 最新のresultsディレクトリを自動選択
        base = Path(__file__).parent / "results"
        dirs = sorted([d for d in base.iterdir() if d.is_dir() and not d.name.startswith("_")])
        if not dirs:
            print("Error: results ディレクトリが見つかりません", file=sys.stderr)
            sys.exit(1)
        results_dir = dirs[-1]
    else:
        results_dir = Path(sys.argv[1])

    print(f"分析対象: {results_dir}")
    print()

    results = load_results(results_dir)
    print(f"読み込み件数: {len(results)}")
    print()

    analyze(results)


if __name__ == "__main__":
    main()
