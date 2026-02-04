#!/usr/bin/env python3
"""
タオリス AIエージェント信頼性ベンチマーク 2026
実行スクリプト — 6モデル × 5タスク × 5試行 = 150回

使い方:
  export ANTHROPIC_API_KEY="sk-ant-..."
  export OPENAI_API_KEY="sk-..."
  export GOOGLE_API_KEY="..."
  python3 run_benchmark.py [--dry-run] [--model MODEL_ID] [--task TASK_ID] [--trials N]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Provider Clients
# ---------------------------------------------------------------------------

def call_anthropic(model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    """Anthropic Messages API"""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    t0 = time.monotonic()
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed = time.monotonic() - t0
    return {
        "content": resp.content[0].text,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "latency_sec": round(elapsed, 2),
        "stop_reason": resp.stop_reason,
    }


def call_openai(model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    """OpenAI Chat Completions API"""
    import openai
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    t0 = time.monotonic()
    # GPT-5系はreasoningモデル — reasoning tokensがmax_completion_tokensを圧迫するため:
    # 1. reasoning_effortを最小に設定（gpt-5.2は"none"、それ以前は"minimal"）
    # 2. max_completion_tokensにreasoning分のバッファを上乗せ
    if "5.2" in model or "5.1" in model:
        reasoning = "none"
    else:
        reasoning = "minimal"
    # reasoning tokensが消費する分を上乗せ
    # GPT-5.2はreasoning_effort="none"でも内部でtokenを消費するケースあり
    reasoning_buffer = 12288
    params = {
        "model": model,
        "max_completion_tokens": max_tokens + reasoning_buffer,
        "reasoning_effort": reasoning,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    if "mini" not in model:
        params["temperature"] = temperature
    resp = client.chat.completions.create(**params)
    elapsed = time.monotonic() - t0
    choice = resp.choices[0]
    return {
        "content": choice.message.content,
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens,
        "latency_sec": round(elapsed, 2),
        "stop_reason": choice.finish_reason,
    }


def call_google(model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    """Google Gemini API via google-genai SDK"""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    t0 = time.monotonic()
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    elapsed = time.monotonic() - t0
    um = resp.usage_metadata
    input_tok = getattr(um, "prompt_token_count", None)
    output_tok = getattr(um, "candidates_token_count", None)
    # Gemini 3系は candidates_token_count が None を返す場合がある
    if output_tok is None and getattr(um, "total_token_count", None) and input_tok:
        output_tok = um.total_token_count - input_tok
    return {
        "content": resp.text,
        "input_tokens": input_tok,
        "output_tokens": output_tok,
        "latency_sec": round(elapsed, 2),
        "stop_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
    }


PROVIDER_FN = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "google": call_google,
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_config() -> dict:
    config_path = Path(__file__).parent / "tasks.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_for_task(task_id: str) -> str | None:
    """T2 タスクは CSV データを読み込んでプロンプトに埋め込む"""
    if task_id != "T2_data_analysis":
        return None
    csv_path = Path(__file__).parent / "data" / "t2_it_talent.csv"
    return csv_path.read_text(encoding="utf-8")


def build_prompt(task: dict) -> str:
    """タスクプロンプトを組み立てる（CSV埋め込み含む）"""
    prompt = task["prompt"]
    csv_data = load_csv_for_task(task["id"])
    if csv_data:
        prompt = prompt.replace(
            "[CSVデータは別ファイル data/t2_it_talent.csv から読み込み]",
            f"```csv\n{csv_data}```",
        )
    return prompt


def run_trial(
    model_info: dict,
    system_prompt: str,
    prompt: str,
    meta: dict,
    trial_num: int,
    dry_run: bool = False,
) -> dict:
    """1試行を実行"""
    result = {
        "model_id": model_info["id"],
        "model_label": model_info["label"],
        "provider": model_info["provider"],
        "trial": trial_num,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if dry_run:
        result["content"] = "[DRY RUN] プロンプト送信をスキップ"
        result["input_tokens"] = 0
        result["output_tokens"] = 0
        result["latency_sec"] = 0
        result["stop_reason"] = "dry_run"
        return result

    fn = PROVIDER_FN[model_info["provider"]]
    try:
        api_result = fn(
            model=model_info["id"],
            system=system_prompt,
            prompt=prompt,
            max_tokens=meta["max_tokens"],
            temperature=meta["temperature"],
        )
        result.update(api_result)
        result["error"] = None
    except Exception as e:
        result["content"] = None
        result["error"] = f"{type(e).__name__}: {e}"
        result["input_tokens"] = 0
        result["output_tokens"] = 0
        result["latency_sec"] = 0
        result["stop_reason"] = "error"

    return result


def main():
    parser = argparse.ArgumentParser(description="タオリス AIエージェント信頼性ベンチマーク 2026")
    parser.add_argument("--dry-run", action="store_true", help="API呼び出しをスキップ")
    parser.add_argument("--model", type=str, help="特定モデルのみ実行 (例: claude-opus-4-5-20251101)")
    parser.add_argument("--task", type=str, help="特定タスクのみ実行 (例: T1_info_gathering)")
    parser.add_argument("--trials", type=int, default=None, help="試行回数を上書き")
    parser.add_argument("--tier", type=str, choices=["tier1", "tier2", "all"], default="all", help="実行するTier")
    args = parser.parse_args()

    config = load_config()
    meta = config["meta"]
    trials = args.trials or meta["trials_per_task"]

    # モデル一覧を構築
    models = []
    if args.tier in ("tier1", "all"):
        models.extend(config["models"]["tier1"])
    if args.tier in ("tier2", "all"):
        models.extend(config["models"]["tier2"])
    if args.model:
        models = [m for m in models if m["id"] == args.model]
        if not models:
            print(f"Error: model '{args.model}' not found", file=sys.stderr)
            sys.exit(1)

    # タスク一覧
    tasks = config["tasks"]
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
        if not tasks:
            print(f"Error: task '{args.task}' not found", file=sys.stderr)
            sys.exit(1)

    # APIキー確認（dry-run 以外）
    if not args.dry_run:
        required_providers = {m["provider"] for m in models}
        key_map = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "google": "GOOGLE_API_KEY",
        }
        missing = [key_map[p] for p in required_providers if not os.environ.get(key_map[p])]
        if missing:
            print(f"Error: 環境変数が未設定です: {', '.join(missing)}", file=sys.stderr)
            sys.exit(1)

    # 出力ディレクトリ
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent / "results" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(models) * len(tasks) * trials
    print(f"=== タオリス AIエージェント信頼性ベンチマーク 2026 ===")
    print(f"モデル: {len(models)} | タスク: {len(tasks)} | 試行: {trials} | 合計: {total}")
    print(f"出力先: {output_dir}")
    if args.dry_run:
        print("⚠ DRY RUN モード")
    print()

    all_results = []
    done = 0

    for task in tasks:
        prompt = build_prompt(task)
        for model in models:
            for trial in range(1, trials + 1):
                done += 1
                label = f"[{done}/{total}] {model['label']} × {task['category']} (trial {trial})"
                print(f"{label} ... ", end="", flush=True)

                result = run_trial(
                    model_info=model,
                    system_prompt=config["system_prompt"],
                    prompt=prompt,
                    meta=meta,
                    trial_num=trial,
                    dry_run=args.dry_run,
                )
                result["task_id"] = task["id"]
                result["task_category"] = task["category"]
                all_results.append(result)

                # 個別ファイル保存
                fname = f"{task['id']}_{model['id']}_{trial}.json"
                with open(output_dir / fname, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)

                status = "OK" if result.get("error") is None else f"ERR: {result['error']}"
                tokens = f"{result.get('input_tokens', 0)}+{result.get('output_tokens', 0)} tok"
                latency = f"{result.get('latency_sec', 0)}s"
                print(f"{status} ({tokens}, {latency})")

                # レート制限対策: 同一プロバイダへの連続リクエスト間にウェイト
                if not args.dry_run:
                    time.sleep(1)

    # サマリー保存
    summary_path = output_dir / "_summary.json"
    summary = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "models": [m["id"] for m in models],
            "tasks": [t["id"] for t in tasks],
            "trials": trials,
            "temperature": meta["temperature"],
            "max_tokens": meta["max_tokens"],
        },
        "stats": {
            "total_trials": len(all_results),
            "errors": sum(1 for r in all_results if r.get("error")),
            "total_input_tokens": sum(r.get("input_tokens", 0) or 0 for r in all_results),
            "total_output_tokens": sum(r.get("output_tokens", 0) or 0 for r in all_results),
            "avg_latency_sec": round(
                sum(r.get("latency_sec", 0) for r in all_results) / max(len(all_results), 1), 2
            ),
        },
        "results": all_results,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n=== 完了 ===")
    print(f"成功: {summary['stats']['total_trials'] - summary['stats']['errors']} / {summary['stats']['total_trials']}")
    print(f"エラー: {summary['stats']['errors']}")
    print(f"総トークン: {summary['stats']['total_input_tokens']} (入力) + {summary['stats']['total_output_tokens']} (出力)")
    print(f"サマリー: {summary_path}")


if __name__ == "__main__":
    main()
