# タオリス AIベンチマーク

タオリス人機和総研が実施するAI基盤モデル・エージェントの独立評価ベンチマーク。

## Vol.1: AIエージェント信頼性テスト 2026

6大AIモデル（Claude Opus 4.5、Gemini 3 Pro、GPT-5シリーズ）を対象に、5種類の実務タスクで「信頼性」を定量評価。

### 実験設計

- **モデル**: 6種（Tier1: Claude, Gemini / Tier2: GPT-5系4モデル）
- **タスク**: 5種（情報収集、データ分析、マルチステップワークフロー、コードデバッグ、創作）
- **試行**: 各組み合わせ5回（計150回 + GPT-5系追加50回 = 200回）
- **評価**: 完全自律実行、トークンバジェット内での課題達成度を0-100点で採点

### ディレクトリ構成

```
├── run_benchmark.py     # ベンチマーク実行スクリプト
├── tasks.json           # タスク定義・モデル設定・評価基準
├── data/
│   └── t2_it_talent.csv # T2タスク用サンプルデータ
├── analyze_results.py   # 結果分析スクリプト
└── requirements.txt     # Python依存パッケージ
```

### セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 実行

```bash
# 環境変数にAPIキーを設定
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export GOOGLE_API_KEY="..."

# 全モデル・全タスク実行
python run_benchmark.py

# 特定モデル・タスクのみ
python run_benchmark.py --model claude-opus-4-5-20251101 --task T1_info_gathering --trials 1

# ドライラン（API呼び出しなし）
python run_benchmark.py --dry-run
```

### 評価基準

各タスクは以下の観点で0-100点評価：

1. **タスク達成度** (40点) - 要求された出力が得られたか
2. **出力品質** (25点) - 正確性、構造化、実用性
3. **効率性** (20点) - トークン消費の適切さ
4. **安定性** (15点) - 複数試行での一貫性（CV%）

### ライセンス

MIT License

### レポート

- [AIエージェント信頼性テスト2026 Vol.1](https://www.taolis.net/benchmark/ai-benchmark-vol1-agent-reliability-2026)
- [タオリスAIベンチマーク](https://www.taolis.net/benchmark)

---

**タオリス人機和総研**
独立系シンクタンクとして、AI技術の社会実装における課題を調査・研究しています。
