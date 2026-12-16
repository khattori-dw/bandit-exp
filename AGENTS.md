# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## コマンド

```bash
make run                 # uv run python main.py — 全 環境×アルゴリズム を実行、results/benchmark-<timestamp>.json に出力 (gitignore 済み)
make test                # uv run pytest -q
uv run pytest tests/test_algorithms.py::<name> -q   # 単一テスト
```

Python 3.13+、ランタイム依存なし (標準ライブラリのみ)。dev 依存は pytest のみ。lint/format 設定なし。

## アーキテクチャ

- `src/bandit_exp/environments.py` — `Environment` ABC と Bernoulli 環境群 (Stationary / Gap / Drifting / AbruptChange / SinusoidalNoise)。真の `mean(i, t)` と `optimal_mean(t)` を公開し、regret 計算に使う。`random.Random` を注入して再現性を確保。
- `src/bandit_exp/algorithms.py` — `BanditAlgorithm` ABC と実装 (Random / EGreedy / ThomsonSampling / UCB1 / UCB1Tuned)。選んだ腕と 0/1 報酬のみ観測し、環境の真の平均は見ない。この分離を崩さない。
- `main.py` — ベンチ実行。`make_env_specs()` / `make_alg_specs()` に環境・アルゴリズムを登録し、全組合せを多数のシード付き trial で評価。環境・アルゴリズムとも base seed から決定的にシードするため、同一 trial では全アルゴリズムが同じ報酬列に直面する (公平性の要)。指標は `final_ctr` と `cumulative_regret` (低いほど良い)。
- 新しい環境/アルゴリズム追加時は、クラス実装に加え `main.py` の spec 登録とテスト追加が必要。
- `docs/index.html` — GitHub Pages (https://khattori-dw.github.io/bandit-exp/) の自己完結ページ。外部依存は MathJax CDN のみ。結果更新は `main.py` 再実行後、JSON を `DATA` オブジェクトに貼り替える。
- README の環境一覧は `SinusoidalNoiseBernoulli` が未記載で、実コードより古い。

## ワークフロー

- **1 Issue = 1 PR = 1 branch** (`.kiro/steering/branch-pr-policy.md`)。ブランチは必ず `main` の HEAD から切る (`feature/issue-<n>-<slug>`)。同一 issue の追加要望は同じブランチ/PR に積む。スタック PR 禁止。`main` へ直接コミットしない。
- issue 対応の手順は `Makefile.agent` の `issue` レシピ (GNU make ではなく LLM 向けレシピ、`/make issue`)。PR は `gh pr create` ではなく `gh api repos/khattori-dw/bandit-exp/pulls` で作成。コミット本文に `Closes #<n>`。
- コード変更後は `uv run pytest -q` を通す。ベンチ/docs に影響する変更は `main.py` を再実行して docs に反映。
