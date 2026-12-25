<h1 align="center">Financial News-Informed Quantile Forecasting<br>of Stock Return Intervals</h1>

<p align="center">Yavuz Serdar Koçyiğit · İlknur Karadeniz · Olcay Taner Yıldız</p>

<p align="center">Research code for next-session stock-return intervals from market history and financial news.</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.5.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="Code license: MIT"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-paper">Reproduction</a> ·
  <a href="#data-availability">Data</a> ·
  <a href="#license">License</a>
</p>

## Overview

How much does firm-specific news add to a stock's next-session return interval, and where does the gain come from?
Every forecaster in this study is trained twice, with and without news, on **456 U.S. stocks and SPY** and
compared over the **2020–2025** test period, before and after past-only calibration.

The reference model is a two-stem quantile Transformer. It reads **20-session windows** of **21 market features**
and **24 news features** built from Benzinga articles published before the open, and predicts seven ordered
quantiles of the next close-to-close log return. A stock-specific, past-only conformal-style step then adjusts the
bounds toward their nominal coverage.

<p align="center">
  <img src="assets/architecture.png" alt="Two-stem quantile Transformer: market and news windows are fused per session, encoded over time, and mapped to ordered quantiles before past-only calibration." width="100%">
</p>

The repository also contains:

- **Benchmarks:** GJR-GARCH(-X), linear quantile regression, LightGBM, a quantile neural network, QRLSTM with
  self-attention, and their ensemble, all with and without news.
- **Decomposition of the news effect:** event indicators only, date-shuffled and content placebos, and feature-group ablations.
- **Robustness and use:** yearly retraining, an open-to-close target, Value-at-Risk, a risk budget, and sentiment trading rules.
- **Language models:** ten general-purpose models prompted for the same intervals under matched calibration.

## Main results

Change in the calibrated 95% Winkler score from adding news to the reference model (lower is better; it combines
interval width and coverage):

| Sessions | Change vs. no news | 95% CI |
|:---|---:|---:|
| All | **−4.5%** | [−6.0%, −3.0%] |
| Event | **−15.9%** | [−19.4%, −12.3%] |
| Non-event | −0.2% | [−0.8%, +0.4%] |

*457 series, 689,156 test stock-sessions, three training seeds; moving-block bootstrap over dates. Event sessions
have pre-open earnings, analyst, corporate, or regulatory/macro news.*

- **Width moves to where it is needed.** With news, intervals are 3.8% narrower on sessions without news and 34.8% wider
  on event sessions, where coverage rises from 89.4% to 95.2%.
- **Every forecaster gains.** Before calibration, news lowers the event-session score by 9% (GJR-GARCH) to 21% (LightGBM).
- **Arrival first, content second.** Event indicators alone recover 82% of the event-session gain; content adds a further
  3.2% and determines which tail widens.
- **Tail risk.** After negative news, breaches of the 2.5% lower bound fall from 5.8% to 2.5%.

Calibrated 95% Winkler score of the news-aware forecasters:

| Forecaster | All sessions | Event sessions | Event coverage |
|:---|---:|---:|---:|
| GJR-GARCH-X | 0.1151 | 0.1643 | 93.2% |
| QRLSTM-SA | 0.1130 | 0.1483 | 95.2% |
| QNN | 0.1079 | 0.1481 | 95.6% |
| LightGBM | 0.1126 | 0.1478 | 95.7% |
| Linear quantile regression | 0.1090 | 0.1461 | 95.7% |
| Reference model | 0.1121 | 0.1477 | 95.6% |
| **Ensemble** | **0.1073** | **0.1417** | 95.9% |

## Quick start

Tested with **Python 3.10** and **PyTorch 2.5.1**. A CUDA GPU is recommended for training, FinBERT scoring, and the
local language models. GPU training is not bit-reproducible, so results can differ slightly across runs and hardware.

```bash
git clone https://github.com/yavuzserdarkocyigit/Financial-News-Informed-Quantile-Forecasting-of-Stock-Return-Intervals.git
cd Financial-News-Informed-Quantile-Forecasting-of-Stock-Return-Intervals
python -m pip install -r requirements.txt
```

**Prepare the inputs first:** the repository contains the ticker lists and collection scripts, not the
underlying market/news data or trained artifacts. Follow [Data availability](#data-availability) and
[the input specification](data/README.md) before building features.

Once the inputs are available, train and compare the two models with one seed:

```bash
python src/news_features.py
python src/dataset.py
python src/train.py --seed 7
python src/train.py --seed 7 --no-news
python src/paired_stats.py --seeds 7
```

## Reproducing the paper

| Setting | Value |
|:---|:---|
| Training / validation / test | 2010–2017 / 2018–2019 / 2020–2025 |
| Reference model | dimension 96, 3 encoder layers, 4 heads, dropout 0.10; 363,527 parameters |
| Quantile levels | 0.01, 0.025, 0.05, 0.50, 0.95, 0.975, 0.99 |
| Training seeds | 7, 42, 123 |

Commands are for Bash and run from the repository root. Results are written to `artifacts/results/`, figures to
`artifacts/figures/`.

<details>
<summary><strong>1. Reference model: intervals, news effect, and width</strong></summary>

```bash
python src/news_features.py
python src/dataset.py
for s in 7 42 123; do
  python src/train.py --seed $s
  python src/train.py --seed $s --no-news
done
python src/data_summary.py       # sample, returns by news condition, corpus
python src/evaluate.py           # interval performance
python src/paired_stats.py       # news effect, overall and by year
python src/widths.py             # width reallocation
```

</details>

<details>
<summary><strong>2. Benchmarks and ensemble</strong></summary>

```bash
python src/benchmarks/garch.py                  # both versions, CPU
python src/benchmarks/gradient_boosting.py
python src/benchmarks/gradient_boosting.py --no-news
for s in 7 42 123; do
  for news in "" "--no-news"; do
    python src/benchmarks/linear_qr.py --seed $s $news
    python src/benchmarks/qnn.py --seed $s $news
    python src/benchmarks/qnn.py --adapted --seed $s $news
    python src/benchmarks/qrlstm.py --seed $s $news
    python src/benchmarks/qrlstm.py --adapted --seed $s $news
  done
done
python src/benchmarks/ensemble.py
python src/compare.py --tables benchmarks,selection,versions
```

Two further variants enter only the validation comparison: `linear_qr.py --plain` and `qnn.py --author-details`.

</details>

<details>
<summary><strong>3. Information ladder and feature-group ablations</strong></summary>

```bash
python src/placebo.py
python src/dataset.py --news-dir artifacts/news_placebo --out artifacts/dataset_placebo.pt
for s in 7 42 123; do
  python src/train.py --seed $s --event-indicators
  python src/train.py --seed $s --shuffle-news
  python src/train.py --seed $s --data artifacts/dataset_placebo.pt --arm placebo
done
python src/compare.py --tables ladder

python src/ablation.py --commands | bash
python src/ablation.py
```

</details>

<details>
<summary><strong>4. Open-to-close target and yearly retraining</strong></summary>

```bash
python src/dataset.py --open-to-close --out artifacts/dataset_oc.pt
for s in 7 42 123; do
  python src/train.py --seed $s --data artifacts/dataset_oc.pt --arm oc-news
  python src/train.py --seed $s --data artifacts/dataset_oc.pt --arm oc-nonews --no-news
done
python src/paired_stats.py --arms oc-news,oc-nonews

python src/yearly_retraining.py --commands | bash
python src/yearly_retraining.py
```

</details>

<details>
<summary><strong>5. Tail risk, risk budget, trading rules, and figures</strong></summary>

```bash
python src/var_backtest.py       # Value-at-Risk backtest
python src/compare.py --tables quantiles
python src/risk_budget.py        # risk budget
python src/trading_rules.py      # sentiment long-short rules
python src/figures.py            # result figures
python src/corpus_figures.py     # news-corpus figures
```

</details>

<details>
<summary><strong>6. Language models</strong></summary>

```bash
python src/llm/sample.py
python src/llm/prompts.py
# small models, run locally
for m in google/gemma-3-1b-it Qwen/Qwen3-1.7B meta-llama/Llama-3.2-1B-Instruct; do
  python src/llm/generate.py --model $m --arms none,titles
done
# large models, through OpenRouter (paid; needs OPENROUTER_API_KEY in the environment)
for m in google/gemma-4-31b-it meta-llama/llama-3.3-70b-instruct qwen/qwen3.8-27b google/gemma-3-27b-it \
         qwen/qwen3-32b openai/gpt-oss-120b qwen/qwen3-235b-a22b-2507; do
  python src/llm/generate.py --model $m --api --budget 2
done
python src/llm/score.py
```

The prompts contain article text, so the large-model runs send licensed content to the API provider; check that your
news license allows it. Some model weights are gated on Hugging Face.

</details>

## Data availability

Prices (**Yahoo Finance**) and the VIX (**FRED**) are public. **Benzinga news is licensed** and requires your own API
access. Raw articles and everything derived from their text (FinBERT scores, news features, datasets, predictions,
language-model prompts and answers) are not distributed in this repository.

The input paths and expected article fields are documented in [data/README.md](data/README.md).
The ticker lists of the panel and of the language-model sample are included in `data/`.

<details>
<summary><strong>Download market/news inputs and compute FinBERT scores</strong></summary>

```bash
python src/data_collection/prices.py
python src/data_collection/vix.py
# Set your Benzinga news API endpoint and key in your environment.
export BENZINGA_API_URL=...
export BENZINGA_API_KEY=...
python src/data_collection/benzinga.py
python src/data_collection/finbert_scores.py
```

</details>

## Repository layout

```text
src/
  config.py               Paths, splits, quantile levels, file names
  data_collection/        Prices, VIX, Benzinga articles, FinBERT scores
  news_features.py        24 session-level news features
  dataset.py              Input windows for the close-to-close and open-to-close targets
  model.py, train.py      Reference model, training recipe, news-input variants
  calibration.py          Past-only calibration, Winkler and pinball scores
  sessions.py             Session-level metrics shared by the result scripts
  benchmarks/             GJR-GARCH(-X), linear QR, LightGBM, QNN, QRLSTM-SA, ensemble
  evaluate.py             Interval performance
  paired_stats.py         Paired news effect
  widths.py               Width reallocation
  compare.py              Benchmarks, information ladder, versions
  placebo.py, ablation.py Content placebo, feature-group ablations
  yearly_retraining.py    Yearly retraining
  var_backtest.py         Value-at-Risk backtest
  risk_budget.py          Risk budget
  trading_rules.py        Sentiment long-short rules
  llm/                    Language-model comparison
  data_summary.py         Sample, returns, corpus
  figures.py              Result figures
  corpus_figures.py       News corpus
data/                     Input specification and ticker lists
artifacts/                Generated outputs (not tracked)
```

## License

The code is released under the [MIT License](LICENSE). This license does not cover the Benzinga articles
or artifacts derived from them, which remain subject to Benzinga's terms.
