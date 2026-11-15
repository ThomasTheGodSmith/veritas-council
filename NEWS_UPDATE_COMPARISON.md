# Before and after the full 2016–2026 world-news dataset

> This project is a prototype and is not financial advice.

**What changed:** the world-news headlines (top 25 r/worldnews posts per Dow trading day) used to have a gap from 2016-07-02 to 2021-04-21. The new file `worldnews_djia_2016_2026.csv` (Arctic Shift archive, built in the Kaggle Combined_News_DJIA layout) fills it: 2,607 trading days from 2016-07-05 to 2026-11-13. Every program was re-run from scratch with the same code, splits and rules (train 1992–2019, validation 2016–2019, test 2020–2026, split by date, never shuffled). Nothing else changed.

**Before** = the snapshot taken just before the re-run (`data/snapshots/before_news_2016_2026/`). **After** = the current `models/` and `results/`.

**Verdict rule:** take the best baseline's score p on n decisions and its 95% margin m = 1.96·√(p(1−p)/n). A model **beats** the baseline if its score is above p + m, **loses** if it is below p − m, and otherwise shows **no edge**.

## 1. The news analyst (the model the new data feeds)

Test years 2020–2026, direction of the next 20 trading days, one decision every 5 trading days.

| Program | Model | Old | New | Best baseline (±95%) | Old verdict | New verdict | Changed? |
|---|---|---|---|---|---|---|---|
| Main: the Dow + its companies | news_reaction | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | news_reaction | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| AMD | news_reaction | 45.9% | 46.5% | "always up" 53.5% ± 5.3% | loses | loses | same |
| Johnson & Johnson | news_reaction | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Mosaic | news_reaction | 50.3% | 50.3% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Coca-Cola | news_reaction | 59.6% | 59.6% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Caterpillar | news_reaction | 60.5% | 51.5% | "always up" 60.5% ± 5.2% | no edge | loses | **no edge → loses** |
| Microsoft | news_reaction | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Goldman Sachs | news_reaction | 59.5% | 59.1% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Home Depot | news_reaction | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Merck | news_reaction | 55.0% | 56.7% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Boeing | news_reaction | 44.2% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| IBM | news_reaction | 47.7% | 57.9% | "always up" 57.6% ± 5.2% | loses | no edge | **loses → no edge** |
| Main: the Dow + its companies (companies) | news_reaction | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |

## 2. Every model, test years (2020–2026)

The Devil's Advocate predicts when the majority is wrong, so its accuracy is naturally low; the verdict is shown for completeness.

| Program | Model | Old | New | Best baseline (±95%) | Old verdict | New verdict | Changed? |
|---|---|---|---|---|---|---|---|
| Main: the Dow + its companies | momentum | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | mean_reversion | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | ml_forecaster | 59.9% | 59.9% | "always up" 65.2% ± 5.0% | loses | loses | same |
| Main: the Dow + its companies | risk_officer | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | news_reaction | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | pattern_oracle | 62.6% | 62.6% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | raw_reader | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | market_regime | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | macro | 63.7% | 63.7% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | dow_breadth | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| Main: the Dow + its companies | devils_advocate | 34.8% | 34.8% | "always up" 65.2% ± 5.0% | loses | loses | same |
| Main: the Dow + its companies | council | 57.3% | 57.3% | "always up" 65.2% ± 5.0% | loses | loses | same |
| The Dow on its own | momentum | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | mean_reversion | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | ml_forecaster | 59.1% | 59.1% | "always up" 65.2% ± 5.0% | loses | loses | same |
| The Dow on its own | risk_officer | 64.3% | 64.3% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | news_reaction | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | pattern_oracle | 63.7% | 63.7% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | raw_reader | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | market_regime | 65.2% | 65.2% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | macro | 63.7% | 63.7% | "always up" 65.2% ± 5.0% | no edge | no edge | same |
| The Dow on its own | devils_advocate | 34.8% | 34.8% | "always up" 65.2% ± 5.0% | loses | loses | same |
| The Dow on its own | council | 59.1% | 59.1% | "always up" 65.2% ± 5.0% | loses | loses | same |
| AMD | momentum | 49.7% | 49.7% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | mean_reversion | 49.1% | 49.1% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | ml_forecaster | 46.8% | 46.8% | "always up" 53.5% ± 5.3% | loses | loses | same |
| AMD | risk_officer | 49.7% | 49.7% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | news_reaction | 45.9% | 46.5% | "always up" 53.5% ± 5.3% | loses | loses | same |
| AMD | pattern_oracle | 46.5% | 46.5% | "always up" 53.5% ± 5.3% | loses | loses | same |
| AMD | raw_reader | 53.5% | 53.5% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | market_regime | 53.5% | 53.5% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | macro | 51.5% | 51.5% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | devils_advocate | 50.3% | 49.1% | "always up" 53.5% ± 5.3% | no edge | no edge | same |
| AMD | council | 46.5% | 46.5% | "always up" 53.5% ± 5.3% | loses | loses | same |
| Johnson & Johnson | momentum | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | mean_reversion | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | ml_forecaster | 51.8% | 51.8% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | risk_officer | 55.6% | 55.6% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | news_reaction | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | pattern_oracle | 54.7% | 54.7% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | raw_reader | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | market_regime | 55.3% | 55.3% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | macro | 54.4% | 54.4% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Johnson & Johnson | devils_advocate | 44.7% | 44.7% | "always up" 55.3% ± 5.3% | loses | loses | same |
| Johnson & Johnson | council | 53.8% | 53.5% | "always up" 55.3% ± 5.3% | no edge | no edge | same |
| Mosaic | momentum | 51.5% | 51.5% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | mean_reversion | 50.3% | 50.3% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | ml_forecaster | 55.8% | 55.8% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | risk_officer | 50.3% | 50.3% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | news_reaction | 50.3% | 50.3% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | pattern_oracle | 49.7% | 49.7% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | raw_reader | 50.3% | 50.3% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | market_regime | 55.6% | 55.6% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | macro | 48.8% | 48.8% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | devils_advocate | 49.1% | 49.4% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Mosaic | council | 49.7% | 49.7% | "same as last 20 days" 51.2% ± 5.3% | no edge | no edge | same |
| Coca-Cola | momentum | 59.9% | 59.9% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | mean_reversion | 59.6% | 59.6% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | ml_forecaster | 50.6% | 50.6% | "always up" 59.6% ± 5.2% | loses | loses | same |
| Coca-Cola | risk_officer | 60.8% | 60.8% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | news_reaction | 59.6% | 59.6% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | pattern_oracle | 60.5% | 60.5% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | raw_reader | 59.6% | 59.6% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | market_regime | 59.6% | 59.6% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Coca-Cola | macro | 54.1% | 54.1% | "always up" 59.6% ± 5.2% | loses | loses | same |
| Coca-Cola | devils_advocate | 40.4% | 40.4% | "always up" 59.6% ± 5.2% | loses | loses | same |
| Coca-Cola | council | 58.2% | 58.2% | "always up" 59.6% ± 5.2% | no edge | no edge | same |
| Caterpillar | momentum | 60.5% | 60.5% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | mean_reversion | 60.5% | 60.5% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | ml_forecaster | 57.3% | 57.3% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | risk_officer | 60.8% | 60.8% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | news_reaction | 60.5% | 51.5% | "always up" 60.5% ± 5.2% | no edge | loses | **no edge → loses** |
| Caterpillar | pattern_oracle | 59.9% | 59.9% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | raw_reader | 60.5% | 60.5% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | market_regime | 60.5% | 60.5% | "always up" 60.5% ± 5.2% | no edge | no edge | same |
| Caterpillar | macro | 52.9% | 52.9% | "always up" 60.5% ± 5.2% | loses | loses | same |
| Caterpillar | devils_advocate | 39.5% | 39.5% | "always up" 60.5% ± 5.2% | loses | loses | same |
| Caterpillar | council | 39.2% | 39.2% | "always up" 60.5% ± 5.2% | loses | loses | same |
| Microsoft | momentum | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | mean_reversion | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | ml_forecaster | 51.5% | 51.5% | "always up" 59.4% ± 5.2% | loses | loses | same |
| Microsoft | risk_officer | 55.3% | 55.3% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | news_reaction | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | pattern_oracle | 58.5% | 58.5% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | raw_reader | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | market_regime | 59.4% | 59.4% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | macro | 56.7% | 56.7% | "always up" 59.4% ± 5.2% | no edge | no edge | same |
| Microsoft | devils_advocate | 40.6% | 40.6% | "always up" 59.4% ± 5.2% | loses | loses | same |
| Microsoft | council | 47.7% | 47.7% | "always up" 59.4% ± 5.2% | loses | loses | same |
| Goldman Sachs | momentum | 55.7% | 55.7% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | mean_reversion | 57.7% | 57.7% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | ml_forecaster | 51.2% | 51.2% | "always up" 59.5% ± 5.6% | loses | loses | same |
| Goldman Sachs | risk_officer | 56.4% | 56.4% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | news_reaction | 59.5% | 59.1% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | pattern_oracle | 51.2% | 51.2% | "always up" 59.5% ± 5.6% | loses | loses | same |
| Goldman Sachs | raw_reader | 59.5% | 59.5% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | market_regime | 59.5% | 59.5% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | macro | 61.5% | 61.5% | "always up" 59.5% ± 5.6% | no edge | no edge | same |
| Goldman Sachs | devils_advocate | 41.6% | 41.9% | "always up" 59.5% ± 5.6% | loses | loses | same |
| Goldman Sachs | council | 40.5% | 40.5% | "always up" 59.5% ± 5.6% | loses | loses | same |
| Home Depot | momentum | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | mean_reversion | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | ml_forecaster | 53.2% | 53.2% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | risk_officer | 55.0% | 55.0% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | news_reaction | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | pattern_oracle | 56.7% | 56.7% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | raw_reader | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | market_regime | 56.1% | 56.1% | "always up" 56.1% ± 5.3% | no edge | no edge | same |
| Home Depot | macro | 49.4% | 49.4% | "always up" 56.1% ± 5.3% | loses | loses | same |
| Home Depot | devils_advocate | 43.9% | 43.9% | "always up" 56.1% ± 5.3% | loses | loses | same |
| Home Depot | council | 47.4% | 47.4% | "always up" 56.1% ± 5.3% | loses | loses | same |
| Merck | momentum | 55.0% | 55.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | mean_reversion | 55.0% | 55.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | ml_forecaster | 47.4% | 47.4% | "always up" 55.0% ± 5.3% | loses | loses | same |
| Merck | risk_officer | 55.0% | 55.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | news_reaction | 55.0% | 56.7% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | pattern_oracle | 50.0% | 50.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | raw_reader | 55.0% | 55.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | market_regime | 55.0% | 55.0% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | macro | 52.6% | 52.6% | "always up" 55.0% ± 5.3% | no edge | no edge | same |
| Merck | devils_advocate | 45.0% | 45.0% | "always up" 55.0% ± 5.3% | loses | loses | same |
| Merck | council | 47.1% | 47.7% | "always up" 55.0% ± 5.3% | loses | loses | same |
| Boeing | momentum | 45.3% | 45.3% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | mean_reversion | 43.9% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | ml_forecaster | 54.1% | 54.1% | "same as last 20 days" 46.8% ± 5.3% | beats | beats | same |
| Boeing | risk_officer | 42.7% | 42.7% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | news_reaction | 44.2% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | pattern_oracle | 43.9% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | raw_reader | 43.9% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | market_regime | 43.9% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | macro | 43.9% | 43.9% | "same as last 20 days" 46.8% ± 5.3% | no edge | no edge | same |
| Boeing | devils_advocate | 56.1% | 56.1% | "same as last 20 days" 46.8% ± 5.3% | beats | beats | same |
| Boeing | council | 52.9% | 52.9% | "same as last 20 days" 46.8% ± 5.3% | beats | beats | same |
| IBM | momentum | 56.7% | 56.7% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | mean_reversion | 57.6% | 57.6% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | ml_forecaster | 53.2% | 53.2% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | risk_officer | 57.6% | 57.6% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | news_reaction | 47.7% | 57.9% | "always up" 57.6% ± 5.2% | loses | no edge | **loses → no edge** |
| IBM | pattern_oracle | 57.3% | 57.3% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | raw_reader | 57.6% | 57.6% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | market_regime | 57.6% | 57.6% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | macro | 55.0% | 55.0% | "always up" 57.6% ± 5.2% | no edge | no edge | same |
| IBM | devils_advocate | 42.4% | 42.4% | "always up" 57.6% ± 5.2% | loses | loses | same |
| IBM | council | 42.7% | 42.7% | "always up" 57.6% ± 5.2% | loses | loses | same |
| Main: the Dow + its companies (companies) | momentum | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | mean_reversion | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | ml_forecaster | 53.5% | 53.5% | "always up" 55.3% ± 1.0% | loses | loses | same |
| Main: the Dow + its companies (companies) | risk_officer | 55.2% | 55.2% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | news_reaction | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | pattern_oracle | 53.6% | 53.6% | "always up" 55.3% ± 1.0% | loses | loses | same |
| Main: the Dow + its companies (companies) | raw_reader | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | market_regime | 55.3% | 55.3% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | macro | 54.3% | 54.3% | "always up" 55.3% ± 1.0% | loses | loses | same |
| Main: the Dow + its companies (companies) | dow_breadth | 55.4% | 55.4% | "always up" 55.3% ± 1.0% | no edge | no edge | same |
| Main: the Dow + its companies (companies) | devils_advocate | 44.7% | 44.7% | "always up" 55.3% ± 1.0% | loses | loses | same |
| Main: the Dow + its companies (companies) | council | 48.2% | 48.2% | "always up" 55.3% ± 1.0% | loses | loses | same |

## 3. Every model, validation years (2016–2019)

Leave-one-year-out on the validation slice, the years the new data newly covers. The baseline is "always up" (or "always down" if that is commoner) on the same rows. n counts every row (all companies for the main council).

| Program | Model | Old | New | Best baseline (±95%) | Old verdict | New verdict | Changed? |
|---|---|---|---|---|---|---|---|
| Main: the Dow + its companies | momentum | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | mean_reversion | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | ml_forecaster | 60.6% | 60.6% | "always up" 62.3% ± 0.5% | loses | loses | same |
| Main: the Dow + its companies | risk_officer | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | news_reaction | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | pattern_oracle | 60.4% | 60.4% | "always up" 62.3% ± 0.5% | loses | loses | same |
| Main: the Dow + its companies | raw_reader | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | market_regime | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | macro | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| Main: the Dow + its companies | dow_breadth | 62.3% | 62.3% | "always up" 62.3% ± 0.5% | no edge | no edge | same |
| The Dow on its own | momentum | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | mean_reversion | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | ml_forecaster | 59.4% | 59.4% | "always up" 68.8% ± 2.9% | loses | loses | same |
| The Dow on its own | risk_officer | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | news_reaction | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | pattern_oracle | 68.3% | 68.3% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | raw_reader | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | market_regime | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| The Dow on its own | macro | 68.8% | 68.8% | "always up" 68.8% ± 2.9% | no edge | no edge | same |
| AMD | momentum | 52.9% | 52.9% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | mean_reversion | 54.0% | 54.0% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | ml_forecaster | 45.0% | 45.0% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | risk_officer | 52.6% | 52.6% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | news_reaction | 37.8% | 38.6% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | pattern_oracle | 37.3% | 37.3% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | raw_reader | 41.2% | 41.2% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | market_regime | 37.3% | 37.3% | "always up" 62.7% ± 3.0% | loses | loses | same |
| AMD | macro | 37.7% | 37.7% | "always up" 62.7% ± 3.0% | loses | loses | same |
| Johnson & Johnson | momentum | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | mean_reversion | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | ml_forecaster | 55.1% | 55.1% | "always up" 62.0% ± 3.0% | loses | loses | same |
| Johnson & Johnson | risk_officer | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | news_reaction | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | pattern_oracle | 61.2% | 61.2% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | raw_reader | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | market_regime | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Johnson & Johnson | macro | 62.0% | 62.0% | "always up" 62.0% ± 3.0% | no edge | no edge | same |
| Mosaic | momentum | 49.6% | 49.6% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | mean_reversion | 51.7% | 51.7% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | ml_forecaster | 49.9% | 49.9% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | risk_officer | 56.6% | 56.6% | "always up" 55.0% ± 3.1% | no edge | no edge | same |
| Mosaic | news_reaction | 50.7% | 46.2% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | pattern_oracle | 45.1% | 45.1% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | raw_reader | 55.0% | 55.0% | "always up" 55.0% ± 3.1% | no edge | no edge | same |
| Mosaic | market_regime | 48.6% | 48.6% | "always up" 55.0% ± 3.1% | loses | loses | same |
| Mosaic | macro | 55.0% | 55.0% | "always up" 55.0% ± 3.1% | no edge | no edge | same |
| Coca-Cola | momentum | 63.4% | 63.4% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | mean_reversion | 62.0% | 62.0% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | ml_forecaster | 58.2% | 58.2% | "always up" 61.9% ± 3.0% | loses | loses | same |
| Coca-Cola | risk_officer | 61.9% | 61.9% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | news_reaction | 61.9% | 62.4% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | pattern_oracle | 59.4% | 59.4% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | raw_reader | 61.9% | 61.9% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | market_regime | 61.9% | 61.9% | "always up" 61.9% ± 3.0% | no edge | no edge | same |
| Coca-Cola | macro | 56.4% | 56.4% | "always up" 61.9% ± 3.0% | loses | loses | same |
| Caterpillar | momentum | 66.0% | 66.0% | "always up" 66.0% ± 3.0% | no edge | no edge | same |
| Caterpillar | mean_reversion | 66.0% | 66.0% | "always up" 66.0% ± 3.0% | no edge | no edge | same |
| Caterpillar | ml_forecaster | 55.4% | 55.4% | "always up" 66.0% ± 3.0% | loses | loses | same |
| Caterpillar | risk_officer | 66.0% | 66.0% | "always up" 66.0% ± 3.0% | no edge | no edge | same |
| Caterpillar | news_reaction | 63.6% | 53.4% | "always up" 66.0% ± 3.0% | no edge | loses | **no edge → loses** |
| Caterpillar | pattern_oracle | 51.1% | 51.1% | "always up" 66.0% ± 3.0% | loses | loses | same |
| Caterpillar | raw_reader | 66.0% | 66.0% | "always up" 66.0% ± 3.0% | no edge | no edge | same |
| Caterpillar | market_regime | 66.0% | 66.0% | "always up" 66.0% ± 3.0% | no edge | no edge | same |
| Caterpillar | macro | 34.2% | 34.2% | "always up" 66.0% ± 3.0% | loses | loses | same |
| Microsoft | momentum | 74.8% | 74.8% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Microsoft | mean_reversion | 74.8% | 74.8% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Microsoft | ml_forecaster | 54.9% | 54.9% | "always up" 74.8% ± 2.7% | loses | loses | same |
| Microsoft | risk_officer | 74.8% | 74.8% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Microsoft | news_reaction | 73.5% | 60.8% | "always up" 74.8% ± 2.7% | no edge | loses | **no edge → loses** |
| Microsoft | pattern_oracle | 66.0% | 66.0% | "always up" 74.8% ± 2.7% | loses | loses | same |
| Microsoft | raw_reader | 74.8% | 74.8% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Microsoft | market_regime | 74.8% | 74.8% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Microsoft | macro | 74.7% | 74.7% | "always up" 74.8% ± 2.7% | no edge | no edge | same |
| Goldman Sachs | momentum | 49.6% | 49.6% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | mean_reversion | 50.0% | 50.0% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | ml_forecaster | 49.2% | 49.2% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | risk_officer | 49.2% | 49.2% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | news_reaction | 50.7% | 50.7% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | pattern_oracle | 47.5% | 47.5% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | raw_reader | 50.7% | 50.7% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | market_regime | 50.7% | 50.7% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Goldman Sachs | macro | 48.6% | 48.6% | "always up" 50.7% ± 3.6% | no edge | no edge | same |
| Home Depot | momentum | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | mean_reversion | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | ml_forecaster | 57.5% | 57.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | risk_officer | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | news_reaction | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | pattern_oracle | 57.9% | 57.9% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | raw_reader | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | market_regime | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Home Depot | macro | 60.5% | 60.5% | "always up" 60.5% ± 3.1% | no edge | no edge | same |
| Merck | momentum | 63.2% | 63.2% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Merck | mean_reversion | 63.2% | 63.2% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Merck | ml_forecaster | 55.6% | 55.6% | "always up" 63.2% ± 3.0% | loses | loses | same |
| Merck | risk_officer | 63.2% | 63.2% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Merck | news_reaction | 60.6% | 58.8% | "always up" 63.2% ± 3.0% | no edge | loses | **no edge → loses** |
| Merck | pattern_oracle | 43.5% | 43.5% | "always up" 63.2% ± 3.0% | loses | loses | same |
| Merck | raw_reader | 63.2% | 63.2% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Merck | market_regime | 63.2% | 63.2% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Merck | macro | 63.7% | 63.7% | "always up" 63.2% ± 3.0% | no edge | no edge | same |
| Boeing | momentum | 66.6% | 66.6% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | mean_reversion | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | ml_forecaster | 49.7% | 49.7% | "always up" 66.3% ± 2.9% | loses | loses | same |
| Boeing | risk_officer | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | news_reaction | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | pattern_oracle | 43.5% | 43.5% | "always up" 66.3% ± 2.9% | loses | loses | same |
| Boeing | raw_reader | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | market_regime | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| Boeing | macro | 66.3% | 66.3% | "always up" 66.3% ± 2.9% | no edge | no edge | same |
| IBM | momentum | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | mean_reversion | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | ml_forecaster | 48.7% | 48.7% | "always up" 55.3% ± 3.1% | loses | loses | same |
| IBM | risk_officer | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | news_reaction | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | pattern_oracle | 55.2% | 55.2% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | raw_reader | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | market_regime | 55.3% | 55.3% | "always up" 55.3% ± 3.1% | no edge | no edge | same |
| IBM | macro | 50.2% | 50.2% | "always up" 55.3% ± 3.1% | loses | loses | same |

## 4. Money for the example user (S$500, max loss S$50), test years

Average over 20 decision calendars; brackets show the worst to best calendar. With only 20 calendars (and no standard deviation saved) the range is shown in place of a ±95% margin.

| Program | Measure | Council old | Council new (range) | Best baseline (range) | Old | New | Changed? |
|---|---|---|---|---|---|---|---|
| Main: the Dow + its companies | S$500 became | S$915 | S$915 (S$792–S$1,175) | Always buy + stop-loss: S$915 (S$790–S$1,175) | better | better | same |
| Main: the Dow + its companies | purchases that lost >S$50 | 184.2 | 184.2 (167.0–202.0) | Always buy + stop-loss: 338.6 (319.0–356.0) | better | better | same |
| The Dow on its own | S$500 became | S$915 | S$915 (S$792–S$1,175) | Always buy + stop-loss: S$915 (S$790–S$1,175) | better | better | same |
| The Dow on its own | purchases that lost >S$50 | 2.0 | 2.0 (0.0–5.0) | Always buy + stop-loss: 2.2 (1.0–5.0) | better | better | same |
| AMD | S$500 became | S$2,708 | S$2,708 (S$551–S$5,961) | Always buy: S$4,793 (S$3,430–S$7,468) | worse | worse | same |
| AMD | purchases that lost >S$50 | 5.2 | 5.2 (4.0–6.0) | Always buy + stop-loss: 26.0 (21.0–29.0) | better | better | same |
| Johnson & Johnson | S$500 became | S$949 | S$949 (S$687–S$1,254) | Always buy: S$1,108 (S$985–S$1,360) | worse | worse | same |
| Johnson & Johnson | purchases that lost >S$50 | 2.2 | 2.2 (1.0–4.0) | Always buy: 1.8 (1.0–2.0) | worse | worse | same |
| Mosaic | S$500 became | S$435 | S$435 (S$124–S$989) | Always buy: S$542 (S$391–S$793) | worse | worse | same |
| Mosaic | purchases that lost >S$50 | 8.6 | 8.6 (7.0–11.0) | Always buy + stop-loss: 20.6 (16.0–26.0) | better | better | same |
| Coca-Cola | S$500 became | S$1,043 | S$1,043 (S$868–S$1,313) | Always buy + stop-loss: S$1,028 (S$834–S$1,292) | better | better | same |
| Coca-Cola | purchases that lost >S$50 | 0.6 | 0.6 (0.0–2.0) | Always buy + stop-loss: 2.0 (1.0–4.0) | better | better | same |
| Caterpillar | S$500 became | S$2,268 | S$2,268 (S$983–S$4,184) | Always buy: S$2,432 (S$1,863–S$3,267) | worse | worse | same |
| Caterpillar | purchases that lost >S$50 | 9.0 | 9.0 (3.0–13.0) | Always buy + stop-loss: 18.0 (13.0–22.0) | better | better | same |
| Microsoft | S$500 became | S$1,272 | S$1,272 (S$728–S$2,133) | Always buy: S$1,660 (S$1,452–S$2,000) | worse | worse | same |
| Microsoft | purchases that lost >S$50 | 4.0 | 4.0 (2.0–6.0) | Always buy + stop-loss: 9.0 (7.0–11.0) | better | better | same |
| Goldman Sachs | S$500 became | S$1,319 | S$1,319 (S$879–S$1,803) | Always buy: S$1,737 (S$1,499–S$2,081) | worse | worse | same |
| Goldman Sachs | purchases that lost >S$50 | 4.8 | 4.8 (3.0–6.0) | Always buy + stop-loss: 9.8 (8.0–11.0) | better | better | same |
| Home Depot | S$500 became | S$834 | S$834 (S$438–S$1,387) | Always buy: S$872 (S$642–S$997) | worse | worse | same |
| Home Depot | purchases that lost >S$50 | 2.8 | 2.8 (2.0–4.0) | Always buy + stop-loss: 7.4 (6.0–11.0) | better | better | same |
| Merck | S$500 became | S$946 | S$946 (S$639–S$1,171) | Always buy: S$1,029 (S$851–S$1,328) | worse | worse | same |
| Merck | purchases that lost >S$50 | 2.2 | 2.2 (1.0–4.0) | Always buy + stop-loss: 5.6 (4.0–7.0) | better | better | same |
| Boeing | S$500 became | S$295 | S$295 (S$172–S$563) | Always buy + stop-loss: S$291 (S$150–S$546) | better | better | same |
| Boeing | purchases that lost >S$50 | 11.4 | 11.4 (10.0–13.0) | Always buy + stop-loss: 21.4 (18.0–26.0) | better | better | same |
| IBM | S$500 became | S$1,262 | S$1,262 (S$819–S$1,708) | Always buy + stop-loss: S$1,315 (S$913–S$1,886) | worse | worse | same |
| IBM | purchases that lost >S$50 | 9.6 | 9.6 (8.0–11.0) | Always buy + stop-loss: 13.4 (12.0–15.0) | better | better | same |

## 5. Summary counts

- Direction results compared: 156 test-year, 118 validation-year.
- Verdicts that changed: 5 (Caterpillar news_reaction (test): no edge → loses; IBM news_reaction (test): loses → no edge; Caterpillar news_reaction (validation): no edge → loses; Microsoft news_reaction (validation): no edge → loses; Merck news_reaction (validation): no edge → loses).
- Scores that moved by 0.5 points or more: 12.
- Money results where the council's side of the baseline changed: 0 (none).
- Test-year models that beat their best baseline after the update: 3 of 156.

## 6. What this means

**No conclusion changes.** Filling the news gap gave the news analyst about 840 more training days for the Dow (2016–2019) and gave the validation years world news for the first time, but it still never beats its best baseline anywhere. Most of its scores did not move at all, because on most stocks it still learns to say "up" every time, which ties "always up". Where it did move, it mostly got worse: Caterpillar fell 9 points on the test years (60.5% to 51.5%, now significantly below "always up"), and Caterpillar, Microsoft and Merck fell below "always up" on the validation years. The one improvement, IBM (47.7% to 57.9% on the test years), only lifts it from losing to tying. The council's decisions did not change: its tuned rule buys at every decision with the direction check off, and the risk models that set the amount and the stop do not read news, so every money result (S$500 growth and purchases that broke the S$50 limit) is identical for all 13 councils. The only 3 test-year results that beat a baseline (Boeing's ML Forecaster, Devil's Advocate and council) were already there and do not use news. The margins did not tighten either: the test years are still 2020–2026 with 342 decisions per council (10,051 for the companies), so the ±95% margin stays about ±5 points. The extra data added training years, not test days. Our honest reading is that daily world headlines carry no usable signal for 20-day direction in this setup, and the council's value remains in managing risk, not predicting direction.
