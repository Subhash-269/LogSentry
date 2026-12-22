# LogSentry

Finding a red team in a billion real logins, then explaining each alert with an LLM triage agent grounded in MITRE ATT&CK.

**Status:** weekend 1 of 3. The data pipeline and the Isolation Forest baseline are built. Results on the real data come next.

## Data

[LANL 2015 Comprehensive, Multi-Source Cyber-Security Events](https://csr.lanl.gov/data/cyber1/): 58 days of authentication events from LANL's corporate network, with 749 logins made by a red team using compromised accounts. Only `auth.txt` and `redteam.txt` are used.

Usernames and computer names are anonymised (`U66@DOM1`, `C17693`), and time is counted in seconds from the start of the dataset.

## Pipeline (weekend 1)

| Step | Command | Output |
|---|---|---|
| Look at the raw files and when the red team was active | `logsentry inspect` | printed |
| Stream `auth.txt.gz` into a Parquet slice (default: 14 days, all human users) | `logsentry subset` | `data/interim/auth.parquet` |
| Build user-hour features and attach labels | `logsentry features` | `data/processed/features.parquet` |
| Score with Isolation Forest and evaluate | `logsentry iforest` | `results/iforest_metrics.md` |

### Choices that affect the numbers

- **No oversampling of red-team users.** The slice keeps either every human user or a uniform sample. Keeping all red-team users and sampling the rest would raise the share of positives in the slice and inflate precision@k.
- **Report the base rate and lift next to every precision.** With a few hundred positive user-hours among millions, absolute precision will be low. The useful comparison is how much better than random, and how much better than the baseline.
- **Wilson 95% intervals** on every precision@k, because a top 10 can contain only 0 to 10 hits.
- **History features look only backwards** (for example, "destinations this user has never reached before"). The first 2 days of the slice serve as history only and aren't scored.
- **Machine accounts (`C123$`) and `ANONYMOUS LOGON` are dropped.** The model is about people.
- **Two evaluation levels:** user-hour, and user-day (the highest hourly score in the day). The user-day level is closer to what an analyst reviews.

See [docs/prior-work.md](docs/prior-work.md) for the papers and audits behind these choices. In particular, Larroche (2026, [arXiv 2607.29390](https://arxiv.org/abs/2607.29390)) shows how sampling, filtering and splitting choices inflated earlier LANL results.

## Quick start

```bash
uv sync
uv run python -m pytest                    # includes an end-to-end run on synthetic data

# Try the pipeline before the real download finishes:
uv run python -m logsentry --raw data/synth synth
uv run python -m logsentry --raw data/synth subset --days 10 --start-day 0
uv run python -m logsentry features
uv run python -m logsentry iforest

# Real data: put auth.txt.gz and redteam.txt.gz in data/raw/, then
uv run python -m logsentry inspect
uv run python -m logsentry subset            # one pass over auth.txt.gz; stops after the window
uv run python -m logsentry features
uv run python -m logsentry iforest
```

## Results

Not run on the real data yet.

## Roadmap

- Weekend 2: a dense autoencoder on daily feature vectors in TensorFlow (an LSTM only if it beats the dense one), a forecast of hourly login volume whose residual becomes a third anomaly score, a rank-averaged blend, and a section on false positives.
- Weekend 3: an LLM triage agent (evidence pack plus retrieval over ATT&CK pages), triage notes graded for technique accuracy and faithfulness, and a Streamlit dashboard on Cloud Run.
