# LogSentry

Finding a red team in a billion real logins, then explaining each alert with an LLM triage agent grounded in MITRE ATT&CK.

**Status:** weekend 1 of 3. The data pipeline, three baselines and a past-only Isolation Forest are built. Results on the real data come next.

## Data

[LANL 2015 Comprehensive, Multi-Source Cyber-Security Events](https://csr.lanl.gov/data/cyber1/): 58 days of authentication events from LANL's corporate network, with 749 logins made by a red team using compromised accounts. Only `auth.txt` and `redteam.txt` are used.

Usernames and computer names are anonymised (`U66@DOM1`, `C17693`), and time is counted in seconds from the start of the dataset.

## Pipeline (weekend 1)

| Step | Command | Output |
|---|---|---|
| Look at the raw files and when the red team was active | `inspect` | printed |
| One pass over `auth.txt.gz`: count each (hour, account, source, destination, auth type, logon type, orientation, result) combination, all 58 days, all accounts | `compact` | `data/interim/auth_hourly.parquet` |
| Build account-hour and account-day features, attach labels | `features` | `data/processed/features_*.parquet` |
| Score with three baselines and a rolling Isolation Forest, evaluate side by side | `score` | `results/metrics.md` |

### Choices that affect the numbers

- **Nothing is filtered by label.** Every account is kept, including computer accounts (`C123$`), local accounts and `ANONYMOUS LOGON`, and every auth type. Red-team users aren't oversampled. Earlier LANL work that sampled or filtered accounts reported inflated results (log2vec; see Larroche 2026).
- **All 58 days.** The red team is active only in the first half. The later days have no labels, so the daily alert budget there is spent entirely on false alarms, as it would be in production.
- **No score uses the future.** Isolation Forest is refit every day on the previous 14 days only. Features such as "destinations this account has never reached before" look only backwards. Day 0 serves as history and isn't scored.
- **Baselines a model must beat:**
  - random ranking;
  - distinct destination computers per account (a label-free count that beat every detector in the AuthBench audit);
  - first-time destinations (the "first authentication" rule from Bowman et al., RAID 2020).
- **The primary unit is the account-day,** scored as the worst hour of that day, which can be compared with Tuor et al. (2018). Account-hours are also reported.
- **Lift over random, Wilson 95% intervals, and recall at a daily alert budget** (an analyst reads the top 10, 50 or 500 accounts each day). Absolute precision will be low, and ROC-AUC isn't reported because even weak detectors reach about 0.95 on this data.
- **Ties are broken at random** with a fixed seed. The rule baselines give many tied integer scores, and breaking ties by row order would bias them.
- **It's essentially one intrusion.** About 96% of red-team events come from one source computer (C17693), so these results don't show that the method generalises to other attacks.

See [docs/prior-work.md](docs/prior-work.md) for the papers and audits behind these choices. In particular, Larroche (2026, [arXiv 2607.29390](https://arxiv.org/abs/2607.29390)) shows how sampling, filtering and splitting choices inflated earlier LANL results.

## Quick start

```bash
uv sync
uv run python -m pytest                    # includes an end-to-end run on synthetic data

# Try the pipeline before the real download finishes:
uv run python -m logsentry --raw data/synth synth
uv run python -m logsentry --raw data/synth compact
uv run python -m logsentry features
uv run python -m logsentry score

# Real data: put auth.txt.gz and redteam.txt.gz in data/raw/, then
uv run python -m logsentry inspect
uv run python -m logsentry compact           # one pass over the 7.2 GB file
uv run python -m logsentry features
uv run python -m logsentry score
# Short of memory? compact --sample-pct 25 keeps a uniform quarter of accounts.
```

## Results

Not run on the real data yet.

## Roadmap

- Weekend 2: a dense autoencoder on daily feature vectors in TensorFlow (an LSTM only if it beats the dense one), a forecast of hourly login volume whose residual is tested as an extra signal (red-team logins are low-volume, so it may add little; an ablation will show), a rank-averaged blend, and a section on false positives.
- Weekend 3: an LLM triage agent (evidence pack plus retrieval over ATT&CK pages), triage notes graded for technique accuracy and faithfulness, and a Streamlit dashboard on Cloud Run.
