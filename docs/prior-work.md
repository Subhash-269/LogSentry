# Prior work and lessons

A survey of detection work on the LANL 2015 auth/red-team data, critiques of that data as a benchmark, and work on LLM alert triage. Compiled 2026-12-22.

Each source is marked **[read]** (full text or its evaluation section was read) or **[abstract]**/**[search]** (only the abstract or a search result was seen). Check anything marked [abstract] or [search] before quoting a number from it.

## The dataset

- Kent, A. D. (2015). *Comprehensive, Multi-Source Cyber-Security Events.* Los Alamos National Laboratory. https://csr.lanl.gov/data/cyber1/ · DOI 10.17021/1179829 **[read]**
- Kent, A. D. (2015). "Cybersecurity data sources for dynamic network research." In *Dynamic Networks in Cybersecurity*, Imperial College Press. No open full text was found, so cite the dataset page above.

Facts that matter here:
- `auth.txt.gz` is 7.2 GB compressed and about 70 GB uncompressed.
- `redteam.txt` holds only time, user, source and destination.
- Failed authentications are included only for users who succeed somewhere in the data.
- The label count depends on how events are deduplicated and filtered: 749 raw rows, 715 distinct, 702 after Larroche's filtering, and 518–525 when events are merged into graph edges.

## Detection papers on LANL

| Paper | Method | Unit | Headline | Watch out |
|---|---|---|---|---|
| Tuor et al. 2018, [arXiv 1712.00557](https://arxiv.org/abs/1712.00557) **[read]** | LSTM language models over raw auth lines; trains on day k−1, scores day k | event, user-day | User-day AUC: Isolation Forest 0.763, PCA 0.754, best language model 0.876. Event AUC 0.98. | "AP" in this paper is **Average Percentile**, not average precision. Weekends are dropped. Dev = days 1–12, test = days 13+. |
| Brown et al. 2018, [arXiv 1803.04967](https://arxiv.org/abs/1803.04967) **[read]** | LSTM with attention | event | AUC > 0.99 | Trains on day 7 (1 red-team event) and tests on day 8 (261). A third of all labels fall on one day. |
| Bowman et al., RAID 2020, [paper](https://www.usenix.org/conference/raid2020/presentation/bowman) **[read]** | node2vec on the auth graph plus a link predictor | event | TPR 85%, FPR 0.9% (107,960 false positives). Rule "flag any first-time authentication": TPR 72%, FPR 4.4%. Isolation Forest: TPR 9%. | The train/test split is not in time order. |
| King & Huang, NDSS 2022 (Euler), [paper](https://www.ndss-symposium.org/ndss-paper/auto-draft-227/) **[read]** | GCN + GRU over 30-minute snapshots | edge | AUC 0.991, but **average precision 0.052** and precision 0.005 | 28% of malicious edges were already seen in training. |
| Liu et al., CCS 2019 (log2vec), [DOI](https://dl.acm.org/doi/10.1145/3319535.3363224) **[read]** | graph embedding | log entry | AUC 0.91 | **Sampled 50 of 98 compromised users and 90 benign users.** This is the sampling inflation that this project avoids. |
| Tuor et al. 2017, [arXiv 1710.00811](https://arxiv.org/abs/1710.00811) **[abstract]** | autoencoder/RNN on user-day aggregates | user-day | not applicable | Evaluated on **CERT**, not LANL. Cite it only for the feature design. |

Detectors as reported vs. under Larroche's re-evaluation (2026, below):

| Detector | AUC reported | AUC re-evaluated | Average precision reported | Average precision re-evaluated |
|---|---|---|---|---|
| Pikachu (NOMS 2022) | 94 | 78.3 | not reported | 0.00 |
| Euler (NDSS 2022) | 99.1 | 98.0 | 5.23 | 0.02 |
| Argus (S&P 2024) | 99.8 | 98.4 | 32.3 | 0.09 |

All values are percentages.

## Critiques of the benchmark (read these first)

- **Larroche, C. (2026).** "On fair and realistic performance evaluations for graph-based lateral movement detectors." ESORICS 2026. [arXiv 2607.29390](https://arxiv.org/abs/2607.29390) · code [cl-anssi/LMDEval](https://github.com/cl-anssi/LMDEval) **[read]**
  - Sampling: "downsampling or entirely excluding user accounts that are not involved in any malicious event unrealistically decreases the false positive rate."
  - Keeping only NTLM, or dropping local and computer accounts, also inflates results.
  - Almost all labels come from one simulated intrusion and one source host, C17693. LANL "should thus only be used to evaluate unsupervised learning methods."
  - Recommended protocol: use all remote LogOn events, train on the first 41 hours, and keep days 31–58 (which have no labels) for measuring the false-positive rate.
- **Arp et al. (2022).** "Dos and Don'ts of Machine Learning in Computer Security." USENIX Security. [arXiv 2010.09470](https://arxiv.org/abs/2010.09470) **[abstract]**. The general reference for sampling bias, the base-rate fallacy and weak baselines.
- **AuthBench** (2026, personal project with a Zenodo DOI, not peer-reviewed). [github.com/SaniAdamou14/AuthBench](https://github.com/SaniAdamou14/AuthBench) **[read]**
  - 95.5% of distinct red-team events come from C17693.
  - At a budget of 500 user-days per day, simply **ranking users by the number of distinct destination computers caught 56.8% of campaigns and beat every detector**: Isolation Forest 16%, VAE 37.7%, Euler 45.7%.
  - No detector catches anything at 10 alerts per day.
  - Ranking by detector seed flipped between runs.
- **lanl-auth-assurance** (personal project). [github.com/aishsunil06/lanl-auth-assurance](https://github.com/aishsunil06/lanl-auth-assurance) **[read]**
  - A random split gives AUC 0.97; forward-in-time splits give 0.35–0.51.
  - Novel-destination signals fade as the intrusion goes on: the share of red-team hops reaching a new destination falls from 0.64 (days 1–15) to 0.22 (days 16–30).
  - Red-team hops average about 1.5 events each, against about 29 for normal hops.
- **Bouček & Husák, CNSM 2025**, a replication of lateral movement detectors [search]. **Wang et al., ACSAC 2025**, "R+R" [search].
- Practitioner thread: "Baselines built from observed history get poisoned", r/cybersecurity, https://www.reddit.com/r/cybersecurity/comments/1wivcen/ **[read]**. By day 12, 58% of the foothold host's "normal" history was the intrusion itself.

## LLMs, ATT&CK and SOC triage

- **CTIBench**, NeurIPS 2024 Datasets & Benchmarks track. [arXiv 2406.07599](https://arxiv.org/abs/2406.07599) **[read]**. ATT&CK technique extraction macro-F1: GPT-4 0.64, Llama3-70B 0.47.
- **Haque et al. (2026)**, 29 technique-extraction methods compared. [arXiv 2604.07470](https://arxiv.org/abs/2604.07470) **[abstract]**. Up to a third of errors are confusions between sibling techniques.
- **Fayyazi et al. (2024)**, RAG for TTPs. [arXiv 2401.00280](https://arxiv.org/abs/2401.00280) **[abstract]**. Precision is low and recall high.
- **Tsegai et al. (2026)**, "From Investigation Failures to Reliable SOC Agents" (Alert-Bench). [arXiv 2610.10608](https://arxiv.org/abs/2610.10608) **[read]**
  - Standard agent patterns missed at least 40% of attack alerts.
  - Agents treat "no records found" as benign.
  - Same-context self-refinement broke more decisions than it fixed. A critic in a separate context helped.
- Practitioners on AI and alert fatigue: r/cybersecurity, https://www.reddit.com/r/cybersecurity/comments/1wny3gh/ **[read]**. Analysts trust summaries blindly, and the work moves from reviewing alerts to reviewing the AI.

## What this project takes from them

1. **Keep every account, and every authentication type.** No sampling by label (log2vec, Larroche). This is already done for users. Machine and local accounts are still dropped, which needs to change.
2. **Split by time, never at random.** Score only with data from before each event. Keep the label-free late days for measuring false-positive rate (Larroche, assurance).
3. **Primary unit is the user-day**, which can be compared with Tuor 2018. Report events or campaigns second.
4. **Baselines the model has to beat:** random, the first-time-authentication rule (Bowman), and distinct destinations per user-day (AuthBench). Beating Isolation Forest alone means nothing.
5. **Headline lift and recall at an alert budget, not ROC-AUC.** Honest average precision on this data is about 0.0002–0.006.
6. **Say plainly that this is one intrusion.** Report results by source host and use bootstrap confidence intervals.
7. **The forecast residual is unlikely to fire on its own**, because red-team hops are low-volume. Treat it as a context feature and test it with an ablation.
8. **Run 3–5 seeds** for every learned model.
9. **Triage agent:**
   - Pick technique IDs only from the retrieved ATT&CK pages.
   - Count confusions between sibling techniques (T1078/T1021/T1550) as their own error class.
   - Never accept "no evidence" as grounds for a benign verdict.
   - Use a separate-context critic, not self-refinement.
