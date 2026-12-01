# GripSense-LLM: Frustration-Aware Coding Assistance

LLM coding assistants fail in frustrating ways (confidently wrong fixes, repeated explanations, invented functions)
and carry on unaware, even when users complain. GripSense-LLM detects frustration from chat text, keyboard and mouse,
eye tracking and wrist photoplethysmography (PPG), recorded on one clock, and responds by admitting the mistake and
switching to a verified fix. This repository holds the experimental testbed, the analysis code and the aggregated
results of a within-subjects lab study with 16 participants.

DS4101 Human-Technology Interaction, Plaksha University, Monsoon 2026. Team: Aditya Masutey, Saksham Bali, Vansh Kohli.
Slides: [`docs/GripSense-LLM_Endterm.pdf`](docs/GripSense-LLM_Endterm.pdf).

![Visual summary](docs/visual_summary.png)

## Research questions and main results

- **RQ1:** can the signals detect frustration caused by the assistant's own failures?
- **RQ2:** does repair (admitting the failure and giving the correct code) help people recover?
- **RQ3:** how often do people apply wrong AI fixes, and does repair change that?

| Finding | Result |
|---|---|
| Data | 16 participants (15 complete), 99 scripted failures (47 repaired), 400 chat messages |
| Do users say they are frustrated? | A complaint or negative message in 80% of failures, but it doesn't track the frustration rating (Spearman 0.00) and covers only 18% of failure time |
| Detection in unseen people (AUROC, leave-one-participant-out) | 0.76 with all signals (95% CI 0.70–0.81) vs 0.50 for the live threshold rule; 0.79 with message content; 0.80 adding where the mouse pointer is |
| Text vs sensors, per failure | Text alone flags 88% of failures, sensors 79%, both together 95% |
| Repair (RQ2), when it arrived | Frustration −0.8 on a 1–5 scale (mixed model, p = .002); correct code a median 16 s sooner, but this is less certain (p = .13–.15 with means or a mixed model); trust unchanged |
| Repairs that never arrived | 8 of 40: the repair waited for the person's next message. Counting them at the person's no-repair level, frustration is −0.5 (p = .049) |
| Reliance (RQ3) | A wrong fix was applied in 97% of code failures and 87% of all wrong fixes were applied; repair didn't change this |

Labels are failure periods (from the 2nd wrong reply to the correct code) vs calm coding, a proxy for frustration.
Robustness checks, the per-failure breakdown and an offline replay of an automatic trigger are in
[`results/`](results) and in the appendix of the slides.

## Repository layout

| Folder | What is in it |
|---|---|
| [`testbed/backend`](testbed/backend) | FastAPI server: orchestrator (scripted failures, triggers, repair), LLM client (`gpt-oss-20b` via Groq), recorder, Lab Streaming Layer bridges, tests |
| [`testbed/frontend`](testbed/frontend) | Participant app (React, Monaco editor, Pyodide) and researcher dashboard |
| [`testbed/content`](testbed/content) | The two debugging tasks (Bloom filter, reservoir sampling) and their failure scripts |
| [`testbed/config`](testbed/config) | Sensors, adaptation and counterbalancing |
| [`testbed/analysis`](testbed/analysis) | `merge_session.py` (aligns all streams on one clock), `nlp_text.py` (chat text analysis); earlier check-in scripts (`build_episode_table.py`, `train_detector.py`, `eda_first3.py`, `personal_baseline.py`, `plot_session.py`, `power.py`) |
| [`testbed/analysis/final`](testbed/analysis/final) | The final analysis behind every number in the slides (see below) |
| [`results`](results) | Aggregated results (JSON and CSV) and [`figures`](results/figures) |
| [`docs`](docs) | Slides (PDF), visual summary, [`PROTOCOL.md`](docs/PROTOCOL.md), [`IMPLEMENTATION_SPEC.md`](docs/IMPLEMENTATION_SPEC.md) |
| [`future_platform_v4`](future_platform_v4) | Next version of the testbed, built and tested (106 automated tests) but not yet run with participants |

## Final analysis (`testbed/analysis/final`)

| Script | Output in `results/` |
|---|---|
| `build_tables.py` | Episode table, labelled 2-s windows with per-person z-scores, quality table (`qc_table.csv`) |
| `analyze.py` | Repair statistics, detection models, figures (`summary.json`, `rq2_repair.csv`, `detection_results.csv`) |
| `checks.py` | Chatting vs coding, signals vs ratings, text vs sensors (`checks.json`) |
| `rq2_robustness.py`, `repair_delivery.py` | Repair effect in subsets; delivered vs undelivered repairs (`rq2_robustness.csv`, `repair_delivery.json`) |
| `extra_features.py`, `extra_checks.py`, `mouse_location.py` | Extra keystroke, mouse and gaze features; detection robustness; mouse location (`extra_checks.json`, `mouse_location.json`) |
| `detection_by_type.py`, `closed_loop_sim.py` | Detection by failure type; offline replay of an automatic trigger (`detection_by_type.json`, `closed_loop_sim.json`) |
| `reliance.py`, `b2_report.py` | Wrong-fix reliance (RQ3); report on the extra features |
| `fig_timeline.py` | One-session timeline (`figures/fig_timeline_P04.png`) |

Run from `testbed/` after merging the sessions (Python 3.12, `conda env create -f environment.yml`):

```powershell
python analysis\merge_session.py --session data\sessions\<ID> --ppg <ppg folder> --gazepoint-yml <NNNN-user.yml.gz>
python analysis\nlp_text.py
python analysis\final\build_tables.py
python analysis\final\analyze.py
python analysis\final\checks.py
python analysis\final\extra_features.py --data data\sessions --out analysis\final_out\extra
python analysis\final\extra_checks.py
python analysis\final\rq2_robustness.py
python analysis\final\repair_delivery.py
python analysis\final\mouse_location.py
python analysis\final\detection_by_type.py
python analysis\final\closed_loop_sim.py
python analysis\final\reliance.py --data data\sessions --out analysis\final_out\reliance
python analysis\final\fig_timeline.py P04 bloom_filter
```

## Study design

| | |
|---|---|
| Design | Within subjects: repair vs no repair per failure, 4 counterbalanced orders |
| Session | 1-min rest baseline, task 1 (10 min), 1-min pause, task 2 (10 min) |
| Failures | 4 per task: wrong fix, invented function, second wrong fix, explanation loop. No repair: 3 wrong replies, then the correct code. Repair: from the 2nd wrong reply, a trigger (complaint words, thumbs-down, researcher key or live sensor rule) brings an acknowledgement plus the verified correct code |
| Measures | Frustration and trust (1–5) after each failure; gaze and pupil (Gazepoint GP3, 60 Hz), wrist PPG (MAXREFDES280, 100 Hz), keyboard, mouse, chat, code and test runs |

Details: [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Running the testbed

Windows, PowerShell; full guide in [`testbed/README.md`](testbed/README.md).

```powershell
cd testbed
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Conda
conda activate gripsense
copy .env.example .env      # add your Groq API keys
python -m pytest backend
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -NoMockECG
```

## Data statement and ethics

Participants gave informed consent, could stop at any time and were debriefed that the failures were scripted. Consent
covered collection and analysis by the team, not public release, so raw session data (signals, chat text, video) are
not in this repository. Participant IDs are pseudonymous, and `results/` holds aggregated values only.

## License

MIT, see [`LICENSE`](LICENSE).
