# GripSense-LLM: Frustration-Aware Coding Assistance

LLM coding assistants often fail in ways that frustrate their users (confidently wrong fixes, repeated explanations,
invented functions), yet they carry on unaware, even when users complain. GripSense-LLM senses
frustration from chat text, keyboard and mouse dynamics, eye tracking and wrist photoplethysmography (PPG), recorded on
one clock, and responds by acknowledging its mistake and switching to a verified fix. This repository contains the
experimental testbed, the analysis pipeline and the aggregated results of a within-subjects lab study with 16
participants.

DS4101 Human-Technology Interaction, Plaksha University, Monsoon 2026.
Team: Aditya Masutey, Saksham Bali, Vansh Kohli. Slides: [`docs/GripSense-LLM_Endterm.pdf`](docs/GripSense-LLM_Endterm.pdf).

![Visual summary](docs/visual_summary.png)

## Research questions

| | Question |
|---|---|
| RQ1 | Can eye tracking, wrist PPG, interaction logs and chat text detect frustration caused by the assistant's own failures? |
| RQ2 | Does repair (admitting the failure and giving correct help) lower frustration and speed up recovery? |
| RQ3 | How often do people accept wrong AI fixes, and does repair change that? |

## Results

| Finding | Value |
|---|---|
| Participants / failures / two-second windows | 16 (15 complete, 1 partial) / 99 (47 repaired) / 8,764 |
| Failures rated 3+ for frustration (1–5) | 68% (46% rated 4–5) |
| Failures with a complaining or negative message: all / rated 4–5 | 80% / 26 of 30 |
| How negative messages were vs the failure's frustration rating (Spearman) | 0.00 |
| Share of failure time with any typed message | 18% |
| Repair: time to correct code, median per person (repairs that arrived) | 65 s vs 97 s; difference −16 s (95% CI −35 to −4), p = .017, faster for 12 of 14; less certain with per-person means (p = .15) or a mixed model (p = .13) |
| Repair: frustration rating, when the repair arrived | −0.8 points (mixed model, p = .002), holds in every subset; trust unchanged |
| Repairs that never arrived before time ran out (repair waited for the next message) | 8 of 40 repaired code failures, not rated; counted at the person's no-repair level: −0.5 (p = .049); worst case (rated 5): no effect |
| Recovery after the same correct code (time to pass the test) | 11 s vs 11 s (no difference) |
| Code failures in which a wrong AI fix was applied / all wrong fixes applied | 97% (84 of 87) / 87% (192 of 221) |
| Wrong fixes applied in the failure after a repaired vs an unrepaired one | 85% vs 81% (p = .59) |
| Detection on unseen participants (AUROC), live threshold rule | 0.50 |
| Detection on unseen participants (AUROC), all signals, random forest | 0.76 (95% CI 0.70–0.81) |
| Single signal groups (AUROC) | keyboard + mouse 0.68, pupil 0.64, gaze location 0.58, heart rate 0.52, wrist motion 0.51 |
| Chat text alone, windows with a message (AUROC) | 0.78 |
| Sensors + message content (AUROC) | 0.79 |
| Only windows where the chat was in use (AUROC) | 0.73 (physiology alone 0.65) |
| Failures flagged: text alone / sensors alone / either | 88% / 79% / 95% |
| Where the mouse pointer is (chat vs editor): alone / added to all signals (AUROC) | 0.73 / 0.80 (gaze location from the eye tracker: 0.58) |
| Detection robustness (AUROC): + extra keystroke, mouse, gaze features / without P01 / label from 1st wrong reply | 0.77 / 0.75 / 0.74 |
| Offline replay: text-or-sensor trigger armed repair in failures that reached a 2nd wrong reply | 88 of 88, a median 17 s before the study's trigger |

Full numbers: [`results/summary.json`](results/summary.json), [`results/checks.json`](results/checks.json), [`results/extra_checks.json`](results/extra_checks.json),
[`results/rq2_robustness.csv`](results/rq2_robustness.csv), [`results/closed_loop_sim.json`](results/closed_loop_sim.json), [`results/detection_by_type.json`](results/detection_by_type.json), [`results/mouse_location.json`](results/mouse_location.json), [`results/repair_delivery.json`](results/repair_delivery.json), [`results/rq2_repair.csv`](results/rq2_repair.csv),
[`results/detection_results.csv`](results/detection_results.csv), [`results/text_analysis_report.md`](results/text_analysis_report.md).
Figures: [`results/figures/`](results/figures). Detection labels are failure periods (from the 2nd wrong reply to the
correct code) versus calm coding, a proxy for frustration; all models are evaluated leave-one-participant-out.

## How it works

- **Participant app** (React + TypeScript, Monaco editor, Pyodide): the participant debugs a Python program and chats
  with the assistant; runs, test results, keystrokes (categories only), mouse and chat are logged.
- **Researcher dashboard**: live signals, failure state and a manual trigger key.
- **Backend** (FastAPI, `testbed/backend`): the orchestrator scripts the assistant's failures (F1 confidently wrong fix,
  F3 invented function, F4 second wrong fix, F2 explanation loop), runs the triggers (complaint words, thumbs-down,
  researcher key, live sensor rule) and the repair; the LLM (`gpt-oss-20b` via Groq) writes replies; the recorder
  writes every stream.
- **Recording**: all streams on one Lab Streaming Layer clock; bridges for the Gazepoint GP3 eye tracker
  (`gazepoint_lsl.py`) and a Movesense ECG strap (`movesense_lsl.py`); the wrist PPG band (MAXREFDES280) is recorded in
  its own app and aligned offline.

## Study design

| | |
|---|---|
| Design | Within subjects; repair vs no repair per failure, 4 counterbalanced orders |
| Session | 1-min rest baseline, task 1 (10 min), 1-min pause, task 2 (10 min) |
| Tasks | Bloom filter and reservoir sampling, 3 bugs each |
| Failures | 4 per task; no repair: 3 wrong replies then the correct code; repair: from the 2nd wrong reply a trigger leads to an acknowledgement plus the verified correct code |
| Measures | Frustration and trust (1–5) after each failure; gaze, pupil, wrist PPG, keyboard, mouse, chat, code, test runs |
| Apparatus | Gazepoint GP3 (60 Hz), MAXREFDES280 wrist PPG (100 Hz), laptop browser logs |

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md) and [`docs/IMPLEMENTATION_SPEC.md`](docs/IMPLEMENTATION_SPEC.md).

## Analysis pipeline

```powershell
cd testbed
python analysis\merge_session.py --session data\sessions\<ID> --ppg <ppg folder> --gazepoint-yml <NNNN-user.yml.gz>
python analysis\nlp_text.py               # chat text scores and text-only detection
python analysis\final\build_tables.py     # episode table, labelled 2-s windows, quality table
python analysis\final\analyze.py          # repair statistics, detection models, figures -> analysis\final_out
python analysis\final\checks.py           # chatting vs coding, ratings vs signals, text vs sensors
python analysis\final\rq2_robustness.py   # repair effect in subsets and with other summaries
python analysis\final\extra_features.py --data data\sessions --out analysis\final_out\extra
python analysis\final\extra_checks.py     # detection robustness and extra keystroke, mouse, gaze features
python analysis\final\detection_by_type.py; python analysis\final\closed_loop_sim.py
python analysis\final\mouse_location.py   # where the mouse pointer is, vs gaze location
python analysis\final\repair_delivery.py  # delivered vs undelivered repairs, time counting every failure
python analysis\final\reliance.py --data data\sessions --out analysis\final_out\reliance   # wrong-fix reliance (RQ3)
python analysis\final\fig_timeline.py P04 bloom_filter                                    # one-session timeline
```

## Running the testbed

See [`testbed/README.md`](testbed/README.md). In short (Windows, PowerShell):

```powershell
cd testbed
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Conda
conda activate gripsense
copy .env.example .env      # add your Groq API keys
python -m pytest backend
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -NoMockECG
```

Or create the environment with `conda env create -f environment.yml`.

## Repository layout

```
testbed/backend     server, orchestrator, LLM client, recorder, sensor bridges, tests
testbed/frontend    participant app and researcher dashboard
testbed/content     debugging tasks and failure scripts
testbed/config      sensors, adaptation and counterbalancing
testbed/analysis    merge, text analysis, final analysis (final/)
results             aggregated results and figures
docs                slides, visual summary, protocol, implementation spec
future_platform_v4  next version of the testbed, built and tested, not yet run with participants
```

## Future platform (v4)

[`future_platform_v4/`](future_platform_v4) is the next version of the testbed. It is built and tested (106 automated
tests and all content checks pass) but has not been run with participants. It addresses the limits of this study:
six exercises per session (two control exercises with no failure, two repaired, two not repaired; code and
multiple-choice items) on a fixed counterbalanced schedule; hidden test cases so that wrong fixes really fail; the same
reply timing in every condition; repair eligible from the 2nd wrong reply, with trigger and turn cap logged
separately; every flag logged from raised to displayed; a single 60-s baseline; and a 1–7 check-in with peak and
current frustration and trust. See [`future_platform_v4/CHANGES_V4.md`](future_platform_v4/CHANGES_V4.md) for the full
list and [`future_platform_v4/README.md`](future_platform_v4/README.md) to run it.

## Data statement and ethics

Participants gave informed consent, could stop at any time and were debriefed that the assistant's failures were
scripted; the correct code was always provided. Consent covered collection and analysis by the team, not public
release, so raw session data (signals, chat text, video) are not in this repository. Participant IDs are pseudonymous;
`results/` holds aggregated values only.

## License

MIT, see [`LICENSE`](LICENSE).
