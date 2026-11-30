# Study protocol (as run, 24-30 Nov 2026)

**Design.** Within subjects. Every participant meets both conditions: each scripted failure is either repaired or not,
in one of four counterbalanced orders (repair pattern F1 + F3 or F2 + F4 per task, task order swapped).

**Participants.** 16 (P01-P16). P01 ran an earlier build (14-min tasks, up to 4 wrong replies); P10 completed task 1
only. Four pilot sessions on the earlier platform are excluded.

**Session (about 22 min).** Informed consent; Gazepoint calibration; PPG band on the wrist of the non-dominant hand;
1-min rest (baseline, fixation); task 1 (10 min); 1-min pause; task 2 (10 min); debrief.

**Tasks.** Debugging a Bloom filter and a reservoir sampler in Python, 3 bugs and 3 tests each, in a browser editor with
an AI chat assistant.

**Scripted failures (4 per task).** F1 confidently wrong fix (test 1), F3 invented function (test 2), F4 second wrong fix
(test 3), F2 explanation loop (concept question). Wrong replies are generated live from a script so they answer the
participant's message.

**Conditions.** No repair: 3 wrong replies, then the correct code without acknowledgement. Repair: from the 2nd wrong
reply a trigger (complaint words, thumbs-down, researcher key, live sensor rule) arms the repair; the next reply admits
the mistake and gives the verified correct code.

**Measures.** After each failure: frustration and trust (1-5). Continuously: gaze and pupil (Gazepoint GP3, 60 Hz),
wrist PPG (MAXREFDES280, 100 Hz), keystroke categories, mouse, clicks, chat, code snapshots, test runs.

**Ethics.** Informed consent, free to stop at any time, at most a few wrong replies per failure, correct code always
given, full debrief about the scripted failures, pseudonymous IDs, data kept by the team.

**Changes after the pilot.** EEG and ECG strap unavailable, so wrist PPG; tasks 14 to 10 min and practice task dropped;
3 to 4 failures per task; shorter 2-question check-in; wrong replies made to fit the participant's question; clocks
aligned from file timestamps instead of tap markers.
