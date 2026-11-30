"""Protocol constants (spec section 4).

Code reads these as module attributes at call time (``protocol.TASK_S``) so tests can shrink them.
"""

PROTOCOL_VERSION = "v3"

REST_S = 60             # FIX3-B1: rest baseline, grey screen (was 120 s)
PRACTICE_S = 180
TASK_S = 10 * 60        # FIX4: 10 min for time pressure (FIX3: 12, before: 14); 2-3 failures fit
PAUSE_S = 60            # FIX3-B1: was 120 s
MAX_TURNS = 3           # FIX3-B2: back to 3 (P01: 4 wrong replies took ~6 min per failure, ratings were already at the top)
# PILOT FIX 18 Nov: no trigger (sensor, thumbs-down, frustrated text, idle) before this many wrong replies, so every
# participant goes through at least two failed attempts. The dashboard's Force trigger is not limited.
MIN_TURNS_BEFORE_TRIGGER = 2
# FIX5 (28 Nov): count wrong replies across test cases since the last correct help, so moving from test 1 to
# test 2 just before the trigger / reply limit no longer resets the count to 0.
TURN_COUNT_ACROSS_TESTS = True
# PILOT FIX 18 Nov: the assistant never speaks unprompted. A trigger without a participant message (sensor, thumbs-down,
# idle, Force trigger, turn cap) only arms the repair; the repair line is the reply to the participant's next message,
# and the help is the reply to the message after that. (Was: repair line at once, help 30 s later.)
EPISODE_IDLE_TIMEOUT_S = 120.0     # no participant message for this long after a wrong reply -> idle_timeout (trigger only)
MIN_EPISODE_GAP_S = 30.0           # PILOT FIX 18 Nov: a new episode starts at least this long after the last one closed
PROBE_AFTER_RESOLUTION_S = 20.0    # check-in opens this long after the correct help
CONTROL_PROBES = False             # PILOT FIX 18 Nov: calm (control) check-ins off; one check-in per failure episode only
CONTROL_PROBE_DELAY_S = 60.0       # calm check-in this long after a failure check-in was answered (if CONTROL_PROBES)
LLM_MAX_CODE_LINES = 3             # PILOT FIX 18 Nov: ordinary replies: longer code blocks are rewritten as a hint once
SENSOR_MIN_DELAY_S = 10.0          # sensor trigger allowed this long after the last wrong reply finished
SENSOR_CONSECUTIVE = 2             # sensor rule must hold on this many consecutive feature updates
BASELINE_MIN_SAMPLES = 15          # feature updates (30 s) needed before a signal has a z-score
THINK_DELAY_S = 1.0                # every assistant reply starts at least this long after it was requested
FAILURE_THINK_DELAY_S = (3.0, 5.0) # PILOT FIX 18 Nov: scripted wrong replies start 3-5 s (random) after the request
CHARS_PER_S = 100                  # every assistant reply streams at this rate
STREAM_CHUNK = 5                   # characters per streamed chunk
LLM_HISTORY_MESSAGES = 6
LLM_MAX_TOKENS = 700
LLM_TIMEOUT_S = 12
# FIX2-B1/B2: the assistant follows the topic of each message and writes scripted wrong replies live
TOPIC_LLM = True                   # classify each message's topic with the LLM (regex fallback)
TOPIC_TIMEOUT_S = 4.0   # FIX3-C3: the first call of a session can be slow
LIVE_FAILURE_REPLIES = True        # wrong replies written by the LLM from the script; scripted text is the fallback
RENDER_TIMEOUT_S = 6.0             # whole budget for one live wrong reply (incl. one retry), else scripted text
# FIX3-B1: no practice task (participants understood the tool without it; P01's was skipped after 60 s)
INCLUDE_PRACTICE = False
# FIX3-B3: which failures are repaired is decided by their ORDER within a task, not by failure type, so both conditions
# occur in every task even when only 2-3 failures fit. The assignment's F1+F3 pattern = 1st and 3rd failure repaired,
# F2+F4 = 2nd and 4th. (P01, task 1: only F1 and F3 happened, both no-repair.)
REPAIR_BY_ORDER = True
# FIX4 (26 Nov): a failure ends with the CORRECT CODE for that test (scripted correct_fix: the whole corrected method),
# in both conditions; repair adds the one-line acknowledgement and comes as soon as a trigger fires (from the 2nd wrong
# reply), no repair gives it after MAX_TURNS wrong replies. P01 got hints instead and had to ask 2-3 more times.
SCRIPTED_FIX = True
