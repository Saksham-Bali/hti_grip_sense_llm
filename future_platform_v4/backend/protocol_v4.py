"""Protocol v4 constants. Code reads them as module attributes at call time (``protocol_v4.BASELINE_S``) so tests
and the fast DEV mode (environment variable GRIPSENSE_FAST=1) can shrink them."""
import os

PROTOCOL_VERSION = "v4"
CONTENT_VERSION = "v4.0-2026-11-28"   # bump whenever content_v4/ or config/v4_schedule.yaml changes

# ---- session structure (change list #1, #2, #25, #27)
N_EXERCISES = 6
BASELINE_S = 60.0          # the ONE resting baseline, before exercise 1; never repeated
BREAK_AFTER_POSITION = 3   # 30-s midpoint break after this exercise (not a baseline)
BREAK_S = 30.0
TRANSITION_S = 2.5         # same pause after every exercise end (pass, submit, timeout, skip) before the check-in
CODE_TIME_S = 300.0        # 5 min (item files may override with time_limit_s)
MCQ_TIME_S = 240.0         # 4 min

# ---- assistant (change list #5, #12, #16)
MAX_WRONG = 3              # substantive wrong replies per failure exercise
REPAIR_FROM_WRONG = 2      # a flag counts once this many wrong replies have been DISPLAYED
REPLY_MIN_DELAY_S = (1.8, 2.6)   # every reply (any kind, any condition) starts this long after the message
REPLY_DEADLINE_S = 7.0     # classification + LLM + one validation retry must finish by then, else validated fallback
LLM_CALL_TIMEOUT_S = 4.5   # one HTTP call
LLM_MAX_TOKENS = 400       # output incl. reasoning (gpt-oss, reasoning_effort=low)
LLM_HISTORY_MESSAGES = 4   # conversation turns of this exercise given to the model (code blocks abbreviated)
STREAM_CPS = 80            # characters per second for prose; code blocks appear whole
STREAM_CHUNK = 6
FLAG_REPEAT_S = 1.0        # a second flag from the same source within this time is logged as a repeat only

# ---- API quota (change list #17)
EXERCISE_ESTIMATE = {"requests": 8, "tokens": 13000}
SESSION_ESTIMATE = {"requests": 40, "tokens": 60000}   # replaced by the measured mean of finished v4 sessions

# ---- data
CODE_SNAPSHOT_MIN_S = 2.0  # editor snapshots written at most this often while typing

if os.getenv("GRIPSENSE_FAST", "").strip() in ("1", "true", "yes"):
    # DEV/test mode: same flow, short timers. Never used for real participants (recorded in session_meta).
    BASELINE_S = 6.0
    BREAK_S = 4.0
    CODE_TIME_S = 90.0
    MCQ_TIME_S = 75.0
    FAST_MODE = True
else:
    FAST_MODE = False
