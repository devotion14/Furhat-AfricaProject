# Hearing, perception and presentation fixes (9 Dec 2026)

Robot: Furhat #2 at 192.168.1.110 (`config/nuru.json`). Every change below was tested on the robot
before it was committed. Mock tests: 65 passing (the earlier flaky test was fixed).

## What was measured, and what was changed

| Problem (measured on the robot) | Change |
|---|---|
| Speech sits only 7-15 dB over a spiky -52 dB noise floor; the rising floor cut quiet speakers off | `nuru/vad.py`: floor frozen during speech, levels smoothed, stuck-speech guard (30 s) |
| Mic is low-gain (voice peaks near -32 dBFS) | `nuru/llm.py normalize()`: audio boosted (max +30 dB) before Whisper |
| Furhat's built-in ASR returned "silence" on speech Whisper could read | Lab 1 question flow (`live --questions`) now listens with our own pipeline (`live.py _own_listen`); `listen_engine: "furhat"` in `config/live.json` restores the old behaviour |
| Robot could start a sentence over a person | `live.py _floor_clear()` before every spoken sentence; waits up to `discussion.yield_wait_s` (4 s), then stays silent. Seen working live. |
| No clothing/expression: vision model was MiniMax and there is no MiniMax key | `config/live.json -> vision` now Groq `qwen/qwen3.8-27b` (same key as speech). Prompt asks for exactly the N closest people |
| Voice IDs unstable (MFCC merges people; neural model weak on 1-3 s of faint speech) | Neural WeSpeaker voiceprints added (ONNX, downloaded once to `config/`), MFCC fallback kept. Attribution now rests on the **camera** (mouth movement): `mediapipe` installed, seats recalibrated for A, B |
| Phantom people ("Welcome, please join us" for nobody) | `camera_min_face_h` 0.11 ignores small background faces; camera-only people must stay 3 s |
| A whole answer silently skipped: `%` in the text makes `/say` return HTTP 500 | `robot.speakable()` turns `%`, `&`, `+`... into words and drops unspeakable symbols |
| Flaky test (~50% failures; real network model) | Test now disables the dialogue model |

## Verified on the robot
* Lab 1 question flow with 2 people: 4/4 answers heard, no repair prompts.
* Study flow, C3, 2 people, 5 min: no phantom people, no failed robot calls, "Hello to you in the black top" / "black jacket"
  (expression + clothing), speech linked to a face by the camera, robot yielded when someone spoke.

## Known limits (do not oversell these in the presentation)
* **Voiceprints alone cannot tell two people apart** from the robot's mic (same person 0.25 vs different 0.19 cosine
  on 1-3 s clips). Who-spoke comes from the camera; if the camera cannot see a mouth, a voice is only "known voice".
* **No barge-in**: the robot's own voice is ~15 dB louder than a person in the mic, so interrupting the robot mid-sentence
  cannot be detected reliably. It only checks the floor between sentences.
* **Groq vision limit**: `qwen/qwen3.8-27b` allows about 3 camera snapshots per minute on this account (7000 input
  tokens/min). One snapshot per session is fine; repeated test runs back to back can hit HTTP 429 (the robot then falls back to
  colour-only analysis).
* **Seat calibration** in `config/avsd.json` is for 2 people (A, B). For 3+ people recalibrate first:
  `python -m nuru.avsd calibrate --furhat 192.168.1.110 --seats A B C`
* Whisper sometimes hears Swahili in accented English (garbled text). The turn still counts for speaking time.
* The robot's cloud voice can get stuck after a malformed speech request; `curl -X POST http://192.168.1.110:54321/furhat/say/stop` frees it.

## Study safety
All of the above is perception and safety, applied identically in C1, C2 and C3. No condition behaviour was changed.
