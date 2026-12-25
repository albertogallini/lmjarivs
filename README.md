# Jarvis Code

A local, LM Studio-powered AI coding agent built as a squad of specialized
subagents instead of one monolithic loop. Each stage does one job, hands off
grounded evidence (not just a claim) to the next, and feedback escalates
backward through exactly the right amount of the pipeline when something
doesn't check out — never a flat retry of the whole task, and never silent
self-certification.

```
jarvis-code "add input validation to the signup form"
```

## Why a squad, not one agent

A single coding agent that writes code, decides it's done, and reports
success has no adversary — it can talk itself into "done" without the result
actually being right. Jarvis splits that into roles with different jobs and
different incentives:

- **Research** is separated from **design**, so a plan is grounded in real
  findings instead of the model's own guesses.
- **"What does done mean"** is decided *before* any code is written, so the
  builder and the reviewer are judging against the same fixed bar instead of
  each inventing their own.
- **Building** is separated from **reviewing**, and the reviewer is
  adversarial by design — it re-derives evidence from the real filesystem and
  real command output, not from the builder's own narration.
- **Final sign-off** is separate again, standing in for an actual end user
  looking at the actual result.

## The pipeline

```
Mark1-Gatherer → FRIDAY-Spec → Mark2-Architect → BleedingEdge-Coder ⇄ Hulkbuster-Tester → Rescue-User
                                      │                                                        │
                                      ▼                                                        │
                                Mark42-Artist                                                  │
                              (situational, see below)                                         │
                                                                                                 │
        ◄──────────────────────── feedback escalates backward on repeated failure ◄─────────────┘
```

| Stage | Role | Does |
|---|---|---|
| 1 | **Mark1-Gatherer** | Researches the task (web/GitHub search) before anything is designed, so downstream stages work from real findings, not assumptions. |
| 2 | **FRIDAY-Spec** | Turns the task + findings into a short, falsifiable Definition of Done — *before* a plan or any code exists — so the builder and reviewer share one fixed bar. |
| 3 | **Mark2-Architect** | Turns the task + findings + Definition of Done + the real codebase into a small, ordered implementation plan, grounded against files it actually read (read-only tools, no edits). Also decides, per step, whether that step is code at all — see [Generated game art](#generated-game-art) below. |
| 4 | **BleedingEdge-Coder** | Executes the plan **one step at a time** — a small local model chokes on a whole multi-part plan at once, so it only ever sees one concrete instruction plus the result of its own tool calls. |
| 5 | **Hulkbuster-Tester** | Adversarial QA. Never trusts the coder's own narration — hashes real file diffs, actually runs the program (or its test suite), and when it has vision, looks at a real captured screenshot before ruling. |
| 6 | **Rescue-User** | Final human sign-off against the Definition of Done (or a headless AI stand-in in a scripted/CI run — capped to one round of pushback, since there's no human legitimately available to keep rejecting things). |

Feedback flows backward **one hop at a time**: Tester's pushback goes to the
Coder first; only after repeated failure on the *same* step does it escalate
to the Architect for a full redesign; only after repeated redesign failure
does it escalate further back to the Gatherer for fresh research (which also
re-triggers FRIDAY-Spec, since new findings may change what "done" even
means). The Definition of Done itself stays fixed across ordinary redesigns —
it's the contract redesigns work *within*, not something that moves every
time a plan is retried.

There is one externally meaningful budget: `--max-cycles` (default 10) is the
total coder-attempt + tester-review cycles across every escalation level, in
one run, before Jarvis gives up **honestly** — reporting the real last
attempt, never a fabricated success — and, interactively, giving a human one
final look (including actually launching the program) before admitting the
result isn't good enough and asking how many more cycles to try.

## Generated game art

One further role exists but is **not** part of the fixed pipeline above — it
runs only when a step actually calls for it:

- **Mark42-Artist** — generates an image (sprite, background, texture) from a
  text brief.

Mark2-Architect decides this itself, per step, while designing the plan —
inferred from the Definition of Done's own "Visual assets:" line (added
whenever the task has distinct, named visual entities a player/viewer needs
to tell apart) or the task directly. A step that needs a real asset is marked
`STEP n: [GENERATE-IMAGE: brief]` instead of a code instruction, and
`cli.squad` routes it to Mark42-Artist instead of the Coder. A later code
step that *loads* that asset stays a normal code step.

Mark42-Artist talks to an externally-managed [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
`sd-server` process — llama.cpp's own sibling project for GGUF-quantized
diffusion models (LM Studio has no support for these at all; a diffusion
denoiser is an architecturally different kind of model from an
autoregressive chat LLM). Since these models have no concept of alpha
transparency, every generated image is produced on a solid, known chroma-key
background color and then composited to real per-pixel alpha afterward —
the same green-screen technique film/games have used for decades.

## Model configuration

Every role above can run on its own model. By default the whole squad shares
one model (zero swap overhead); `--model-config` gives individual roles their
own:

```json
{
  "spec": {"model": "qwen/qwen3.5-9b"},
  "architect": {"model": "qwen/qwen3.5-9b"},
  "coder": {"model": "qwen/qwen3-coder-30b"},
  "tester": {"model": "google/gemma-4-e4b"},
  "user": {"model": "qwen/qwen3.5-9b"},
  "artist": {
    "model": "flux1-schnell-q4_0",
    "base_url": "http://127.0.0.1:8090",
    "start_command": [
      "/path/to/stable-diffusion.cpp/build/bin/sd-server",
      "--diffusion-model", "/path/to/flux1-schnell-Q4_0.gguf",
      "--vae", "/path/to/ae-f16.gguf",
      "--clip_l", "/path/to/clip_l-f16.gguf",
      "--t5xxl", "/path/to/t5xxl-Q5_0.gguf",
      "--listen-ip", "127.0.0.1", "--listen-port", "8090"
    ],
    "health_check_url": "http://127.0.0.1:8090/sdcpp/v1/capabilities"
  },
  }
}
```

**Only one model is ever resident at once.** Every role-to-role transition
that actually changes which model is needed does a full unload-then-load
first — running two local models side by side is exactly what blows out a
memory-constrained machine. A role can also point at a model LM Studio
doesn't manage at all: give it `base_url` (+ `start_command` to let Jarvis
own that process's full lifecycle — spawn, health-check, and tear down before
any other role's model loads) for a raw `llama-server`/`sd-server` process
started with flags `lms load` doesn't expose. `download_url` lets Jarvis
fetch a missing `.gguf` (resumable) before first use instead of failing.

See `jarvis-code --help` for the full flag reference, including the
`--coder-model`/`--coder-model-context`/`--coder-base-url` shortcuts for the
single most common override (a separate, code-focused model just for
BleedingEdge-Coder).

## Tools available to the agent

`read_file`, `write_file`, `edit_file`, `run_command`, `search_codebase`,
`list_files`, `search_web`, `search_github`, `view_image` — standard
OpenAI-style function calling against LM Studio's local
`/v1/chat/completions` endpoint.

## Install & run

```bash
pip install -e .
jarvis-code                          # interactive REPL
jarvis-code "add unit tests"         # one-shot task
jarvis-code --model-config config.json --max-cycles 20 "build a game"
```

Requires [LM Studio](https://lmstudio.ai) running locally with at least one
model loaded (or loadable via `lms load`). That's everything the core squad
(research → spec → design → code → test → sign-off) needs — Mark42-Artist
and the `sd-server` it depends on (below) is entirely optional and is only
ever touched by a task that actually asks for generated art.

### Optional: image generation (Mark42-Artist)

This role talks to [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s
`sd-server` — llama.cpp's own sibling project, for GGUF-quantized diffusion
models (LM Studio has no support for these). It is a separate binary jarvis
does **not** fetch or build for you — clone and build it yourself:

```bash
git clone https://github.com/leejet/stable-diffusion.cpp --recursive
cd stable-diffusion.cpp && cmake -B build && cmake --build build --config Release
```

Then add an `"artist"` entry to your `--model-config` pointing at the
resulting `build/bin/sd-server` and a diffusion `.gguf` model — see the
worked example in [Generated game art](#generated-game-art) above. Skip this
entirely if you don't need generated art: jarvis never looks for `sd-server`
unless a task actually requires it, and reports a clear, actionable message
(not a crash) if one does and no `"artist"` entry is configured.

### Optional: browser play-verification (HTML/Canvas/SVG projects)

Hulkbuster-Tester/Rescue-User can actually PLAY a browser-based deliverable
(click/hover through it, not just load it) the same way they already play a
pygame-based one — via a real headless Chromium instead of a real pygame
window. Requires [Playwright](https://playwright.dev/python/)'s browser
binary, which `pip install -e .` alone does not fetch:

```bash
playwright install chromium
```

Skip this if you don't need it: every browser-play check fails soft (no
screenshots, no play evidence, never a crash) when Chromium isn't installed —
Hulkbuster-Tester just falls back to code review alone, the same as before
this capability existed.

## Development

```bash
pip install -e .
pip install pytest
pytest tests/ -q --ignore=tests/test_llm_coding_challenges.py \
                  --ignore=tests/test_llm_coding_challenges_2.py \
                  --ignore=tests/test_refactoring_challenges.py \
                  --ignore=tests/test_github_search_via_llm.py
```

The excluded suites call a live LM Studio model and are marked
`integration` — skip them for a fast, fully offline run.
