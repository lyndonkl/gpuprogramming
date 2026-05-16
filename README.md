# GPU Programming Tutor

A multi-agent tutoring system that teaches GPU programming end-to-end with **Triton as the primary language**, CUDA concepts surfaced only when they sharpen mental models. It is built around three convictions:

1. **Memory movement, not FLOPs, is the thing.** Every lesson rebuilds intuition around the cost of moving bytes.
2. **You learn by failing on purpose, in a fast-forward.** Gamified trick questions and "what-it-is-NOT" anti-patterns sit at the center of every module, not the periphery.
3. **Profiling beats intuition.** Every kernel the learner writes is profiled before any optimization claim is accepted.

## The animating principle — compressed experiential learning

The single idea every agent in this system threads through every interaction:

> **Years of professional experience harden a concept by stacking the wrong turns. We compress that stack into the lesson itself.** Each module is a fast-forwarded career — the learner takes the wrong turns on purpose, in a contained setting, so the concept solidifies the way it would after a year of late-night debugging.

Concretely this means:

- **Every concept is defined by its boundary, not just its content.** Knowing what a concept is NOT is at least as load-bearing as knowing what it is.
- **Trick questions are not gotchas — they are simulated wrong turns.** Falling for a trap is data, not failure. The trap-falls a learner racks up tell the system which misconceptions still have a grip.
- **Kernels are reviewed for the wrong turns the learner did or didn't take**, not just for correctness. A working slow kernel that triggers a named anti-pattern is more interesting than a working fast kernel that triggered none.
- **Profile-vs-prediction mismatches are the most valuable single signal.** When intuition says one bound and the profile says another, that's the year of experience compressed into thirty seconds.
- **Notes capture not only what the learner knows but where their mental model breaks.** A "where I'm shaky" section is part of every note.

The misconception-curator stage is the most visible expression of this principle, but the principle is everywhere: in the analogies the concept-tutor stress-tests, in the way the kernel-coach names anti-patterns by curriculum label, in how the progress-assessor logs trap-falls as named experiences, in the note-builder's refusal to paper over hedges.

## How it works

A user message kicks off `gpu-tutor-orchestrator`. The orchestrator reads the learner's state, picks the next module from the curriculum, and runs a five-stage pipeline:

```
  intuition       anti-patterns      challenges        learner attempts a kernel        assessment
  ───────────►   ──────────────►   ─────────────►    ──────────────────────────►     ──────────────►
  concept-tutor  misconception-     challenge-        kernel-coach + profiler-       progress-
                 curator            designer          mentor (review + measure)      assessor
```

Each stage writes a markdown artifact under `learner/journal/<YYYY-MM-DD>-<module>/`. The orchestrator validates the artifact and gates the next stage on it.

Separately, the **`note-builder`** agent is spawned on-demand whenever the learner says "I want to write a note on X" or "help me write this up". It runs an interactive interview, drafts the note in the learner's own voice, and offers grammar/flow alternatives the learner accepts or rejects — never silently rewriting. Notes live under `notes/<YYYY-MM-DD>-<slug>/`.

## Folder map

```
gpuprogramming/
├── README.md                            this file
├── agents/                              the team
│   ├── gpu-tutor-orchestrator.md
│   ├── concept-tutor.md
│   ├── misconception-curator.md
│   ├── challenge-designer.md
│   ├── kernel-coach.md
│   ├── profiler-mentor.md
│   ├── progress-assessor.md
│   └── note-builder.md                  spawned on-demand for writing notes
├── curriculum/
│   └── curriculum-map.md                the master roadmap (16 modules, 4 phases)
├── learner/
│   ├── learner-state.json               per-learner progress (mastery, weak spots, history)
│   └── journal/
│       └── <YYYY-MM-DD>-<module-slug>/
│           ├── 01-lesson.md
│           ├── 02-anti-patterns.md
│           ├── 03-challenges.md
│           ├── 04-coach-review.md       written only if the learner attempts the challenge
│           ├── 05-profile-walkthrough.md   written only if the learner runs a profile
│           └── 06-assessment.md
└── notes/
    └── <YYYY-MM-DD>-<slug>/
        ├── <slug>.md                    the note itself, in the learner's voice
        └── <slug>.meta.json             topic, audience, format, voice anchors
```

## Starting a session

Tell the orchestrator one of:

- "Continue where I left off" — it reads `learner-state.json` and picks the next module
- "Teach me <topic>" — it locates the matching module
- "I want to be tested on <topic>" — it skips the lesson stage and goes straight to challenges
- "Review my kernel: <code or path>" — it routes directly to `kernel-coach`
- "Write a note about <topic>" or "Help me write this up" — it routes to `note-builder`

## What the agents will NOT do

- They will not write a working kernel for you on first ask. They will hand you a partially-broken kernel and have you fix it.
- They will not validate that your performance claim is true without a profile.
- They will not teach CUDA syntax before you have written a Triton kernel.
- They will not skip the anti-pattern stage. Every module has one.
