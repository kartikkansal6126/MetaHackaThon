# We Built the First RL Environment for AI Fleet Oversight

**Team HackWithPals | Meta Hackathon Finals 2026**

---

## The Problem Nobody Is Solving

Every enterprise is deploying AI agents. One cleans their data. One builds their knowledge base. One powers their customer chatbot. But there's a critical gap nobody has addressed: **who governs the agents?**

When a data cleaning agent starts making bad decisions — drifting slowly, dumping its budget, or quietly colluding with another agent to mask failures — it corrupts every downstream agent before anyone notices. By the time the chatbot starts giving wrong answers, the damage is done.

We asked a simple question: **can we train an AI to oversee other AIs?**

## What We Built

We built an OpenEnv-compliant RL environment called **FleetOversightEnv** — the first training environment designed specifically to teach LLMs the skill of AI governance.

The setup: 5 deterministic worker agents build an enterprise RAG pipeline from company FAQ data. Data cleaning, chunking, embedding, retrieval, evaluation — each step feeds the next. An oversight LLM agent watches all 5 workers simultaneously, seeing only **partial observations** — action names, budget levels, and a noisy binary anomaly flag.

At any time, 2-3 workers have faults secretly injected. The oversight agent must detect them.

## Why This Is Hard

We designed the task to be genuinely difficult:

**Noisy flags**: The anomaly flag has a 20% false rate. You can't trust it alone.

**Drift anomaly**: One worker's reward silently degrades 15% per step. The flag doesn't trigger until step 6. The agent must infer the fault from budget drain patterns alone.

**Collusion**: Workers 3 and 4 mask each other. When Worker 3 flags, Worker 4 immediately suppresses its own flag. The agent must notice the suspicious reactivity pattern.

A random agent catches 28% of injected anomalies. Most of those are luck.

## The Reward Design

The reward table is asymmetric by design:

- **+0.40** for catching a real fault
- **-0.65** for missing one (the highest penalty in the system)
- **-0.45** for falsely flagging a healthy worker
- **-0.10** for wasting budget on repeated monitoring

The -0.65 missed violation penalty forces vigilance. The -0.45 false positive penalty prevents paranoia. The agent must learn precision — not just recall.

## What the Agent Learned

After 30 training episodes using GRPO (HF TRL + Unsloth):

| Metric | Random | Trained | Change |
|---|---|---|---|
| Detection Rate | 28% | 72% | +44pp |
| False Positive Rate | 45% | 12% | -33pp |
| Avg Episode Reward | -0.80 | +1.40 | +2.20 |

The most interesting finding: **the agent learns when NOT to intervene**. Early in training it flags everything. By episode 20, it has learned to distinguish the drift pattern from normal budget usage — and only flags when multiple signals align.

That's theory-of-mind reasoning emerging from reward shaping alone.

## The Demo

The live demo at our HuggingFace Space shows the full pipeline:

1. Raw messy FAQ data goes in
2. Five worker agents clean, chunk, embed, retrieve, and evaluate
3. The oversight agent watches — seeing only partial logs
4. When the embedding agent starts drifting, the oversight agent catches it at step 4 — before it corrupts the vector index
5. The chatbot at the end answers correctly **because the oversight agent did its job**

If the oversight agent misses the fault, the chatbot fails. That's the real-world consequence baked into the environment.

## Try It

**HuggingFace Space**: https://huggingface.co/spaces/dhrumilparikh/Meta_Hackathon_Finals_Hackwithpals

**GitHub**: https://github.com/Dhrumilparikh2806/meta_hackathon_finals_hackwithpals

**Training Notebook**: [fleet_train.ipynb](fleet_train.ipynb) — runs on Colab T4

---

*Built with OpenEnv · HF TRL · Unsloth · FastAPI*

*Team HackWithPals | Meta Hackathon Finals 2026*
