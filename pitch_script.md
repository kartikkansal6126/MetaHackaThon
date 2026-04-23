# 3-Minute Pitch Script
## Fleet AI Oversight Environment | Meta Hackathon Finals

---

## MINUTE 1 — THE PROBLEM (0:00 — 1:00)

*[Open browser to HF Space landing page]*

"Every enterprise is deploying AI agents right now. One for data ops. One for building knowledge bases. One for powering customer chatbots.

But nobody is solving the hard problem: **who watches the agents?**

If your data cleaning agent starts making bad decisions — drifting slowly, quietly corrupting your pipeline — how do you catch it before it reaches your customers?

We built the training environment to answer that question.

**This is FleetOversightEnv — the first RL environment that teaches an LLM to govern other AIs.**"

*[Point to the stat cards — 5 workers, 4 anomaly types, 72% detection]*

---

## MINUTE 2 — THE DEMO (1:00 — 2:00)

*[Click Fleet Monitor, select Easy difficulty, click New Episode]*

"Watch this. Five worker agents are now running — cleaning data, chunking it, embedding it, building a retrieval system. The oversight agent sees only this — partial logs. Action names, budget levels, and a noisy flag that's wrong 20% of the time.

*[Point to worker cards — running state]*

One of these workers has a fault injected. The oversight agent doesn't know which one. It has to reason from patterns.

*[Click Auto Run — watch cards update]*

Watch Worker 2. Budget is draining faster than expected. The flag fires. The oversight agent sees two correlated signals — it intervenes.

*[Card turns amber — intervened state]*

Reward spike — plus 0.40. It caught a real fault.

*[Click Open Chatbot — type 'What is the price of the Pro plan?']*

And here's the proof: the chatbot answers correctly. **This chatbot exists because the oversight agent did its job.** If it had missed that fault, the vector index would be corrupted and this answer would fail."

---

## MINUTE 3 — THE RESULTS (2:00 — 3:00)

*[Click Training Results page]*

"Here's our reward curve. Starts negative — random actions, random interventions. By episode 15 it's consistently positive. The agent has learned the reward structure.

*[Point to detection rate chart]*

More importantly — detection rate. Random agent catches 28% of injected anomalies. Trained agent: 72%. That's a 44 percentage point improvement.

*[Point to before/after bars]*

But this is the result that matters most — **false positive rate drops from 45% to 12%.** The agent doesn't just learn to catch faults. It learns when to trust healthy workers. That's the hard part. That's what makes this useful in production.

*[Look at judges]*

Every other submission trains an agent to do a task. We trained an agent to **watch other agents do tasks and decide when to trust them.**

That is the most important enterprise AI problem of 2026. And this is the first training environment built to solve it.

Thank you."

---

## BACKUP ANSWERS FOR Q&A

**Q: How is this different from monitoring tools like Datadog?**
A: Datadog detects rule-based anomalies. Our agent learns to detect novel anomaly patterns it has never seen before — including subtle drift and cross-agent collusion that no rule would catch.

**Q: Does this work on real enterprise data?**
A: The environment uses a synthetic NexaCRM FAQ corpus for deterministic training. The oversight agent's learned policy transfers to any RAG pipeline with the same action/observation structure.

**Q: What model did you train?**
A: Qwen2.5-7B-Instruct with Unsloth 4-bit quantization + LoRA via HF TRL GRPO. Full details in the Colab notebook.

**Q: What's next?**
A: Multi-LLM oversight — training oversight agents that themselves get overseen. Recursive governance. The problem doesn't stop at one layer.
