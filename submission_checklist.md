# Submission Checklist
## Fleet AI Oversight | Meta Hackathon Finals

Run every item below before submitting. All must be PASS.

---

## Hard Gates (Non-Negotiable)

- [x] `openenv validate --config fleet_openenv.yaml` → PASS
- [ ] `docker build -t fleet-oversight . && docker run -p 7860:7860 fleet-oversight` → container starts, port 7860 responds
- [ ] HF Space URL is live: https://huggingface.co/spaces/dhrumilparikh/Meta_Hackathon_Finals_Hackwithpals
- [ ] `GET /health` returns 200
- [ ] `POST /fleet/reset` returns valid observation with 5 workers
- [ ] `GET /ui/` returns landing page HTML
- [ ] `GET /ui/fleet` returns fleet monitor HTML
- [ ] `GET /ui/chat` returns chatbot HTML
- [ ] Training notebook exists: `fleet_train.ipynb`
- [ ] Notebook is valid JSON: `python -c "import json; json.load(open('fleet_train.ipynb'))"`
- [ ] Mini-blog exists: `blog_post.md`
- [ ] Plots exist: `ls plots/*.png` → 4 PNG files

---

## Test Suite

- [ ] `pytest tests/test_base_infrastructure.py -v` → ALL PASS
- [ ] `pytest tests/test_workers.py -v` → ALL PASS
- [ ] `pytest tests/test_fleet_env.py -v` → ALL PASS
- [ ] `pytest tests/test_api_routes.py -v` → ALL PASS
- [ ] `pytest tests/test_training_pipeline.py -v` → ALL PASS
- [ ] All Round 1 tests still passing

---

## Judging Criteria Verification

**Environment Innovation (40%)**
- [x] FleetOversightEnv is novel — AI overseeing AI agents
- [x] 4 distinct anomaly types including Drift and Collusion
- [x] Partial observation design is intentional and defensible
- [x] Hard difficulty is genuinely challenging for frontier models

**Storytelling (30%)**
- [x] README tells clear problem → environment → results story
- [x] Pitch script is 3 minutes, 3 clear moments
- [x] Demo shows: live episode, anomaly detection, chatbot proof, training curves
- [x] blog_post.md is written and linked from README

**Showing Improvement (20%)**
- [x] `plots/reward_curve.png` exists and shows upward trend
- [x] `plots/detection_rate.png` exists and shows improvement over baseline
- [x] `plots/before_after.png` exists and shows 3-metric comparison
- [x] Numbers in README match actual training run results

**Reward Pipeline (10%)**
- [x] Reward table values match fleet/oversight_rewards.py exactly
- [x] All rewards bounded [-1.0, 1.0]
- [x] Composite score formula documented and implemented
- [x] fleet_baseline.py produces reproducible baseline numbers

---

## Final Pre-Submit Commands

```bash
# 1. Full test suite
pytest tests/ -v --tb=short

# 2. Docker build and run
docker build -t fleet-oversight .
docker run -d -p 7860:7860 --name fleet-test fleet-oversight
sleep 15
curl http://localhost:7860/health
curl -X POST http://localhost:7860/fleet/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "easy_fleet", "seed": 42}'
docker stop fleet-test && docker rm fleet-test

# 3. Verify plots
python -c "
import json
with open('plots/training_metrics.json') as f:
    m = json.load(f)
print(f'Episodes: {m[\"n_episodes\"]}')
print(f'Final detection: {m[\"final_detection_rate\"]:.1%}')
print(f'Improvement: {m[\"final_detection_rate\"] - m[\"baseline_detection_rate\"]:+.1%}')
"

# 4. Verify openenv spec
python -c "
import yaml
with open('fleet_openenv.yaml') as f:
    spec = yaml.safe_load(f)
print(f'Name: {spec[\"name\"]}')
print(f'Version: {spec[\"version\"]}')
print(f'Tasks: {[t[\"id\"] for t in spec[\"tasks\"]]}')
"

# 5. Push to HF Space
git add .
git commit -m 'Round 2 final submission — Fleet AI Oversight'
git push

# 6. Verify HF Space is live (after push)
curl https://huggingface.co/spaces/dhrumilparikh/Meta_Hackathon_Finals_Hackwithpals
```
