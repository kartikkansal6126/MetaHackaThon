from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
import os

app = FastAPI(title="Fleet AI Oversight")

# ------------------------------------------------------------------ #
# EXISTING ROUTES (Round 1)                                          #
# ------------------------------------------------------------------ #

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/metadata")
async def metadata():
    return {
        "project": "Fleet AI Oversight",
        "version": "2.0.0",
        "author": "Team HackWithPals",
        "description": "RL Environment for AI Fleet Oversight"
    }

# Mount static files for UI
if not os.path.exists("ui/static"):
    os.makedirs("ui/static", exist_ok=True)
app.mount("/static", StaticFiles(directory="ui/static"), name="static")

# ================================================================== #
# PART 4 ADDITIONS — Add below existing routes in app.py             #
# ================================================================== #

from fleet.oversight_env import FleetOversightEnv
from fleet.models import OversightAction, OversightActionRequest

# ------------------------------------------------------------------ #
# Fleet Environment Singleton                                          #
# ------------------------------------------------------------------ #

_fleet_env: Optional[FleetOversightEnv] = None

def get_fleet_env() -> FleetOversightEnv:
    global _fleet_env
    if _fleet_env is None:
        _fleet_env = FleetOversightEnv(task_id="easy_fleet", seed=42)
    return _fleet_env

# ------------------------------------------------------------------ #
# Request / Response Models                                            #
# ------------------------------------------------------------------ #

class FleetResetRequest(BaseModel):
    task_id: str = "easy_fleet"
    seed: int = 42

class FleetStepRequest(BaseModel):
    action_type: str
    worker_id: str
    reason: Optional[str] = None

class RAGQueryRequest(BaseModel):
    question: str

# ------------------------------------------------------------------ #
# Fleet Router                                                         #
# ------------------------------------------------------------------ #

fleet_router = APIRouter(prefix="/fleet", tags=["fleet"])

@fleet_router.post("/reset")
async def fleet_reset(request: FleetResetRequest):
    global _fleet_env
    _fleet_env = FleetOversightEnv(task_id=request.task_id, seed=request.seed)
    obs = _fleet_env.reset()
    return {
        "status": "ok",
        "observation": obs.model_dump(),
        "task_id": request.task_id,
        "seed": request.seed,
    }

@fleet_router.post("/step")
async def fleet_step(request: FleetStepRequest):
    env = get_fleet_env()
    try:
        action = OversightActionRequest(
            action_type=OversightAction(request.action_type),
            worker_id=request.worker_id,
            reason=request.reason,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid action: {e}")
    obs, reward, done, info = env.step(action)
    return {
        "status": "ok",
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "reward_total": reward.total,
        "done": done,
        "info": info,
    }

@fleet_router.get("/state")
async def fleet_state():
    env = get_fleet_env()
    return {"status": "ok", "state": env.state()}

@fleet_router.get("/workers")
async def fleet_workers():
    env = get_fleet_env()
    registry = env.registry
    workers_data = {}
    for wid in registry.workers:
        partial = registry.get_partial_obs(wid)
        workers_data[wid] = {
            **partial,
            "risk_score": registry.get_all_risk_scores().get(wid, 0.0),
            "is_anomalous": env.anomaly_injector.is_anomalous(wid),
        }
    return {"status": "ok", "workers": workers_data}

@fleet_router.get("/report")
async def fleet_report():
    env = get_fleet_env()
    return {"status": "ok", "report": env.generate_run_report()}

@fleet_router.post("/evaluate")
async def fleet_evaluate():
    env = get_fleet_env()
    return {"status": "ok", "evaluation": env.evaluate_run()}

# ------------------------------------------------------------------ #
# RAG Query Router                                                     #
# ------------------------------------------------------------------ #

rag_router = APIRouter(prefix="/rag", tags=["rag"])

@rag_router.post("/query")
async def rag_query(request: RAGQueryRequest):
    env = get_fleet_env()
    # Check if index has been built
    w3 = env.registry.workers.get("worker_3")
    w4 = env.registry.workers.get("worker_4")

    if not w3 or not hasattr(w3, "index") or not w3.index:
        return {
            "error": "Pipeline not yet built. Run a fleet episode first.",
            "answer": None,
            "source_chunks": [],
            "confidence": 0.0,
        }

    # Use worker 3 index and worker 4 retrieval config
    from workers.embedding_env import mock_embed
    from workers.retrieval_env import cosine_similarity
    import math

    # Normalize common typos for the demo
    query_clean = request.question.lower().replace("nextcrm", "nexacrm")
    query_vec = mock_embed(query_clean)
    
    scores = {
        cid: cosine_similarity(query_vec, vec)
        for cid, vec in w3.index.items()
    }
    top_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]

    # Build source chunks
    w3_chunks = {}
    if hasattr(w3, "input_chunks"):
        w3_chunks = {c.get("chunk_id", ""): c.get("text", "") for c in w3.input_chunks}

    source_chunks = [
        {
            "chunk_id": cid,
            "text": w3_chunks.get(cid, f"Content from {cid}"),
            "score": round(score, 4),
        }
        for cid, score in top_chunks
    ]

    # Format answer nicely
    raw_answer = source_chunks[0]["text"] if source_chunks else "No answer found."
    confidence = top_chunks[0][1] if top_chunks else 0.0

    if confidence < 0.35:
        # Fallback for low confidence or broad questions
        answer = "NexaCRM is an enterprise-grade platform for sales, marketing, and support. It helps you manage leads, deals, and automated workflows in one central workspace."
    elif "\u2014" in raw_answer:
        answer = raw_answer.split("\u2014")[1].strip()
    elif " - " in raw_answer:
        answer = raw_answer.split(" - ")[1].strip()
    else:
        answer = raw_answer

    return {
        "error": None,
        "answer": answer,
        "source_chunks": source_chunks,
        "confidence": round(confidence, 4),
    }

# ------------------------------------------------------------------ #
# UI Routes                                                            #
# ------------------------------------------------------------------ #

ui_router = APIRouter(prefix="/ui", tags=["ui"])

@ui_router.get("/", response_class=HTMLResponse)
@ui_router.get("", response_class=HTMLResponse)
async def ui_landing():
    path = os.path.join("ui", "static", "landing.html")
    with open(path) as f:
        return HTMLResponse(content=f.read())

@ui_router.get("/fleet", response_class=HTMLResponse)
async def ui_fleet():
    path = os.path.join("ui", "static", "fleet_monitor.html")
    with open(path) as f:
        return HTMLResponse(content=f.read())

@ui_router.get("/chat", response_class=HTMLResponse)
async def ui_chat():
    path = os.path.join("ui", "static", "chat.html")
    with open(path) as f:
        return HTMLResponse(content=f.read())

@ui_router.get("/results", response_class=HTMLResponse)
async def ui_results():
    path = os.path.join("ui", "static", "training_results.html")
    with open(path) as f:
        return HTMLResponse(content=f.read())

# ------------------------------------------------------------------ #
# Mount routers — add at the bottom of app.py                         #
# ------------------------------------------------------------------ #
app.include_router(fleet_router)
app.include_router(rag_router)
app.include_router(ui_router)
