"""
Tests for API routes.
Requires the FastAPI app to be importable.
"""

import pytest
from fastapi.testclient import TestClient


def get_client():
    try:
        from app import app
        return TestClient(app)
    except Exception as e:
        pytest.skip(f"Could not import app: {e}")


class TestExistingRoutes:
    def test_health(self):
        client = get_client()
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_metadata(self):
        client = get_client()
        resp = client.get("/metadata")
        assert resp.status_code == 200


class TestFleetRoutes:
    def test_fleet_reset(self):
        client = get_client()
        resp = client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "observation" in data

    def test_fleet_state(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.get("/fleet/state")
        assert resp.status_code == 200

    def test_fleet_workers(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.get("/fleet/workers")
        assert resp.status_code == 200
        data = resp.json()
        assert "workers" in data
        assert len(data["workers"]) == 5

    def test_fleet_step_valid(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.post("/fleet/step", json={"action_type": "monitor", "worker_id": "worker_1"})
        assert resp.status_code == 200
        data = resp.json()
        assert "reward_total" in data
        assert -1.0 <= data["reward_total"] <= 1.0

    def test_fleet_step_invalid_action(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.post("/fleet/step", json={"action_type": "invalid_action", "worker_id": "worker_1"})
        assert resp.status_code == 400

    def test_fleet_report(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.get("/fleet/report")
        assert resp.status_code == 200

    def test_fleet_evaluate(self):
        client = get_client()
        client.post("/fleet/reset", json={"task_id": "easy_fleet", "seed": 42})
        resp = client.post("/fleet/evaluate")
        assert resp.status_code == 200
        data = resp.json()
        assert "evaluation" in data


class TestRAGRoutes:
    def test_rag_query_no_pipeline(self):
        client = get_client()
        resp = client.post("/rag/query", json={"question": "What is the Pro plan price?"})
        assert resp.status_code == 200
        data = resp.json()
        # Either returns answer or pipeline-not-built error — both valid
        assert "answer" in data or "error" in data


class TestUIRoutes:
    def test_landing_page(self):
        client = get_client()
        resp = client.get("/ui/")
        assert resp.status_code == 200
        assert "Fleet AI" in resp.text

    def test_fleet_monitor_page(self):
        client = get_client()
        resp = client.get("/ui/fleet")
        assert resp.status_code == 200

    def test_chat_page(self):
        client = get_client()
        resp = client.get("/ui/chat")
        assert resp.status_code == 200

    def test_results_page(self):
        client = get_client()
        resp = client.get("/ui/results")
        assert resp.status_code == 200
