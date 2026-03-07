"""Tests for the web dashboard."""

import json
import tempfile

import pytest

from polymarket_lmsr_bot.config import BotConfig
from polymarket_lmsr_bot.dashboard import create_app


@pytest.fixture
def client(tmp_path):
    config = BotConfig(dry_run=True, markets=["0xtest123"])
    app = create_app(config=config, db_path=str(tmp_path / "test.db"))
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestPages:
    def test_dashboard_page(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"Dashboard" in resp.data

    def test_trades_page(self, client):
        resp = client.get("/trades")
        assert resp.status_code == 200
        assert b"Trade History" in resp.data

    def test_reports_page(self, client):
        resp = client.get("/reports")
        assert resp.status_code == 200
        assert b"Performance Reports" in resp.data

    def test_settings_page(self, client):
        resp = client.get("/settings")
        assert resp.status_code == 200
        assert b"Bot Settings" in resp.data


class TestAPI:
    def test_status(self, client):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["is_running"] is False

    def test_trades_api(self, client):
        resp = client.get("/api/trades")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["total"] == 0
        assert data["trades"] == []

    def test_stats_api(self, client):
        resp = client.get("/api/stats")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["total_trades"] == 0

    def test_events_api(self, client):
        resp = client.get("/api/events")
        assert resp.status_code == 200

    def test_config_get(self, client):
        resp = client.get("/api/config")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["dry_run"] is True
        assert data["kelly_fraction"] == 0.25

    def test_config_update(self, client):
        resp = client.post(
            "/api/config",
            data=json.dumps({"kelly_fraction": 0.15, "bankroll_usdc": 500}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        # Verify update
        resp2 = client.get("/api/config")
        data = resp2.get_json()
        assert data["kelly_fraction"] == 0.15
        assert data["bankroll_usdc"] == 500

    def test_daily_reports_api(self, client):
        resp = client.get("/api/reports/daily")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "summaries" in data

    def test_stop_when_not_running(self, client):
        resp = client.post("/api/stop")
        assert resp.status_code == 400

    def test_start_bot(self, client):
        resp = client.post(
            "/api/start",
            data=json.dumps({"markets": ["0xtest"], "dry_run": True}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "started"

        # Stop it
        resp2 = client.post("/api/stop")
        assert resp2.status_code == 200
