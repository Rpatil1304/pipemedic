"""Unit tests for infrastructure & database pre-flight diagnostics."""

import psycopg

from src.db import health


def test_check_postgres_health_unreachable_port(monkeypatch):
    monkeypatch.setattr(health, "check_tcp_port", lambda *_args, **_kwargs: False)
    res = health.check_postgres_health("postgresql://postgres:pw@localhost:5432/pipemedic")
    assert res["ok"] is False
    assert res["category"] == "db_unreachable"
    assert any("docker-compose up -d" in s for s in res["fix_steps"])


def test_check_postgres_health_auth_failed(monkeypatch):
    monkeypatch.setattr(health, "check_tcp_port", lambda *_args, **_kwargs: True)

    def _fail_connect(*_args, **_kwargs):
        raise psycopg.OperationalError('password authentication failed for user "postgres"')

    monkeypatch.setattr(health.psycopg, "connect", _fail_connect)
    res = health.check_postgres_health("postgresql://postgres:bad@localhost:5432/pipemedic")
    assert res["ok"] is False
    assert res["category"] == "auth_failed"
    assert any("DATABASE_URL" in s for s in res["fix_steps"])


def test_check_postgres_health_missing_database(monkeypatch):
    monkeypatch.setattr(health, "check_tcp_port", lambda *_args, **_kwargs: True)

    def _fail_connect(*_args, **_kwargs):
        raise psycopg.OperationalError('FATAL:  database "missing_db" does not exist')

    monkeypatch.setattr(health.psycopg, "connect", _fail_connect)
    res = health.check_postgres_health("postgresql://postgres:pw@localhost:5432/missing_db")
    assert res["ok"] is False
    assert res["category"] == "database_missing"
    assert any("CREATE DATABASE missing_db" in s for s in res["fix_steps"])


def test_check_postgres_health_zero_tables_warning(monkeypatch):
    monkeypatch.setattr(health, "check_tcp_port", lambda *_args, **_kwargs: True)

    class _DummyCur:
        def __init__(self):
            self._vals = [(0,), ("off",), ("error",)]
            self._idx = -1

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute(self, _sql):
            self._idx += 1

        def fetchone(self):
            return self._vals[self._idx]

    class _DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def cursor(self):
            return _DummyCur()

    monkeypatch.setattr(health.psycopg, "connect", lambda *_a, **_kw: _DummyConn())
    res = health.check_postgres_health("postgresql://postgres:pw@localhost:5432/pipemedic")
    assert res["ok"] is True
    assert res["table_count"] == 0
    assert any("seed_db" in s for s in res["fix_steps"])
