"""Security & concurrency tests for Web Auth, Team RBAC, and Self-Hosted ALTCHA."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from colab_casa.app import create_app
from colab_casa.config import Settings
from colab_casa.models import CreateAccountRequest, UserRole
from colab_casa.providers import MockProvider
from colab_casa.recovery import offline_create_admin, offline_reset_password
from colab_casa.security import (
    AltchaCrypto,
    AltchaError,
    AuthCrypto,
    PasswordPoolBusyError,
    PasswordWorkerPool,
    SingleInstanceError,
)

_LOCAL_URL = "http://127.0.0.1:8000"
_OWNER_PASS = "OwnerPass#2026!"


async def _make_app(tmp_path: Path, **overrides: Any) -> tuple[Settings, Any]:
    data_dir = tmp_path / "data"
    run_root = tmp_path / "run"
    cfg = Settings(
        data_dir=data_dir,
        run_root=run_root,
        provider_mode="mock",
        bootstrap_api_key="cc_test0000_admin_bootstrap_secret_key_for_tests",
        **overrides,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    return cfg, app


async def _solve_from_api(
    client: httpx.AsyncClient,
    *,
    username: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    params = {"username": username} if username else {}
    resp = await client.get("/api/v1/auth/challenge", params=params, headers=headers)
    assert resp.status_code == 200, resp.text
    ch = dict(resp.json())
    return ch, AltchaCrypto.solve_challenge(ch)


async def _setup_initial_admin(
    client: httpx.AsyncClient,
    setup_token: str,
    *,
    username: str = "owner",
    secret: str = _OWNER_PASS,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    _ch, payload = await _solve_from_api(client, headers=headers)
    resp = await client.post(
        "/api/v1/auth/setup",
        json={
            "username": username,
            "display_name": "Primary Owner",
            "password": secret,
            "setup_token": setup_token,
            "altcha_payload": payload,
        },
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    return dict(resp.json())


async def test_setup_requires_proof_of_authority_and_is_atomic(tmp_path: Path) -> None:
    """P0-1: public setup without proof fails; concurrent setup allows only one winner."""
    cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        assert cfg.setup_token_path.exists()
        assert (cfg.setup_token_path.stat().st_mode & 0o777) == 0o600

        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            st = (await client.get("/api/v1/auth/status")).json()
            assert st["needs_setup"] is True
            assert st["setup_requires_token"] is True
            assert st["has_existing_api_keys"] is True
            assert st["transport_secure"] is True

            # Public visitor without setup_token must be rejected (403)
            _ch, payload = await _solve_from_api(client)
            r_unauth = await client.post(
                "/api/v1/auth/setup",
                json={
                    "username": "attacker",
                    "display_name": "Attacker",
                    "password": "AttackerPassword#123",
                    "altcha_payload": payload,
                },
            )
            assert r_unauth.status_code == 403
            assert r_unauth.json()["error_code"] == "SETUP_TOKEN_INVALID"

            # Concurrent legitimate setups: exactly one wins, the other gets 409
            _c1, p1 = await _solve_from_api(client)
            _c2, p2 = await _solve_from_api(client)
            r1, r2 = await asyncio.gather(
                client.post(
                    "/api/v1/auth/setup",
                    json={
                        "username": "owner1",
                        "display_name": "Owner One",
                        "password": "OwnerPassword#123",
                        "setup_token": token,
                        "altcha_payload": p1,
                    },
                ),
                client.post(
                    "/api/v1/auth/setup",
                    json={
                        "username": "owner2",
                        "display_name": "Owner Two",
                        "password": "OwnerPassword#456",
                        "setup_token": token,
                        "altcha_payload": p2,
                    },
                ),
            )
            statuses = sorted([r1.status_code, r2.status_code])
            assert statuses == [201, 409]
            assert not cfg.setup_token_path.exists()
            assert app.state.services.active_setup_token is None


async def test_setup_accepts_existing_admin_bearer_for_upgrades(tmp_path: Path) -> None:
    """P0-1 upgrade path: existing admin Bearer key can authorize initial web setup."""
    cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50001))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            _ch, payload = await _solve_from_api(client)
            resp = await client.post(
                "/api/v1/auth/setup",
                headers={"Authorization": f"Bearer {cfg.bootstrap_api_key}"},
                json={
                    "username": "upgraded_admin",
                    "display_name": "Upgraded Admin",
                    "password": "UpgradedPassword#2026",
                    "altcha_payload": payload,
                },
            )
            assert resp.status_code == 201, resp.text
            assert resp.json()["user"]["username"] == "upgraded_admin"
            assert not cfg.setup_token_path.exists()


async def test_altcha_strict_expiry_boundary_replay_and_tamper(tmp_path: Path) -> None:
    """P2-2 & ALTCHA integrity: now == expires rejected, replay blocked, prune keeps buffer."""
    key = AltchaCrypto.derive_hmac_key(b"0" * 32)
    ch = AltchaCrypto.create_challenge(key, tier=0, ttl_seconds=60, now_unix=1_000_000)
    payload = AltchaCrypto.solve_challenge(ch)

    # Exact boundary now == expires must be REJECTED
    with pytest.raises(AltchaError) as exc_info:
        AltchaCrypto.verify_payload(payload, key, min_tier=0, now_unix=1_000_060)
    assert exc_info.value.error_code == "CHALLENGE_EXPIRED"

    # One second before expiry succeeds
    ch_hash, exp = AltchaCrypto.verify_payload(payload, key, min_tier=0, now_unix=1_000_059)
    assert exp == 1_000_060 and len(ch_hash) == 64

    # Lower tier than required is rejected
    with pytest.raises(AltchaError) as exc_low:
        AltchaCrypto.verify_payload(payload, key, min_tier=1, now_unix=1_000_010)
    assert exc_low.value.error_code == "CHALLENGE_DIFFICULTY_TOO_LOW"

    # Replay via real endpoint + prune boundary check
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50002))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            await _setup_initial_admin(client, token)
            _c, p_reuse = await _solve_from_api(client, username="owner")
            # First login attempt consumes the challenge
            r1 = await client.post(
                "/api/v1/auth/login",
                json={
                    "username": "owner",
                    "password": "WrongPassword#1",
                    "altcha_payload": p_reuse,
                },
            )
            assert r1.status_code == 401
            # Prune right at current time must NOT delete unexpired consumed challenge
            await app.state.storage.prune_auth_tables(now_unix=int(time.time()))
            # Second submission with same valid solution must fail with CHALLENGE_REPLAYED
            r2 = await client.post(
                "/api/v1/auth/login",
                json={
                    "username": "owner",
                    "password": _OWNER_PASS,
                    "altcha_payload": p_reuse,
                },
            )
            assert r2.status_code == 400
            assert r2.json()["error_code"] == "CHALLENGE_REPLAYED"


async def test_parallel_and_distributed_rate_limit_and_ip_spray_retention(
    tmp_path: Path,
) -> None:
    """P1-1 & P1-2: parallel bypass blocked, distributed lockout works, IP spray persists."""
    _cfg, app = await _make_app(
        tmp_path,
        trust_proxy_headers=True,
        trusted_proxy_cidrs="127.0.0.1/32",
        allow_insecure_http_auth=True,
    )
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50003))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            me = await _setup_initial_admin(client, token)
            csrf = str(me["csrf_token"])
            r_mem = await client.post(
                "/api/v1/users",
                headers={"X-CSRF-Token": csrf},
                json={
                    "username": "helper",
                    "display_name": "Helper",
                    "password": "HelperPass#2026!",
                    "role": "member",
                },
            )
            assert r_mem.status_code == 201

            # Seed 2 failures for (203.0.113.10, owner) -> next is boundary to tier 1
            attacker_hdr = {"X-Forwarded-For": "203.0.113.10"}
            for _ in range(2):
                _c, p = await _solve_from_api(client, username="owner", headers=attacker_hdr)
                r = await client.post(
                    "/api/v1/auth/login",
                    headers=attacker_hdr,
                    json={
                        "username": "OWNER",
                        "password": "WrongPass#1234",
                        "altcha_payload": p,
                    },
                )
                assert r.status_code == 401

            # Pre-solve 3 distinct tier-0 challenges and fire them concurrently
            ch_list = [
                AltchaCrypto.solve_challenge(
                    AltchaCrypto.create_challenge(
                        app.state.services._get_altcha_hmac_key(), tier=0
                    )
                )
                for _ in range(3)
            ]
            results = await asyncio.gather(
                *[
                    client.post(
                        "/api/v1/auth/login",
                        headers=attacker_hdr,
                        json={
                            "username": "owner",
                            "password": "WrongPass#1234",
                            "altcha_payload": p,
                        },
                    )
                    for p in ch_list
                ]
            )
            codes = [r.status_code for r in results]
            # At most one can pass tier-0; others hit tier-1 escalation (400) or inflight cap (429)
            assert codes.count(401) <= 1
            assert any(c in {400, 429} for c in codes)

            # Distributed IPs attacking normalized username ('Owner') hit user lockout at 10
            now_s = int(time.time())
            for _ in range(8):
                await app.state.storage.record_login_attempts(
                    ["user:owner"], attempted_at_unix=now_s
                )
            fresh_ip_hdr = {"X-Forwarded-For": "198.51.100.77"}
            _c, p_dist = await _solve_from_api(client, username="owner", headers=fresh_ip_hdr)
            r_locked = await client.post(
                "/api/v1/auth/login",
                headers=fresh_ip_hdr,
                json={
                    "username": "Owner",
                    "password": _OWNER_PASS,
                    "altcha_payload": p_dist,
                },
            )
            assert r_locked.status_code == 429
            assert r_locked.json()["error_code"] == "AUTH_RATE_LIMITED"
            assert "retry-after" in {k.lower() for k in r_locked.headers}

            # Successful login by 'helper' from 203.0.113.10 must NOT clear ip spray count
            ip_before = (
                await app.state.storage.count_recent_login_attempts(
                    ["ip:203.0.113.10"], since_unix=now_s - 900
                )
            )["ip:203.0.113.10"]
            assert ip_before >= 2
            _ch_h, p_h = await _solve_from_api(client, username="helper", headers=attacker_hdr)
            r_ok = await client.post(
                "/api/v1/auth/login",
                headers=attacker_hdr,
                json={
                    "username": "helper",
                    "password": "HelperPass#2026!",
                    "altcha_payload": p_h,
                },
            )
            assert r_ok.status_code == 200
            ip_after = (
                await app.state.storage.count_recent_login_attempts(
                    ["ip:203.0.113.10"], since_unix=now_s - 900
                )
            )["ip:203.0.113.10"]
            assert ip_after == ip_before


async def test_challenge_issuance_rate_limit_and_body_cap(tmp_path: Path) -> None:
    """P1-2: challenge issuance rate limit (20/min/IP) and 8 KiB body cap enforced."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50004))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            for _ in range(20):
                r = await client.get("/api/v1/auth/challenge")
                assert r.status_code == 200
            r21 = await client.get("/api/v1/auth/challenge")
            assert r21.status_code == 429
            assert r21.json()["error_code"] == "CHALLENGE_RATE_LIMITED"

            # Oversized body (> 8 KiB) rejected with 413
            big_body = '{"username":"owner","password":"' + ("a" * 9000) + '"}'
            r_big = await client.post(
                "/api/v1/auth/login",
                content=big_body,
                headers={"Content-Type": "application/json"},
            )
            assert r_big.status_code == 413


async def test_argon2_pool_keeps_event_loop_responsive_and_bounds_overload(
    tmp_path: Path,
) -> None:
    """P1-3: bounded Argon2id pool never stalls event loop and rejects overload cleanly."""
    pool = PasswordWorkerPool(max_workers=1, max_queued=1, queue_timeout_seconds=0.05)

    def _slow_hash(val: str) -> str:
        time.sleep(0.25)
        return val

    try:
        t1 = asyncio.create_task(pool.run(_slow_hash, "a"))
        await asyncio.sleep(0.02)
        t0 = time.monotonic()
        await asyncio.sleep(0.01)
        assert time.monotonic() - t0 < 0.15

        t2 = asyncio.create_task(pool.run(_slow_hash, "b"))
        await asyncio.sleep(0.01)
        with pytest.raises(PasswordPoolBusyError):
            await pool.run(_slow_hash, "c")
        assert await t1 == "a"
        with pytest.raises(PasswordPoolBusyError):
            await t2
    finally:
        pool.shutdown()


async def test_proxy_trust_boundary_and_https_transport_enforcement(tmp_path: Path) -> None:
    """P1-4 & P1-9: untrusted peers cannot spoof proxy headers; non-loopback HTTP blocked."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        lan_transport = httpx.ASGITransport(app=app, client=("192.168.1.50", 51000))
        async with httpx.AsyncClient(
            transport=lan_transport, base_url="http://192.168.1.10:8000"
        ) as lan_client:
            # Spoofing X-Forwarded-Proto: https from untrusted private peer must be IGNORED
            st = (
                await lan_client.get(
                    "/api/v1/auth/status",
                    headers={"X-Forwarded-Proto": "https", "X-Forwarded-For": "127.0.0.1"},
                )
            ).json()
            assert st["transport_secure"] is False

            # Plain HTTP non-loopback login must fail closed with HTTPS_REQUIRED
            r_http = await lan_client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-Proto": "https"},
                json={"username": "owner", "password": _OWNER_PASS},
            )
            assert r_http.status_code == 400
            assert r_http.json()["error_code"] == "HTTPS_REQUIRED"

    # Trusted narrow Caddy proxy (172.30.99.2/32) preserving legitimate private client IP
    _cfg2, app2 = await _make_app(
        tmp_path / "proxied",
        trust_proxy_headers=True,
        trusted_proxy_cidrs="172.30.99.2/32",
        allowed_origins="https://colab.casa",
        cookie_secure="always",
    )
    async with app2.router.lifespan_context(app2):
        token2 = app2.state.services.active_setup_token
        assert token2 is not None
        caddy_transport = httpx.ASGITransport(app=app2, client=("172.30.99.2", 44321))
        async with httpx.AsyncClient(
            transport=caddy_transport, base_url="http://colab-casa:8000"
        ) as proxied:
            proxy_hdrs = {
                "Host": "colab.casa",
                "Origin": "https://colab.casa",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "192.168.50.25, 172.30.99.2",
            }
            st2 = (await proxied.get("/api/v1/auth/status", headers=proxy_hdrs)).json()
            assert st2["transport_secure"] is True

            _ch, payload = await _solve_from_api(proxied, headers=proxy_hdrs)
            r_setup = await proxied.post(
                "/api/v1/auth/setup",
                headers=proxy_hdrs,
                json={
                    "username": "owner",
                    "display_name": "Owner",
                    "password": _OWNER_PASS,
                    "setup_token": token2,
                    "altcha_payload": payload,
                },
            )
            assert r_setup.status_code == 201, r_setup.text
            set_cookie = r_setup.headers.get("set-cookie", "").lower()
            assert "httponly" in set_cookie
            assert "secure" in set_cookie
            assert "samesite=lax" in set_cookie
            assert "path=/api" in set_cookie

            # Legitimate private client IP 192.168.50.25 was preserved (not stripped!)
            cur = await app2.state.storage._require_conn().execute(
                "SELECT ip_hint FROM user_sessions LIMIT 1"
            )
            row = await cur.fetchone()
            await cur.close()
            assert row is not None and str(row[0]) == "192.168.50.25"


async def test_member_rbac_owner_isolation_and_bearer_precedence(tmp_path: Path) -> None:
    """P1-5 & P2-4: member owner isolation enforced; bad Authorization never falls back."""
    cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        await app.state.services.create_account(
            CreateAccountRequest(id="acc-mock", provider="mock", label="Mock Acc")
        )

        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50005))
        async with (
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as admin_c,
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as member_c,
        ):
            admin_me = await _setup_initial_admin(admin_c, token)
            admin_csrf = str(admin_me["csrf_token"])

            r_u = await admin_c.post(
                "/api/v1/users",
                headers={"X-CSRF-Token": admin_csrf},
                json={
                    "username": "alice",
                    "display_name": "Alice Member",
                    "password": "AlicePassword#2026!",
                    "role": UserRole.MEMBER.value,
                },
            )
            assert r_u.status_code == 201

            r_admin_job = await admin_c.post(
                "/api/v1/jobs",
                headers={"X-CSRF-Token": admin_csrf},
                json={
                    "account_id": "acc-mock",
                    "idempotency_key": "admin-secret-job",
                    "accelerator": "CPU",
                    "script_content": "print('admin secret')",
                },
            )
            assert r_admin_job.status_code == 202
            admin_job_id = r_admin_job.json()["id"]

            r_admin_up = await admin_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": admin_csrf},
                files={"file": ("secret.txt", b"admin-only-data", "text/plain")},
            )
            assert r_admin_up.status_code == 201
            admin_art_id = r_admin_up.json()["id"]

            # P2-4: invalid/malformed Authorization header with valid admin Cookie fails closed
            r_bad_bearer = await admin_c.get(
                "/api/v1/users", headers={"Authorization": "Bearer invalid-token"}
            )
            assert r_bad_bearer.status_code == 401
            r_basic = await admin_c.get(
                "/api/v1/users", headers={"Authorization": "Basic dXNlcjpwYXNz"}
            )
            assert r_basic.status_code == 401

            # Member logs in
            _ch, p_mem = await _solve_from_api(member_c, username="alice")
            r_login = await member_c.post(
                "/api/v1/auth/login",
                json={
                    "username": "alice",
                    "password": "AlicePassword#2026!",
                    "altcha_payload": p_mem,
                },
            )
            assert r_login.status_code == 200
            mem_csrf = str(r_login.json()["csrf_token"])

            # Member CANNOT submit raw arbitrary script job (403)
            r_raw = await member_c.post(
                "/api/v1/jobs",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-mock",
                    "idempotency_key": "member-raw-attempt",
                    "accelerator": "CPU",
                    "script_content": "import os; print(os.environ)",
                },
            )
            assert r_raw.status_code == 403

            # Member CANNOT view, cancel, or download admin's job/artifact
            assert (await member_c.get(f"/api/v1/jobs/{admin_job_id}")).status_code == 403
            assert (
                await member_c.post(
                    f"/api/v1/jobs/{admin_job_id}/cancel",
                    headers={"X-CSRF-Token": mem_csrf},
                )
            ).status_code == 403
            assert (
                await member_c.get(f"/api/v1/artifacts/{admin_art_id}/download")
            ).status_code == 403
            assert (await member_c.get("/api/v1/jobs")).json() == []
            assert (await member_c.get("/api/v1/users")).status_code == 403

            # Member CAN upload their own file, run template, view & cancel their own job
            r_mem_up = await member_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("mine.txt", b"member-data", "text/plain")},
            )
            assert r_mem_up.status_code == 201
            mem_art_id = r_mem_up.json()["id"]
            r_mem_dl = await member_c.get(f"/api/v1/artifacts/{mem_art_id}/download")
            assert r_mem_dl.status_code == 200

            r_tpl = await member_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-mock",
                    "idempotency_key": "member-smoke-1",
                    "accelerator": "T4",
                    "params": {},
                },
            )
            assert r_tpl.status_code == 202, r_tpl.text
            mem_job_id = r_tpl.json()["id"]
            assert len((await member_c.get("/api/v1/jobs")).json()) == 1
            assert (
                await member_c.post(
                    f"/api/v1/jobs/{mem_job_id}/cancel",
                    headers={"X-CSRF-Token": mem_csrf},
                )
            ).status_code == 200

            # Legacy Bearer API key still works without CSRF/Cookie
            async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as leg_c:
                r_legacy = await leg_c.get(
                    "/api/v1/jobs",
                    headers={"Authorization": f"Bearer {cfg.bootstrap_api_key}"},
                )
                assert r_legacy.status_code == 200
                assert len(r_legacy.json()) == 2


async def test_csrf_origin_content_type_and_session_rotation_and_last_admin(
    tmp_path: Path,
) -> None:
    """P1-7 & P2-3: login-CSRF, Origin/null/form blocking, atomic rotation, last-admin guard."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50006))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            # Login-CSRF: form-encoded login must be rejected with 415
            r_form = await client.post(
                "/api/v1/auth/login",
                content="username=owner&password=OwnerPass#2026!",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert r_form.status_code == 415

            # Cross-origin and Origin: null must be rejected with 403
            r_evil = await client.post(
                "/api/v1/auth/login",
                headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                json={"username": "owner", "password": _OWNER_PASS},
            )
            assert r_evil.status_code == 403
            r_null = await client.post(
                "/api/v1/auth/login",
                headers={"Origin": "null", "Content-Type": "application/json"},
                json={"username": "owner", "password": _OWNER_PASS},
            )
            assert r_null.status_code == 403

            me = await _setup_initial_admin(client, token)
            owner_id = str(me["user"]["id"])
            old_csrf = str(me["csrf_token"])
            old_cookie = client.cookies.get("colab_casa_session")
            assert old_cookie

            # Missing CSRF on cookie write must fail 403
            r_nocsrf = await client.post(
                "/api/v1/users",
                json={
                    "username": "bob",
                    "display_name": "Bob",
                    "password": "BobPassword#2026!",
                    "role": "member",
                },
            )
            assert r_nocsrf.status_code == 403

            # Cannot disable or demote the last active admin (409 LAST_ADMIN_PROTECTED)
            r_dis = await client.patch(
                f"/api/v1/users/{owner_id}",
                headers={"X-CSRF-Token": old_csrf},
                json={"disabled": True},
            )
            assert r_dis.status_code == 409
            assert r_dis.json()["error_code"] == "LAST_ADMIN_PROTECTED"

            r_dem = await client.patch(
                f"/api/v1/users/{owner_id}",
                headers={"X-CSRF-Token": old_csrf},
                json={"role": "member"},
            )
            assert r_dem.status_code == 409
            assert r_dem.json()["error_code"] == "LAST_ADMIN_PROTECTED"

            # Open a second session for owner
            async with httpx.AsyncClient(
                transport=transport, base_url=_LOCAL_URL
            ) as other_dev:
                _ch, p_dev = await _solve_from_api(other_dev, username="owner")
                r_dev = await other_dev.post(
                    "/api/v1/auth/login",
                    json={
                        "username": "owner",
                        "password": _OWNER_PASS,
                        "altcha_payload": p_dev,
                    },
                )
                assert r_dev.status_code == 200
                assert (await other_dev.get("/api/v1/auth/me")).status_code == 200

                # Atomic change password: revokes all old sessions + rotates current session
                r_cp = await client.post(
                    "/api/v1/auth/change-password",
                    headers={"X-CSRF-Token": old_csrf},
                    json={
                        "current_password": _OWNER_PASS,
                        "new_password": "NewOwnerPass#2026!",
                    },
                )
                assert r_cp.status_code == 200
                new_csrf = str(r_cp.json()["csrf_token"])
                new_cookie = client.cookies.get("colab_casa_session")
                assert new_csrf != old_csrf
                assert new_cookie and new_cookie != old_cookie

                assert (await client.get("/api/v1/auth/me")).status_code == 200
                assert (await other_dev.get("/api/v1/auth/me")).status_code == 401
                r_old_replay = await other_dev.get(
                    "/api/v1/auth/me", headers={"Cookie": f"colab_casa_session={old_cookie}"}
                )
                assert r_old_replay.status_code == 401


async def test_sse_log_stream_terminates_immediately_on_revocation(tmp_path: Path) -> None:
    """P1-6: disabling a user terminates an already-open SSE log stream immediately."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        await app.state.services.create_account(
            CreateAccountRequest(id="acc-mock", provider="mock", label="Mock Acc")
        )
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50007))
        async with (
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as admin_c,
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as member_c,
        ):
            admin_me = await _setup_initial_admin(admin_c, token)
            admin_csrf = str(admin_me["csrf_token"])
            r_u = await admin_c.post(
                "/api/v1/users",
                headers={"X-CSRF-Token": admin_csrf},
                json={
                    "username": "streamer",
                    "display_name": "Streamer",
                    "password": "StreamPassword#2026!",
                    "role": "member",
                },
            )
            assert r_u.status_code == 201
            member_id = str(r_u.json()["id"])

            _ch, p_m = await _solve_from_api(member_c, username="streamer")
            r_login = await member_c.post(
                "/api/v1/auth/login",
                json={
                    "username": "streamer",
                    "password": "StreamPassword#2026!",
                    "altcha_payload": p_m,
                },
            )
            assert r_login.status_code == 200
            mem_csrf = str(r_login.json()["csrf_token"])

            r_job = await member_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-mock",
                    "idempotency_key": "sse-job-1",
                    "accelerator": "T4",
                    "params": {},
                },
            )
            assert r_job.status_code == 202
            job_id = str(r_job.json()["id"])

            log_file = app.state.settings.log_dir / f"{job_id}.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text("line-1-before-revoke\n", encoding="utf-8")

            received_chunks: list[str] = []

            async def _disable_soon() -> None:
                await asyncio.sleep(0.15)
                r_dis = await admin_c.patch(
                    f"/api/v1/users/{member_id}",
                    headers={"X-CSRF-Token": admin_csrf},
                    json={"disabled": True},
                )
                assert r_dis.status_code == 200
                with log_file.open("a", encoding="utf-8") as fp:
                    fp.write("line-2-after-revoke-secret\n")

            disabler = asyncio.create_task(_disable_soon())
            async with member_c.stream("GET", f"/api/v1/jobs/{job_id}/logs/stream") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    received_chunks.append(line)
            await disabler

            joined = "\n".join(received_chunks)
            assert "line-1-before-revoke" in joined
            assert "SESSION_REVOKED" in joined
            assert "line-2-after-revoke-secret" not in joined


async def test_offline_recovery_respects_single_instance_lock(tmp_path: Path) -> None:
    """P1-8: offline recovery fails while Control Plane holds lock and succeeds once stopped."""
    cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        with pytest.raises(SingleInstanceError):
            await offline_create_admin(
                data_dir=cfg.data_dir,
                username="cliadmin",
                display_name="CLI Admin",
                password="CliAdminPassword#2026!",
            )

    created = await offline_create_admin(
        data_dir=cfg.data_dir,
        username="cliadmin",
        display_name="CLI Admin",
        password="CliAdminPassword#2026!",
    )
    assert created.username == "cliadmin"
    assert created.role == UserRole.ADMIN
    assert not cfg.setup_token_path.exists()

    reset = await offline_reset_password(
        data_dir=cfg.data_dir,
        username="cliadmin",
        new_password="ResetCliPassword#2026!",
    )
    assert reset.id == created.id


async def test_codex_p1_login_and_change_password_race_vs_admin_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex P1-1: concurrent admin password reset must invalidate in-flight login & change-pw."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50008))
        async with (
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as admin_c,
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as victim_c,
        ):
            admin_me = await _setup_initial_admin(admin_c, token)
            admin_csrf = str(admin_me["csrf_token"])
            r_u = await admin_c.post(
                "/api/v1/users",
                headers={"X-CSRF-Token": admin_csrf},
                json={
                    "username": "racer",
                    "display_name": "Racer",
                    "password": "OldPassword#2026!",
                    "role": "member",
                },
            )
            assert r_u.status_code == 201
            victim_id = str(r_u.json()["id"])

            # Case 1: Login starts verifying old password -> admin resets mid-flight -> login fails
            verify_started = asyncio.Event()
            allow_verify_finish = asyncio.Event()
            orig_verify = AuthCrypto.verify_password_async

            async def _paused_verify(
                password: str, password_hash: str, *, pool: Any = None
            ) -> bool:
                verify_started.set()
                await allow_verify_finish.wait()
                return await orig_verify(password, password_hash, pool=pool)

            monkeypatch.setattr(AuthCrypto, "verify_password_async", _paused_verify)
            _ch, p1 = await _solve_from_api(victim_c, username="racer")
            login_task = asyncio.create_task(
                victim_c.post(
                    "/api/v1/auth/login",
                    json={
                        "username": "racer",
                        "password": "OldPassword#2026!",
                        "altcha_payload": p1,
                    },
                )
            )
            await asyncio.wait_for(verify_started.wait(), timeout=5.0)
            r_reset = await admin_c.post(
                f"/api/v1/users/{victim_id}/reset-password",
                headers={"X-CSRF-Token": admin_csrf},
                json={"new_password": "AdminResetPass#1!"},
            )
            assert r_reset.status_code == 200
            allow_verify_finish.set()
            r_race_login = await login_task
            assert r_race_login.status_code == 401
            # Zero active sessions created for racer!
            assert (await victim_c.get("/api/v1/auth/me")).status_code == 401

            # Case 2: Logged-in user starts change-password -> admin resets mid-flight -> rejected
            monkeypatch.setattr(AuthCrypto, "verify_password_async", orig_verify)
            _ch2, p2 = await _solve_from_api(victim_c, username="racer")
            r_ok = await victim_c.post(
                "/api/v1/auth/login",
                json={
                    "username": "racer",
                    "password": "AdminResetPass#1!",
                    "altcha_payload": p2,
                },
            )
            assert r_ok.status_code == 200
            victim_csrf = str(r_ok.json()["csrf_token"])

            verify_started.clear()
            allow_verify_finish.clear()
            monkeypatch.setattr(AuthCrypto, "verify_password_async", _paused_verify)
            cp_task = asyncio.create_task(
                victim_c.post(
                    "/api/v1/auth/change-password",
                    headers={"X-CSRF-Token": victim_csrf},
                    json={
                        "current_password": "AdminResetPass#1!",
                        "new_password": "HijackPassword#99!",
                    },
                )
            )
            await asyncio.wait_for(verify_started.wait(), timeout=5.0)
            r_reset2 = await admin_c.post(
                f"/api/v1/users/{victim_id}/reset-password",
                headers={"X-CSRF-Token": admin_csrf},
                json={"new_password": "AdminResetPass#2!"},
            )
            assert r_reset2.status_code == 200
            allow_verify_finish.set()
            r_race_cp = await cp_task
            assert r_race_cp.status_code == 401

            # Verify password remains AdminResetPass#2! and was NOT overwritten by HijackPassword
            found = await app.state.storage.get_user_auth_by_username("racer")
            assert found is not None
            assert AuthCrypto.verify_password("AdminResetPass#2!", found[1])
            assert not AuthCrypto.verify_password("HijackPassword#99!", found[1])


async def test_codex_p1_chunked_body_aborts_before_buffering(tmp_path: Path) -> None:
    """Codex P1-2: chunked request without Content-Length aborts at 8 KiB without reading tail."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        chunks_yielded = 0

        async def _giant_stream():
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"x" * 2048

        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50009))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            resp = await client.post(
                "/api/v1/auth/login",
                content=_giant_stream(),
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 413
            assert resp.json()["error_code"] == "PAYLOAD_TOO_LARGE"
            # Must abort as soon as cumulative bytes exceed 8192 (5 chunks of 2048 = 10240)
            assert chunks_yielded <= 6


async def test_codex_p1_argon2_pool_cancellation_flood_preserves_bound() -> None:
    """Codex P1-3: cancelling awaiting coroutines must NOT leak Argon2 admission capacity."""
    pool = PasswordWorkerPool(max_workers=1, max_queued=0, queue_timeout_seconds=0.05)
    started = threading.Event()
    release = threading.Event()

    def _blocking_job() -> str:
        started.set()
        release.wait(timeout=3.0)
        return "done"

    try:
        t1 = asyncio.create_task(pool.run(_blocking_job))
        # Wait until worker thread actually starts running
        for _ in range(50):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        assert pool.active_submitted == 1

        # Cancel caller while thread is still running
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Admission slot MUST still be held because thread is still running!
        assert pool.active_submitted == 1
        with pytest.raises(PasswordPoolBusyError):
            await pool.run(lambda: "should-reject")

        # Release thread -> once worker finishes, slot opens cleanly
        release.set()
        for _ in range(50):
            if pool.active_submitted == 0:
                break
            await asyncio.sleep(0.01)
        assert pool.active_submitted == 0
        assert await pool.run(lambda: "ok") == "ok"
    finally:
        release.set()
        pool.shutdown()


async def test_codex_p2_cold_unknown_user_dummy_hash_runs_off_loop(tmp_path: Path) -> None:
    """Codex P2-4: cold first unknown-user login computes dummy Argon2 hash off the event loop."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        AuthCrypto._dummy_hash = None
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50010))
        async with httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            await _setup_initial_admin(client, token)
            _ch, payload = await _solve_from_api(client, username="nobody")

            # Run cold unknown-user login concurrently with /healthz ping
            t_login = asyncio.create_task(
                client.post(
                    "/api/v1/auth/login",
                    json={
                        "username": "nobody_exists_cold",
                        "password": "AnyPassword#2026!",
                        "altcha_payload": payload,
                    },
                )
            )
            r_health = await client.get("/healthz")
            assert r_health.status_code == 200
            r_login = await t_login
            assert r_login.status_code == 401
            assert AuthCrypto._dummy_hash is not None


async def test_codex_p2_cross_member_idempotency_namespace_isolation(tmp_path: Path) -> None:
    """Codex P2-5: two members reusing same idempotency_key on same account do not collide."""
    _cfg, app = await _make_app(tmp_path)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        await app.state.services.create_account(
            CreateAccountRequest(id="acc-shared", provider="mock", label="Shared")
        )
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50011))
        async with (
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as admin_c,
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as m1_c,
            httpx.AsyncClient(transport=transport, base_url=_LOCAL_URL) as m2_c,
        ):
            admin_me = await _setup_initial_admin(admin_c, token)
            admin_csrf = str(admin_me["csrf_token"])
            for uname in ("mem_one", "mem_two"):
                r = await admin_c.post(
                    "/api/v1/users",
                    headers={"X-CSRF-Token": admin_csrf},
                    json={
                        "username": uname,
                        "display_name": uname,
                        "password": "MemberPass#2026!",
                        "role": "member",
                    },
                )
                assert r.status_code == 201

            _c1, p1 = await _solve_from_api(m1_c, username="mem_one")
            l1 = await m1_c.post(
                "/api/v1/auth/login",
                json={
                    "username": "mem_one",
                    "password": "MemberPass#2026!",
                    "altcha_payload": p1,
                },
            )
            csrf1 = str(l1.json()["csrf_token"])

            _c2, p2 = await _solve_from_api(m2_c, username="mem_two")
            l2 = await m2_c.post(
                "/api/v1/auth/login",
                json={
                    "username": "mem_two",
                    "password": "MemberPass#2026!",
                    "altcha_payload": p2,
                },
            )
            csrf2 = str(l2.json()["csrf_token"])

            # Both members submit identical AND differing payloads using identical idempotency_key
            r_j1 = await m1_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": csrf1},
                json={
                    "account_id": "acc-shared",
                    "idempotency_key": "shared-key-same",
                    "accelerator": "T4",
                    "params": {},
                },
            )
            assert r_j1.status_code == 202
            r_j2 = await m2_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": csrf2},
                json={
                    "account_id": "acc-shared",
                    "idempotency_key": "shared-key-same",
                    "accelerator": "L4",
                    "params": {},
                },
            )
            assert r_j2.status_code == 202, r_j2.text
            assert r_j1.json()["id"] != r_j2.json()["id"]
            assert len((await m1_c.get("/api/v1/jobs")).json()) == 1
            assert len((await m2_c.get("/api/v1/jobs")).json()) == 1
