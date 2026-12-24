"""Global async Telegram Bot notification dispatcher with Vault-encrypted tokens."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

import httpx

from gpu_boats.config import Settings
from gpu_boats.models import (
    EndpointState,
    ModelEndpointRecord,
    PrewarmProgressSnapshot,
    TelegramNotificationConfig,
    TelegramTestResponse,
    UpdateTelegramNotificationRequest,
)
from gpu_boats.security import CredentialVault, LogSanitizer
from gpu_boats.storage import Storage

logger = logging.getLogger(__name__)

TELEGRAM_META_KEY = "telegram_notifications_config"
TELEGRAM_VAULT_ACCOUNT = "global"
TELEGRAM_VAULT_NAMESPACE = "telegram_bot"
_TELEGRAM_API_BASE = "https://api.telegram.org"
_MAX_INFLIGHT_NOTIFICATIONS = 16


def _mask_bot_token(token: str | None) -> str | None:
    if not token:
        return None
    cleaned = token.strip()
    if len(cleaned) >= 12:
        return f"****{cleaned[-4:]}"
    return "****"


class TelegramNotifier:
    """Delivers non-blocking Telegram alerts for GPU wake, prewarm, sleep, and failures."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        vault: CredentialVault | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.vault = vault
        self._transport = transport
        self._tasks: set[asyncio.Task[None]] = set()
        self._last_states: dict[str, EndpointState] = {}
        self._sent_keys: set[tuple[str, int, str]] = set()
        self._lock = asyncio.Lock()

    def _load_bot_token(self) -> str | None:
        if self.vault is None:
            return None
        try:
            payload = self.vault.load_account_secret_json(
                TELEGRAM_VAULT_ACCOUNT, TELEGRAM_VAULT_NAMESPACE
            )
        except FileNotFoundError:
            return None
        except Exception:
            logger.warning("Failed to decrypt Telegram bot token from vault")
            return None
        raw = payload.get("bot_token")
        return str(raw).strip() if isinstance(raw, str) and raw.strip() else None

    def _save_bot_token(self, token: str) -> None:
        if self.vault is None:
            raise RuntimeError("CredentialVault is required to store Telegram bot token")
        self.vault.save_account_secret_json(
            TELEGRAM_VAULT_ACCOUNT,
            TELEGRAM_VAULT_NAMESPACE,
            {"bot_token": token},
            overwrite=True,
        )

    def _delete_bot_token(self) -> None:
        if self.vault is None:
            return
        self.vault.delete_account_secret_json(
            TELEGRAM_VAULT_ACCOUNT, TELEGRAM_VAULT_NAMESPACE
        )

    async def get_config(self) -> TelegramNotificationConfig:
        raw = await self.storage.get_meta(TELEGRAM_META_KEY)
        data: dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                data = {}
        token = self._load_bot_token()
        return TelegramNotificationConfig(
            enabled=bool(data.get("enabled", False)),
            chat_id=str(data.get("chat_id", "") or ""),
            bot_token_configured=bool(token),
            bot_token_hint=_mask_bot_token(token),
            notify_on_warm=bool(data.get("notify_on_warm", True)),
            notify_on_prewarm_ready=bool(data.get("notify_on_prewarm_ready", True)),
            notify_on_error=bool(data.get("notify_on_error", True)),
            notify_on_sleep=bool(data.get("notify_on_sleep", False)),
        )

    async def update_config(
        self, req: UpdateTelegramNotificationRequest
    ) -> TelegramNotificationConfig:
        if req.bot_token is not None:
            if req.bot_token == "":
                self._delete_bot_token()
            else:
                self._save_bot_token(req.bot_token)
        payload = {
            "enabled": bool(req.enabled),
            "chat_id": req.chat_id.strip(),
            "notify_on_warm": bool(req.notify_on_warm),
            "notify_on_prewarm_ready": bool(req.notify_on_prewarm_ready),
            "notify_on_error": bool(req.notify_on_error),
            "notify_on_sleep": bool(req.notify_on_sleep),
        }
        await self.storage.set_meta(
            TELEGRAM_META_KEY, json.dumps(payload, sort_keys=True)
        )
        return await self.get_config()

    async def _send_message_raw(
        self, token: str, chat_id: str, text: str
    ) -> tuple[bool, str]:
        url = f"{_TELEGRAM_API_BASE}/bot{token}/sendMessage"
        client_kwargs: dict[str, Any] = {"timeout": 10.0}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    url,
                    json={
                        "chat_id": chat_id,
                        "text": text,
                        "disable_web_page_preview": True,
                    },
                )
            if resp.status_code == 200:
                return True, "Telegram 消息发送成功"
            err_desc = f"HTTP {resp.status_code}"
            with contextlib.suppress(Exception):
                body = resp.json()
                if isinstance(body, dict) and body.get("description"):
                    err_desc = f"HTTP {resp.status_code}: {body['description']}"
            sanitized = LogSanitizer(extra_secrets=[token]).sanitize_line(err_desc)
            return False, sanitized[:240]
        except Exception as exc:
            sanitized = LogSanitizer(extra_secrets=[token]).sanitize_line(
                f"{type(exc).__name__}: {exc}"
            )
            return False, sanitized[:240]

    async def send_test(self) -> TelegramTestResponse:
        cfg = await self.get_config()
        token = self._load_bot_token()
        if not token:
            return TelegramTestResponse(
                ok=False, detail="尚未配置 Telegram Bot Token, 请先填写并保存"
            )
        if not cfg.chat_id:
            return TelegramTestResponse(
                ok=False, detail="尚未配置 Telegram Chat ID, 请先填写并保存"
            )
        ok, detail = await self._send_message_raw(
            token,
            cfg.chat_id,
            (
                "🚀 GPU.Boats 测试通知\n"
                "Telegram 通知通道已连通, 后续抢卡就绪与模型预热完成将实时推送。"
            ),
        )
        return TelegramTestResponse(ok=ok, detail=detail)

    def _spawn(self, coro: Any) -> None:
        if len(self._tasks) >= _MAX_INFLIGHT_NOTIFICATIONS:
            logger.warning("Dropping Telegram notification: in-flight queue full")
            coro.close()
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _mark_sent(self, ep_id: str, lease_epoch: int, event_key: str) -> bool:
        key = (ep_id, lease_epoch, event_key)
        if key in self._sent_keys:
            return False
        if len(self._sent_keys) > 512:
            self._sent_keys.clear()
        self._sent_keys.add(key)
        return True

    async def _deliver_if_enabled(self, event_kind: str, text: str) -> None:
        try:
            cfg = await self.get_config()
            if not cfg.enabled or not cfg.chat_id:
                return
            if event_kind == "warm" and not cfg.notify_on_warm:
                return
            if event_kind == "prewarm_ready" and not cfg.notify_on_prewarm_ready:
                return
            if event_kind == "error" and not cfg.notify_on_error:
                return
            if event_kind == "sleep" and not cfg.notify_on_sleep:
                return
            token = self._load_bot_token()
            if not token:
                return
            ok, detail = await self._send_message_raw(token, cfg.chat_id, text)
            if not ok:
                logger.warning("Telegram notification (%s) failed: %s", event_kind, detail)
        except Exception:
            logger.warning("Telegram notification (%s) raised unexpected error", event_kind)

    def handle_endpoint_state_change(self, ep: ModelEndpointRecord) -> None:
        """Observe endpoint state transitions and queue Telegram alerts asynchronously."""
        prev = self._last_states.get(ep.id)
        self._last_states[ep.id] = ep.state
        if prev == ep.state:
            return

        gpu_label = f"{ep.active_accelerator or ep.accelerator}"
        if ep.active_high_mem:
            gpu_label += " (High-RAM)"

        if ep.state == "warm":
            if not self._mark_sent(ep.id, ep.lease_epoch, "warm"):
                return
            eng_cfg = ep.engine_config or {}
            pw_model = eng_cfg.get("prewarm_model_id")
            lines = [
                "🎉 GPU.Boats 算力已就绪",
                f"• 引擎: {ep.name}",
                f"• 显卡: {gpu_label}",
            ]
            if ep.hunting_attempts > 0:
                lines.append(f"• 蹲卡轮次: 第 {ep.hunting_attempts} 轮命中")
            if isinstance(pw_model, str) and pw_model.strip():
                vram_tag = " (+显存预载)" if eng_cfg.get("prewarm_load_vram") else ""
                lines.append(
                    f"• 后台预热: {pw_model.strip()}{vram_tag} (下载完成后将再次通知)"
                )
            lines.append(
                f"• 今日用量: {ep.daily_estimated_cu:.2f} / {ep.max_daily_cu:.0f} CU"
            )
            self._spawn(self._deliver_if_enabled("warm", "\n".join(lines)))
            return

        if ep.state == "error" or (
            prev in ("hunting", "warming")
            and ep.state == "sleeping"
            and (ep.pause_reason is not None or bool(ep.last_error))
        ):
            if not self._mark_sent(ep.id, ep.lease_epoch, f"error:{ep.state}:{ep.pause_reason}"):
                return
            reason = ep.last_error or ep.pause_reason or "算力启动失败或蹲卡超时"
            reason_clean = LogSanitizer().sanitize_line(str(reason))[:300]
            if ep.pause_reason == "anti_abuse_guard":
                lines = [
                    "🚨 GPU.Boats 反滥用防封熔断触发 (已全账号停手)",
                    f"• 引擎: {ep.name}",
                    f"• 账号: {ep.account_id}",
                    f"• 原因: {reason_clean}",
                    (
                        "• 建议: 请立刻停止自动蹲卡, 在浏览器打开 Colab 检查账号状态, "
                        "改用「接管浏览器会话」."
                    ),
                ]
            elif ep.pause_reason == "hunt_rate_limited":
                lines = [
                    "🛡️ GPU.Boats 防封限频暂停蹲卡",
                    f"• 引擎: {ep.name}",
                    f"• 账号: {ep.account_id}",
                    f"• 详情: {reason_clean}",
                ]
            else:
                lines = [
                    "⚠️ GPU.Boats 算力异常 / 蹲卡中止",
                    f"• 引擎: {ep.name}",
                    f"• 状态: {ep.state}",
                    f"• 原因: {reason_clean}",
                ]
            self._spawn(self._deliver_if_enabled("error", "\n".join(lines)))
            return

        if prev == "warm" and ep.state == "sleeping":
            if not self._mark_sent(ep.id, ep.lease_epoch, "sleep"):
                return
            lines = [
                "💤 GPU.Boats 算力已休眠归零 (0 CU)",
                f"• 引擎: {ep.name}",
                f"• 今日累计: {ep.daily_estimated_cu:.2f} / {ep.max_daily_cu:.0f} CU",
            ]
            self._spawn(self._deliver_if_enabled("sleep", "\n".join(lines)))

    def handle_prewarm_ready(
        self, ep: ModelEndpointRecord, snapshot: PrewarmProgressSnapshot
    ) -> None:
        """Fire once per lease epoch when background ComfyUI model prewarm finishes."""
        model_id = snapshot.model_id or "model"
        if not self._mark_sent(ep.id, ep.lease_epoch, f"prewarm_ready:{model_id}"):
            return
        gpu_label = f"{ep.active_accelerator or ep.accelerator}"
        if ep.active_high_mem:
            gpu_label += " (High-RAM)"
        eng_cfg = ep.engine_config or {}
        vram_note = (
            "已完成权重下载并预载入 ComfyUI 显存, 可直接秒出图。"
            if eng_cfg.get("prewarm_load_vram")
            else "已完成权重下载到远端磁盘, 可直接生图。"
        )
        lines = [
            "✅ GPU.Boats 模型预热完成",
            f"• 引擎: {ep.name}",
            f"• 显卡: {gpu_label}",
            f"• 模型: {model_id}",
            f"• 状态: {vram_note}",
        ]
        self._spawn(self._deliver_if_enabled("prewarm_ready", "\n".join(lines)))

    async def shutdown(self) -> None:
        pending = [t for t in list(self._tasks) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
