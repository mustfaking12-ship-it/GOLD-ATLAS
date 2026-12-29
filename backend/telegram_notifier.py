"""Optional Telegram Bot notifications for trades, signals, and Kill Switch alerts."""

from __future__ import annotations

import logging
from typing import Optional
import httpx

from .models import TelegramConfig

logger = logging.getLogger("gold_atlas.telegram")


class TelegramNotifier:
    def __init__(self, config: TelegramConfig):
        self.config = config

    def update_config(self, config: TelegramConfig) -> None:
        self.config = config

    def is_ready(self) -> bool:
        return bool(self.config.enabled and self.config.bot_token.strip() and self.config.chat_id.strip())

    async def send_message(self, text: str, force: bool = False) -> tuple[bool, str]:
        if not force and not self.is_ready():
            return False, "Telegram notifications disabled or incomplete config"
        token = self.config.bot_token.strip()
        chat_id = self.config.chat_id.strip()
        if not token or not chat_id:
            return False, "Bot token and chat_id are required"

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload)
                data = resp.json()
                if resp.status_code == 200 and data.get("ok"):
                    return True, "Sent successfully"
                return False, data.get("description", f"HTTP {resp.status_code}")
        except Exception as exc:
            logger.warning("Telegram send failed: %s", exc)
            return False, str(exc)

    async def notify_trade_open(
        self,
        mode: str,
        strategy_id: str,
        symbol: str,
        direction: str,
        volume: float,
        fill_price: float,
        sl: Optional[float],
        tp: Optional[float],
        ticket: int,
    ) -> None:
        if not (self.is_ready() and self.config.notify_trades):
            return
        icon = "🟢" if direction == "BUY" else "🔴"
        msg = (
            f"{icon} <b>GOLD ATLAS [{mode}] — صفقة جديدة</b>\n"
            f"الاستراتيجية: <code>{strategy_id}</code>\n"
            f"الرمز: <b>{symbol}</b> | الاتجاه: <b>{direction}</b>\n"
            f"الحجم: <code>{volume:.2f}</code> | الدخول: <code>{fill_price:.2f}</code>\n"
            f"وقف الخسارة SL: <code>{f'{sl:.2f}' if sl else '—'}</code>\n"
            f"جني الربح TP: <code>{f'{tp:.2f}' if tp else '—'}</code>\n"
            f"رقم التذكرة: <code>{ticket}</code>"
        )
        await self.send_message(msg)

    async def notify_trade_close(
        self,
        mode: str,
        strategy_id: str,
        symbol: str,
        direction: str,
        close_price: float,
        pnl: float,
        reason: str,
        ticket: int,
    ) -> None:
        if not (self.is_ready() and self.config.notify_trades):
            return
        icon = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{icon} <b>GOLD ATLAS [{mode}] — إغلاق صفقة</b>\n"
            f"الاستراتيجية: <code>{strategy_id}</code> | #{ticket}\n"
            f"الرمز: <b>{symbol}</b> ({direction})\n"
            f"سعر الإغلاق: <code>{close_price:.2f}</code>\n"
            f"الربح/الخسارة: <b>{pnl:+.2f} USD</b>\n"
            f"السبب: {reason}"
        )
        await self.send_message(msg)

    async def notify_kill_switch(self, reason: str, closed_count: int) -> None:
        if not (self.is_ready() and self.config.notify_kill_switch):
            return
        msg = (
            f"🚨 <b>GOLD ATLAS — تفعيل زر الطوارئ KILL SWITCH</b>\n"
            f"تم إيقاف التداول الآلي فوراً.\n"
            f"الصفقات المغلقة: <b>{closed_count}</b>\n"
            f"السبب: {reason}"
        )
        await self.send_message(msg)

    async def notify_signal(self, mode: str, strategy_id: str, action: str, reason: str) -> None:
        if not (self.is_ready() and self.config.notify_signals):
            return
        msg = (
            f"📡 <b>GOLD ATLAS [{mode}] — إشارة</b>\n"
            f"الاستراتيجية: <code>{strategy_id}</code>\n"
            f"القرار: <b>{action}</b>\n"
            f"التفاصيل: {reason}"
        )
        await self.send_message(msg)

    async def notify_connection_event(self, connected: bool, detail: str) -> None:
        if not self.is_ready():
            return
        icon = "🟢" if connected else "⚠️"
        title = "تمت استعادة اتصال MetaTrader 5" if connected else "انقطاع اتصال MetaTrader 5"
        msg = f"{icon} <b>GOLD ATLAS — {title}</b>\n{detail}"
        await self.send_message(msg)
