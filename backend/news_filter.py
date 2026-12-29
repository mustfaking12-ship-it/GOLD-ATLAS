"""High-impact USD/Gold macro news blackout filter (CPI, FOMC, NFP, PCE, custom events)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import httpx

from .database import Database

logger = logging.getLogger("gold_atlas.news")

PUBLIC_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


def _parse_iso_utc(raw: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


class NewsFilter:
    def __init__(self, db: Database):
        self.db = db
        self._seed_defaults_if_empty()

    def _seed_defaults_if_empty(self) -> None:
        if self.db.list_news_events(limit=1):
            return
        # Seed standard high-impact US macro templates for upcoming schedule awareness
        now = datetime.now(timezone.utc)
        next_wed = now + timedelta(days=(2 - now.weekday()) % 7 or 7)
        next_fri = now + timedelta(days=(4 - now.weekday()) % 7 or 7)
        defaults = [
            {
                "title": "US CPI (Consumer Price Index) — Template",
                "currency": "USD",
                "impact": "HIGH",
                "event_time_utc": next_wed.replace(hour=13, minute=30, second=0, microsecond=0).isoformat(),
            },
            {
                "title": "FOMC Rate Decision & Statement — Template",
                "currency": "USD",
                "impact": "HIGH",
                "event_time_utc": (next_wed + timedelta(days=7)).replace(hour=19, minute=0, second=0, microsecond=0).isoformat(),
            },
            {
                "title": "US Non-Farm Payrolls (NFP) — Template",
                "currency": "USD",
                "impact": "HIGH",
                "event_time_utc": next_fri.replace(hour=13, minute=30, second=0, microsecond=0).isoformat(),
            },
        ]
        self.db.replace_seeded_news_events(defaults, source="template")

    def list_events(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.list_news_events(limit=limit)

    def add_event(self, title: str, event_time_utc: str, currency: str = "USD", impact: str = "HIGH") -> dict[str, Any]:
        dt = _parse_iso_utc(event_time_utc)
        if dt is None:
            raise ValueError("Invalid ISO-8601 UTC timestamp for news event")
        iso = dt.isoformat()
        event_id = self.db.add_news_event(title=title.strip(), event_time_utc=iso, currency=currency, impact=impact, source="manual")
        return {
            "id": event_id,
            "title": title.strip(),
            "currency": currency.upper(),
            "impact": impact.upper(),
            "event_time_utc": iso,
            "source": "manual",
        }

    def delete_event(self, event_id: int) -> bool:
        return self.db.delete_news_event(event_id)

    async def refresh_from_feed(self) -> tuple[bool, str, int]:
        """Fetch this week's USD High-Impact events from public economic calendar JSON."""
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.get(PUBLIC_CALENDAR_URL)
                if resp.status_code != 200:
                    return False, f"Calendar feed returned HTTP {resp.status_code}", 0
                raw = resp.json()
                if not isinstance(raw, list):
                    return False, "Unexpected calendar feed format", 0
                parsed = []
                for item in raw:
                    country = str(item.get("country", "")).upper()
                    impact = str(item.get("impact", "")).upper()
                    if country != "USD" or impact not in ("HIGH", "MEDIUM"):
                        continue
                    dt = _parse_iso_utc(str(item.get("date", "")))
                    if dt is None:
                        continue
                    parsed.append(
                        {
                            "title": str(item.get("title", "USD Macro Event")),
                            "currency": "USD",
                            "impact": impact,
                            "event_time_utc": dt.isoformat(),
                        }
                    )
                if not parsed:
                    return False, "No USD High/Medium events found in feed this week", 0
                count = self.db.replace_seeded_news_events(parsed, source="feed")
                return True, f"Imported {count} USD calendar events", count
        except Exception as exc:
            logger.warning("News feed refresh failed: %s", exc)
            return False, f"Feed unavailable: {exc}", 0

    def get_blackout_status(
        self,
        now_utc: Optional[datetime] = None,
        before_min: int = 30,
        after_min: int = 30,
        only_high_impact: bool = True,
    ) -> dict[str, Any]:
        now = now_utc or datetime.now(timezone.utc)
        events = self.db.list_news_events(limit=200)
        active_event: Optional[dict[str, Any]] = None
        next_event: Optional[dict[str, Any]] = None
        min_future_delta: Optional[float] = None

        before_delta = timedelta(minutes=max(0, before_min))
        after_delta = timedelta(minutes=max(0, after_min))

        for ev in events:
            # Never let placeholder template dates falsely block live trades!
            if str(ev.get("source", "")).lower() == "template":
                continue
            if only_high_impact and str(ev.get("impact", "")).upper() != "HIGH":
                continue
            dt = _parse_iso_utc(ev["event_time_utc"])
            if dt is None:
                continue
            if (dt - before_delta) <= now <= (dt + after_delta):
                active_event = ev
                break
            if dt > now:
                delta_sec = (dt - now).total_seconds()
                if min_future_delta is None or delta_sec < min_future_delta:
                    min_future_delta = delta_sec
                    next_event = {
                        **ev,
                        "minutes_until": round(delta_sec / 60.0, 1),
                    }

        return {
            "in_blackout": active_event is not None,
            "active_event": active_event,
            "next_event": next_event,
        }
