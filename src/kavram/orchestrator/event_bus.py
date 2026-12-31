from __future__ import annotations

import asyncio
import json
from typing import Any


class AsyncEventHorizon:
    """Bounded in-memory async event bus with dead-letter queue (DLQ) support."""

    def __init__(self, max_size: int = 1000):
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.max_size = max_size
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._dlq: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def publish(self, channel: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload)
        while self._queue.qsize() >= self.max_size:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        await self._queue.put({"channel": channel, "data": encoded})

    async def consume(self) -> dict[str, Any]:
        item = await self._queue.get()
        return {"channel": item["channel"], "payload": json.loads(item["data"])}

    async def push_dlq(self, event: dict[str, Any], error: str) -> None:
        await self._dlq.put({"event": event, "error": error})

    def qsize(self) -> int:
        return self._queue.qsize()

    def dlq_size(self) -> int:
        return self._dlq.qsize()
