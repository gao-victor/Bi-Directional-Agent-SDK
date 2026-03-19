"""Server-side request handler with interrupt support for update messages."""
from __future__ import annotations

import asyncio
import logging

from collections.abc import AsyncGenerator

from a2a.server.context import ServerCallContext
from a2a.server.events import Event
from a2a.server.request_handlers.default_request_handler import DefaultRequestHandler
from a2a.types import Message, MessageSendParams, Task

from _constants import METADATA_NS, MSG_TYPE_UPDATE

logger = logging.getLogger(__name__)


class DialogueRequestHandler(DefaultRequestHandler):
    """Extends DefaultRequestHandler with interrupt support.

    When a message tagged with bi_a2a update metadata arrives for an active
    task, the currently running agent execution is cancelled before the new
    one starts. This implements the interrupt-and-restart pattern so the
    agent receives the updated requirements cleanly.
    """

    async def on_message_send(
        self,
        params: MessageSendParams,
        context: ServerCallContext | None = None,
    ) -> Message | Task:
        if _is_update(params.message) and params.message.task_id:
            await self._interrupt(params.message.task_id)
        return await super().on_message_send(params, context)

    async def on_message_send_stream(
        self,
        params: MessageSendParams,
        context: ServerCallContext | None = None,
    ) -> AsyncGenerator[Event]:
        if _is_update(params.message) and params.message.task_id:
            await self._interrupt(params.message.task_id)
        async for event in super().on_message_send_stream(params, context):
            yield event

    async def _interrupt(self, task_id: str) -> None:
        """Cancel the running agent for task_id and wait for it to stop."""
        async with self._running_agents_lock:
            running = self._running_agents.get(task_id)
        if running and not running.done():
            logger.debug(
                "Interrupting task %s — cancelling current execution", task_id
            )
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)


def _is_update(message: Message) -> bool:
    if not message.metadata:
        return False
    ns = message.metadata.get(METADATA_NS)
    return bool(ns and ns.get("type") == MSG_TYPE_UPDATE)
