"""Server-side base class for dialogue agents."""
from __future__ import annotations

import asyncio
import logging

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Part, TextPart

from _constants import METADATA_NS, MSG_TYPE_FINISH, MSG_TYPE_UPDATE

logger = logging.getLogger(__name__)


@dataclass
class DialogueContext:
    """Context passed to DialogueAgent.handle() on each turn."""

    task_id: str
    context_id: str
    message: str
    history: list[Message] = field(default_factory=list)
    is_update: bool = False
    """True when this turn was triggered by an update() interrupt.
    The agent was cancelled mid-execution and restarted with this new message
    appended to the accumulated history.
    """


class DialogueAgent(AgentExecutor, ABC):
    """Server-side base class for dialogue agents.

    Conventions enforced by this SDK:
    - Always responds INPUT_REQUIRED — the client owns task lifecycle.
    - On finish signal → transitions to COMPLETED.
    - On update signal → execute() is cancelled by DialogueRequestHandler
      and restarted; handle() receives the new message with is_update=True.

    Usage:
        class MyAgent(DialogueAgent):
            async def handle(self, ctx: DialogueContext) -> str:
                # ctx.message is the current user input
                # ctx.history is the full prior exchange
                # ctx.is_update is True if this interrupted an in-flight task
                response = await my_llm.call(ctx.history, ctx.message)
                return response
    """

    @abstractmethod
    async def handle(self, ctx: DialogueContext) -> str:
        """Implement agent logic here. Return the response text.

        This coroutine will be cancelled (CancelledError raised at the next
        await point) if an update() arrives mid-execution. Write normal
        sequential async code — the SDK handles interruption transparently.
        """

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or ""
        context_id = context.context_id or ""

        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id,
            context_id=context_id,
        )

        msg_type = _get_msg_type(context.message)

        if msg_type == MSG_TYPE_FINISH:
            await updater.complete()
            return

        ctx = DialogueContext(
            task_id=task_id,
            context_id=context_id,
            message=context.get_user_input(),
            history=context.current_task.history if context.current_task else [],
            is_update=(msg_type == MSG_TYPE_UPDATE),
        )

        try:
            response_text = await self.handle(ctx)
        except asyncio.CancelledError:
            logger.debug(
                "Task %s cancelled — update received, restarting with new context",
                task_id,
            )
            raise

        response_msg = updater.new_agent_message(
            parts=[Part(root=TextPart(text=response_text))]
        )
        await updater.requires_input(message=response_msg, final=True)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "",
            context_id=context.context_id or "",
        )
        await updater.cancel()


def _get_msg_type(message: Message | None) -> str | None:
    if not message or not message.metadata:
        return None
    ns = message.metadata.get(METADATA_NS)
    if not ns:
        return None
    return ns.get("type")
