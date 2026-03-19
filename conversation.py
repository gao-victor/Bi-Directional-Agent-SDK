"""Client-side conversation abstraction for A2A dialogue."""
from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from a2a.client.base_client import BaseClient
from a2a.types import Message, Part, Role, Task, TaskState, TextPart

from _constants import METADATA_NS, MSG_TYPE_FINISH, MSG_TYPE_UPDATE


@dataclass
class ConversationResult:
    task: Task
    text: str | None = None

    @property
    def is_done(self) -> bool:
        return self.task.status.state == TaskState.completed

    @property
    def needs_input(self) -> bool:
        return self.task.status.state == TaskState.input_required


class A2AConversation:
    """Stateful conversation wrapper around an A2A client.

    Maintains context_id and task_id across turns so callers never have to
    manage protocol-level identifiers manually.

    Typical flow:
        conv = A2AConversation(client)
        result = await conv.send("analyse this dataset")
        result = await conv.reply("focus on Q3 only")
        await conv.finish()

    For in-flight interrupts (update), the prior send() must be running
    concurrently (e.g. via asyncio.create_task) so the task is WORKING:
        task = asyncio.create_task(conv.send("long running task"))
        await conv.update("also consider this new requirement")
    """

    def __init__(self, client: BaseClient) -> None:
        self._client = client
        self._context_id: str | None = None
        self._last_task: Task | None = None

    @property
    def context_id(self) -> str | None:
        return self._context_id

    @property
    def last_task(self) -> Task | None:
        return self._last_task

    @property
    def needs_input(self) -> bool:
        return (
            self._last_task is not None
            and self._last_task.status.state == TaskState.input_required
        )

    async def send(self, text: str) -> ConversationResult:
        """Start a new task in this conversation.

        Carries the existing context_id forward if one exists, linking
        this task to the ongoing conversation.
        """
        msg = _make_message(text, context_id=self._context_id)
        return await self._execute(msg)

    async def reply(
        self,
        text: str,
        reference_task_ids: list[str] | None = None,
    ) -> ConversationResult:
        """Continue the current task.

        Works for both INPUT_REQUIRED responses and post-completion refinement.
        Sends with task_id + context_id so the server associates this message
        with the existing task.

        Args:
            text: The follow-up message text.
            reference_task_ids: Optional list of other task IDs to reference
                for additional context (e.g. results from a prior task).
        """
        if self._last_task is None:
            raise RuntimeError("No active task. Use send() first.")
        msg = _make_message(
            text,
            task_id=self._last_task.id,
            context_id=self._context_id,
            reference_task_ids=reference_task_ids,
        )
        return await self._execute(msg)

    async def update(self, text: str) -> ConversationResult:
        """Interrupt a WORKING task with new requirements.

        The server will cancel current processing and restart with the updated
        context. Intended for use while a prior send() is running concurrently.

        Returns the server's response after restarting (typically INPUT_REQUIRED).
        """
        if self._last_task is None:
            raise RuntimeError("No active task. Use send() first.")
        msg = _make_message(
            text,
            task_id=self._last_task.id,
            context_id=self._context_id,
            metadata={METADATA_NS: {"type": MSG_TYPE_UPDATE}},
        )
        return await self._execute(msg)

    async def finish(self, text: str | None = None) -> ConversationResult:
        """Signal that the task is complete.

        Sends a finish signal to the server which transitions the task to
        COMPLETED. The client owns task termination — servers built with
        DialogueAgent never self-terminate.
        """
        if self._last_task is None:
            raise RuntimeError("No active task. Use send() first.")
        msg = _make_message(
            text or "",
            task_id=self._last_task.id,
            context_id=self._context_id,
            metadata={METADATA_NS: {"type": MSG_TYPE_FINISH}},
        )
        return await self._execute(msg)

    async def _execute(self, message: Message) -> ConversationResult:
        final_task: Task | None = None
        async for event in self._client.send_message(message):
            if isinstance(event, tuple):
                task, _ = event
                final_task = task

        if final_task is None:
            raise RuntimeError("No task returned from agent.")

        if final_task.context_id:
            self._context_id = final_task.context_id
        self._last_task = final_task

        return ConversationResult(task=final_task, text=_extract_text(final_task))


def _make_message(
    text: str,
    task_id: str | None = None,
    context_id: str | None = None,
    reference_task_ids: list[str] | None = None,
    metadata: dict | None = None,
) -> Message:
    return Message(
        message_id=str(uuid4()),
        role=Role.user,
        parts=[Part(root=TextPart(text=text))],
        task_id=task_id,
        context_id=context_id,
        reference_task_ids=reference_task_ids,
        metadata=metadata,
    )


def _extract_text(task: Task) -> str | None:
    if not task.status.message:
        return None
    for part in task.status.message.parts:
        if hasattr(part.root, "text"):
            return part.root.text
    return None
