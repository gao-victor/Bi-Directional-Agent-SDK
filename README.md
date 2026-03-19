# Bi-Directional Agent SDK

A Python SDK built on top of [Google's A2A protocol](https://github.com/google/a2a) that abstracts multi-turn agent dialogue into a clean, ergonomic API.

## What this is

A2A supports multi-turn conversations between agents via `contextId` and `taskId` threading, but managing these identifiers — and knowing when and how to use them — is left entirely to the developer. This SDK wraps that complexity so both client and server implementations think in terms of conversational turns, not protocol mechanics.

Key design decisions:
- **Client-owned lifecycle** — servers always respond `INPUT_REQUIRED`. The client explicitly calls `finish()` when the task is done.
- **Interrupt support** — a running task can be cancelled mid-execution and restarted with updated requirements, analogous to interrupting an AI agent with new input.
- **No new transport** — built entirely on standard A2A request-response. The dialogue pattern is functionally bidirectional; no WebSocket required.

## Components

### Client — `A2AConversation`

Wraps an A2A `BaseClient` and maintains `context_id` / `task_id` state across turns.

```python
from conversation import A2AConversation

conv = A2AConversation(client)

# Start a new task
result = await conv.send("Analyse this dataset and summarise findings")

# Continue after INPUT_REQUIRED, or refine an existing task
result = await conv.reply("Focus on Q3 data only")

# Reference results from a prior task for cross-task context
result = await conv.reply("Compare with last quarter", reference_task_ids=["task-abc"])

# Signal the task is complete — server transitions to COMPLETED
await conv.finish()
```

For in-flight interrupts, run the initial `send()` concurrently and call `update()` with new requirements:

```python
import asyncio

task = asyncio.create_task(conv.send("Run a long analysis"))

# New requirement arrives before the agent finishes
result = await conv.update("Also include regional breakdown")

# Continue from the restarted agent's response
result = await conv.reply("Confirmed, proceed")
await conv.finish()
```

### Server — `DialogueAgent`

Abstract base class implementing `AgentExecutor`. Subclass it and implement `handle()`.

```python
from agent import DialogueAgent, DialogueContext

class MyAgent(DialogueAgent):
    async def handle(self, ctx: DialogueContext) -> str:
        # ctx.message     — current user input
        # ctx.history     — full message history for this task
        # ctx.is_update   — True if this turn interrupted a running execution
        response = await my_llm.call(ctx.history, ctx.message)
        return response
```

The agent never self-terminates. It always returns a string which the SDK sends back as `INPUT_REQUIRED`. The client controls when the task ends via `finish()`.

If an `update()` arrives mid-execution, `handle()` receives a `CancelledError` at its next `await` point and the SDK restarts it with the updated context. No special handling needed in `handle()`.

### Server — `DialogueRequestHandler`

Drop-in replacement for A2A's `DefaultRequestHandler`. Adds interrupt support for `update()` messages.

```python
from a2a.server.tasks import InMemoryTaskStore
from handler import DialogueRequestHandler

handler = DialogueRequestHandler(
    agent_executor=MyAgent(),
    task_store=InMemoryTaskStore(),
)
```

Use this handler anywhere `DefaultRequestHandler` is accepted.

## Protocol conventions

This SDK adds a metadata namespace `bi_a2a` on `Message.metadata` for control signals:

| Signal | `metadata` | Behaviour |
|--------|-----------|-----------|
| Normal turn | none | Agent processes, responds `INPUT_REQUIRED` |
| Update/interrupt | `{"bi_a2a": {"type": "update"}}` | Running execution cancelled, restarted |
| Finish | `{"bi_a2a": {"type": "finish"}}` | Agent responds `COMPLETED` |

These are invisible to any A2A implementation that doesn't use this SDK.

## Requirements

- Python 3.11+
- `a2a` (Google A2A Python SDK)
