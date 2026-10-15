"""Keeps per-call prompts small.

On Groq's free tier a prompt over 8k tokens can never succeed, and every
token counts against an 8k tokens/minute budget. Passing each specialist
the whole shared message history (every other specialist's tool calls and
raw search results) is what pushed prompts over the limit, so each agent
gets only the user's requests plus its own tool loop.
"""

from typing import Iterable, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

MAX_TOOL_RESULT_CHARS = 1500
MAX_PREVIOUS_PLAN_CHARS = 2500
PLAN_MESSAGE_NAME = "plan"


def _truncate(text: str, limit: int) -> str:
    text = text if isinstance(text, str) else str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def compact_tool_results(messages: Iterable[BaseMessage], limit: int = MAX_TOOL_RESULT_CHARS) -> List[BaseMessage]:
    """Copies messages, truncating long tool results (search dumps)."""
    out = []
    for m in messages:
        if isinstance(m, ToolMessage) and len(str(m.content)) > limit:
            m = m.model_copy(update={"content": _truncate(m.content, limit)})
        out.append(m)
    return out


def specialist_view(messages: Iterable[BaseMessage], agent_name: str) -> List[BaseMessage]:
    """The slice of shared history one specialist needs:

    - every user request (so follow-ups like "make day 3 cheaper" work),
    - the most recent final plan, truncated (context for follow-ups),
    - this agent's own AI turns and the tool results answering them.
    """
    messages = list(messages)
    own_call_ids = {
        tc["id"]
        for m in messages
        if isinstance(m, AIMessage) and m.name == agent_name
        for tc in (m.tool_calls or [])
    }
    last_plan = next(
        (i for i in range(len(messages) - 1, -1, -1)
         if isinstance(messages[i], AIMessage) and messages[i].name == PLAN_MESSAGE_NAME),
        None,
    )

    view = []
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            view.append(m)
        elif i == last_plan:
            view.append(m.model_copy(update={
                "content": "Previous plan (for reference):\n" + _truncate(m.content, MAX_PREVIOUS_PLAN_CHARS)
            }))
        elif isinstance(m, AIMessage) and m.name == agent_name:
            view.append(m)
        elif isinstance(m, ToolMessage) and m.tool_call_id in own_call_ids:
            view.append(m)

    return compact_tool_results(view)


def latest_user_request(messages: Iterable[BaseMessage]) -> str:
    for m in reversed(list(messages)):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""
