"""
Chainlit chat UI for the Ethical AI RAG assistant.

Run with: chainlit run app.py
"""

import chainlit as cl
from rag import query_stream, retrieve

WELCOME = """\
## Ethical AI Governance — Research Assistant

I'm trained on the five core papers from your systematic literature review and can answer questions using the **three-layer analytical framework**:

| Layer | Focus |
|-------|-------|
| **1 — Normative** | Ethical principles (fairness, transparency, accountability…) |
| **2 — Governance** | Regulation, oversight, policy instruments |
| **3 — Implementation** | Lifecycle auditing, sector-specific practice |

**Papers loaded:**
- Mittelstadt (2019) · Müller (2020) · Bublinger & Dinneen (2021)
- Resseguier & Rodrigues (2021) · Corrêa et al. (2022)

Ask anything — e.g. *"Why are AI ethics principles insufficient without governance?"*
"""


@cl.on_chat_start
async def on_start():
    # History stores plain Q&A pairs (no injected context — that's added fresh each turn)
    cl.user_session.set("history", [])
    await cl.Message(content=WELCOME).send()


@cl.on_message
async def on_message(message: cl.Message):
    history: list[dict] = cl.user_session.get("history")

    # Retrieve sources for the sidebar display
    chunks = retrieve(message.content)
    unique_sources = list(dict.fromkeys(c["source"].replace(".pdf", "") for c in chunks))

    # Stream Claude's response
    response_msg = cl.Message(content="")
    await response_msg.send()

    full_response = ""
    for token in query_stream(message.content, history):
        await response_msg.stream_token(token)
        full_response += token

    await response_msg.update()

    # Append plain (no-context) turns to history for multi-turn continuity
    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": full_response})

    # Keep last 10 turns to avoid context overflow
    cl.user_session.set("history", history[-20:])

    # Show which papers were consulted
    if unique_sources:
        source_line = "  ·  ".join(f"`{s}`" for s in unique_sources)
        await cl.Message(
            content=f"**Sources consulted:** {source_line}",
            author="RAG",
        ).send()
