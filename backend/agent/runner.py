"""
agent/runner.py  —  Single public function: run_agent()
"""
import time
import uuid
import logging
import sys
import os

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from typing import Optional
from datetime import datetime
from models.schemas import (
    AgentState, ChatResponse, AgentStatus,
    IssueCategory, SentimentLabel, Priority,
)
from agent.graph import get_graph

logger = logging.getLogger("agent.runner")


async def run_agent(message: str, conversation_id: Optional[str] = None) -> ChatResponse:
    if not conversation_id:
        conversation_id = str(uuid.uuid4())[:8].upper()

    logger.info(f"[runner] conv={conversation_id}  msg={message[:60]}...")
    initial = AgentState(customer_message=message, conversation_id=conversation_id)

    t0 = time.monotonic()
    try:
        raw = get_graph().invoke(initial.model_dump())
        ms  = (time.monotonic() - t0) * 1000
        s   = AgentState(**raw)

        return ChatResponse(
            conversation_id   = conversation_id,
            response          = s.final_response or s.draft_response,
            category          = s.issue_category or IssueCategory.OTHER,
            sentiment         = s.sentiment      or SentimentLabel.NEUTRAL,
            priority          = s.priority       or Priority.MEDIUM,
            confidence        = s.classification_confidence,
            status            = s.status,
            routed_to         = s.routed_to,
            escalated         = s.requires_escalation,
            escalation_reason = s.escalation_reason if s.requires_escalation else None,
            resolution_steps  = s.resolution_steps,
            node_trace        = s.node_trace,
            processing_time_ms= round(ms, 2),
            timestamp         = datetime.utcnow().isoformat(),
        )

    except Exception as exc:
        ms = (time.monotonic() - t0) * 1000
        logger.error(f"[runner] FAILED: {exc}", exc_info=True)
        return ChatResponse(
            conversation_id   = conversation_id,
            response          = "We encountered an issue. Please try again or contact us directly.",
            category          = IssueCategory.OTHER,
            sentiment         = SentimentLabel.NEUTRAL,
            priority          = Priority.HIGH,
            confidence        = 0.0,
            status            = AgentStatus.ESCALATED,
            routed_to         = "error",
            escalated         = True,
            escalation_reason = str(exc),
            resolution_steps  = [],
            node_trace        = ["error"],
            processing_time_ms= round(ms, 2),
            timestamp         = datetime.utcnow().isoformat(),
        )
