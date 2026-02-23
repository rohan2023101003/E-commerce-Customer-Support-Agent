"""
agent/nodes.py  —  Every LangGraph node lives here.

Flow:
  understand_message → classify_issue → route_issue
    → [delivery|refund|technical|billing|general]_handler
    → generate_response
    → [escalate_to_human | finalize]
"""
import json
import logging
import sys
import os

# Guarantee backend/ is on sys.path when this module is imported directly
_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from typing import Any, Dict
from langchain_core.messages import HumanMessage, SystemMessage
from models.schemas import AgentState, IssueCategory, SentimentLabel, Priority, AgentStatus
from utils.llm_factory import create_llm
from config import get_settings

logger = logging.getLogger("agent.nodes")
settings = get_settings()


# ── helpers ────────────────────────────────────────────────────────────────

def _parse_json(raw: str) -> dict:
    """Strip markdown fences and parse JSON; return {} on failure."""
    try:
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        return json.loads(raw.strip())
    except Exception:
        return {}


def _trace(state: AgentState, name: str) -> list:
    return state.node_trace + [name]


# ── Node 1 ─────────────────────────────────────────────────────────────────

def understand_message(state: AgentState) -> Dict[str, Any]:
    """Extract intent summary and key entities from the customer message."""
    logger.info(f"[understand] {state.customer_message[:80]}")
    llm = create_llm(temperature=0.1)

    prompt = """Analyse the customer support message and return ONLY valid JSON:
{
  "intent_summary": "one sentence – what does the customer want?",
  "entities": {
    "order_id": "order ID or null",
    "product":  "product name or null",
    "date":     "any date mentioned or null",
    "amount":   "any monetary amount or null",
    "other":    "any other key detail or null"
  }
}"""
    resp = llm.invoke([SystemMessage(content=prompt),
                       HumanMessage(content=state.customer_message)])
    data = _parse_json(resp.content)

    return {
        "intent_summary":     data.get("intent_summary", state.customer_message),
        "extracted_entities": data.get("entities", {}),
        "node_trace":         _trace(state, "understand_message"),
        "turn_count":         state.turn_count + 1,
    }


# ── Node 2 ─────────────────────────────────────────────────────────────────

def classify_issue(state: AgentState) -> Dict[str, Any]:
    """Classify category, sentiment, priority, and confidence."""
    logger.info(f"[classify] {state.intent_summary[:80]}")
    llm = create_llm(temperature=0.0)

    cats  = [c.value for c in IssueCategory]
    sents = [s.value for s in SentimentLabel]
    pris  = [p.value for p in Priority]

    prompt = f"""You are a customer-support classifier.
Categories : {cats}
Sentiments : {sents}
Priorities : {pris}

Priority rules:
- critical : legal threat / fraud / data breach / very angry repeat escalation
- high     : angry customer / financial loss / urgent
- medium   : frustrated but calm / standard issue
- low      : neutral / general inquiry

Return ONLY valid JSON:
{{
  "category":   "<one category>",
  "confidence": <0.0–1.0>,
  "sentiment":  "<one sentiment>",
  "priority":   "<one priority>"
}}"""

    resp = llm.invoke([SystemMessage(content=prompt),
                       HumanMessage(content=f"Message: {state.customer_message}\nIntent: {state.intent_summary}")])
    data = _parse_json(resp.content)

    def safe(enum_cls, val, default):
        try:    return enum_cls(val)
        except: return default

    return {
        "issue_category":            safe(IssueCategory,  data.get("category"),  IssueCategory.OTHER),
        "classification_confidence": float(data.get("confidence", 0.5)),
        "sentiment":                 safe(SentimentLabel, data.get("sentiment"), SentimentLabel.NEUTRAL),
        "priority":                  safe(Priority,       data.get("priority"),  Priority.MEDIUM),
        "node_trace":                _trace(state, "classify_issue"),
    }


# ── Node 3 ─────────────────────────────────────────────────────────────────

def route_issue(state: AgentState) -> Dict[str, Any]:
    """Pure logic: map category → handler name."""
    mapping = {
        IssueCategory.DELIVERY:     "delivery_handler",
        IssueCategory.REFUND:       "refund_handler",
        IssueCategory.TECHNICAL:    "technical_handler",
        IssueCategory.BILLING:      "billing_handler",
        IssueCategory.ACCOUNT:      "billing_handler",
        IssueCategory.PRODUCT_INFO: "general_handler",
        IssueCategory.COMPLAINT:    "general_handler",
        IssueCategory.OTHER:        "general_handler",
    }
    handler = mapping.get(state.issue_category, "general_handler")
    logger.info(f"[route] {state.issue_category} → {handler}")
    return {
        "routed_to":  handler,
        "node_trace": _trace(state, f"route_issue→{handler}"),
    }


# ── Nodes 4a–4e (shared logic) ─────────────────────────────────────────────

def _handler(state: AgentState, domain: str, policy: str) -> Dict[str, Any]:
    llm = create_llm(temperature=0.4)
    entities = json.dumps(state.extracted_entities, indent=2)

    prompt = f"""You are a {domain} support specialist.
Customer intent : {state.intent_summary}
Extracted info  : {entities}
Sentiment       : {state.sentiment}
Priority        : {state.priority}

Company policy:
{policy}

Return ONLY valid JSON:
{{
  "draft_response":      "empathetic, professional reply (2–3 paragraphs)",
  "resolution_steps":   ["step 1", "step 2", "step 3"],
  "requires_escalation": false,
  "escalation_reason":  ""
}}
Set requires_escalation=true only for fraud, legal threat, or data breach."""

    resp = llm.invoke([SystemMessage(content=prompt),
                       HumanMessage(content=state.customer_message)])
    data = _parse_json(resp.content)

    # Safety net: auto-escalate critical + angry with low confidence
    if (state.priority == Priority.CRITICAL and
            state.sentiment == SentimentLabel.ANGRY and
            state.classification_confidence < settings.escalation_confidence_threshold):
        data["requires_escalation"] = True
        data["escalation_reason"]   = "Auto: critical priority + angry + low confidence"

    return {
        "draft_response":      data.get("draft_response", "Thank you for reaching out. We are looking into your issue."),
        "resolution_steps":    data.get("resolution_steps", []),
        "requires_escalation": data.get("requires_escalation", False),
        "escalation_reason":   data.get("escalation_reason", ""),
        "node_trace":          _trace(state, f"{domain.split()[0]}_handler"),
    }


def delivery_handler(state: AgentState) -> Dict[str, Any]:
    return _handler(state, "delivery", """
- Standard delivery: 5–7 business days
- Express: 1–2 business days
- Delays >7 days: 10% discount on next order
- Delays >10 days: priority investigation + free re-ship if lost
- Track at: track.example.com using order ID""")


def refund_handler(state: AgentState) -> Dict[str, Any]:
    return _handler(state, "refund", """
- Refund window: 30 days from purchase
- Processing time: 5–10 business days to original payment method
- Defective/wrong items: full refund + free return label
- Digital products: refund within 48 hours of purchase only
- Partial refunds available for used items""")


def technical_handler(state: AgentState) -> Dict[str, Any]:
    return _handler(state, "technical support", """
- Collect: device type, OS version, app version
- Standard steps: clear cache → reinstall → check status.example.com
- Data loss or security breach: escalate immediately to Tier 2
- Persistent bugs: log ticket, ETA within 48 hours""")


def billing_handler(state: AgentState) -> Dict[str, Any]:
    return _handler(state, "billing and account", """
- Billing cycle: 1st of each month
- Duplicate charges: refund within 3 business days
- Disputes must be raised within 60 days of charge
- Subscription cancellation: immediate, no prorated refund
- Invoices available for last 12 months""")


def general_handler(state: AgentState) -> Dict[str, Any]:
    return _handler(state, "general support", """
- Listen, empathise, then offer solutions
- For product info: provide accurate details, do not guess
- Log all issues for follow-up
- Offer specialist connection if needed""")


# ── Node 5 ─────────────────────────────────────────────────────────────────

def generate_response(state: AgentState) -> Dict[str, Any]:
    """Polish the draft into a final customer-facing message."""
    logger.info("[generate] Polishing response...")
    llm = create_llm(temperature=0.5)

    tones = {
        SentimentLabel.ANGRY:    "extra empathetic — acknowledge frustration first, be concise",
        SentimentLabel.NEGATIVE: "empathetic and reassuring — lead with apology, focus on solution",
        SentimentLabel.NEUTRAL:  "professional, clear, and helpful",
        SentimentLabel.POSITIVE: "warm and friendly — match their positive energy",
    }
    tone = tones.get(state.sentiment, "professional and helpful")

    prompt = f"""Polish this draft into a final customer-facing reply.
Tone: {tone}
Rules: 2–4 paragraphs max · end with a next step · no internal notes · no JSON.
Just return the plain text reply."""

    content = f"Draft:\n{state.draft_response}\n\nResolution steps:\n" + \
              "\n".join(f"- {s}" for s in state.resolution_steps)

    resp = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=content)])
    return {
        "final_response": resp.content.strip(),
        "node_trace":     _trace(state, "generate_response"),
    }


# ── Node 6a ────────────────────────────────────────────────────────────────

def escalate_to_human(state: AgentState) -> Dict[str, Any]:
    """Generate escalation message for customer and handoff summary for agent."""
    logger.warning(f"[escalate] conv={state.conversation_id}")
    llm = create_llm(temperature=0.3)

    prompt = """Generate an escalation handoff. Return ONLY valid JSON:
{
  "customer_message": "compassionate message telling customer a senior specialist will contact them",
  "agent_summary":    "internal 2–3 sentence summary for the human agent"
}"""
    content = (f"Issue: {state.intent_summary}\n"
               f"Category: {state.issue_category}\nSentiment: {state.sentiment}\n"
               f"Priority: {state.priority}\nReason: {state.escalation_reason}")

    resp = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=content)])
    data = _parse_json(resp.content)

    return {
        "final_response": data.get("customer_message",
            "A senior specialist will contact you within 2 hours. We're sorry for the inconvenience."),
        "status":     AgentStatus.ESCALATED,
        "node_trace": _trace(state, "escalate_to_human"),
    }


# ── Node 6b ────────────────────────────────────────────────────────────────

def finalize(state: AgentState) -> Dict[str, Any]:
    logger.info(f"[finalize] conv={state.conversation_id} resolved")
    return {"status": AgentStatus.RESOLVED, "node_trace": _trace(state, "finalize")}
