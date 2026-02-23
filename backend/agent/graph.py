"""
agent/graph.py  —  Build and cache the compiled LangGraph StateGraph.
"""
import logging
import sys
import os

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from langgraph.graph import StateGraph, END
from models.schemas import AgentState
from agent.nodes import (
    understand_message, classify_issue, route_issue,
    delivery_handler, refund_handler, technical_handler,
    billing_handler, general_handler,
    generate_response, escalate_to_human, finalize,
)

logger = logging.getLogger("agent.graph")


def decide_handler(state: AgentState) -> str:
    valid = {"delivery_handler","refund_handler","technical_handler",
             "billing_handler","general_handler"}
    h = state.routed_to
    return h if h in valid else "general_handler"


def decide_escalation(state: AgentState) -> str:
    return "escalate_to_human" if state.requires_escalation else "finalize"


def build_graph():
    wf = StateGraph(AgentState)

    # nodes
    wf.add_node("understand_message",  understand_message)
    wf.add_node("classify_issue",      classify_issue)
    wf.add_node("route_issue",         route_issue)
    wf.add_node("delivery_handler",    delivery_handler)
    wf.add_node("refund_handler",      refund_handler)
    wf.add_node("technical_handler",   technical_handler)
    wf.add_node("billing_handler",     billing_handler)
    wf.add_node("general_handler",     general_handler)
    wf.add_node("generate_response",   generate_response)
    wf.add_node("escalate_to_human",   escalate_to_human)
    wf.add_node("finalize",            finalize)

    # linear edges
    wf.set_entry_point("understand_message")
    wf.add_edge("understand_message", "classify_issue")
    wf.add_edge("classify_issue",     "route_issue")

    # conditional: which domain handler?
    wf.add_conditional_edges("route_issue", decide_handler, {
        "delivery_handler":  "delivery_handler",
        "refund_handler":    "refund_handler",
        "technical_handler": "technical_handler",
        "billing_handler":   "billing_handler",
        "general_handler":   "general_handler",
    })

    # all handlers → generate_response
    for h in ["delivery_handler","refund_handler","technical_handler",
              "billing_handler","general_handler"]:
        wf.add_edge(h, "generate_response")

    # conditional: escalate or finalize?
    wf.add_conditional_edges("generate_response", decide_escalation, {
        "escalate_to_human": "escalate_to_human",
        "finalize":          "finalize",
    })

    wf.add_edge("escalate_to_human", END)
    wf.add_edge("finalize",          END)

    compiled = wf.compile()
    logger.info("LangGraph compiled OK")
    return compiled


_GRAPH = None

def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH
