from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class IssueCategory(str, Enum):
    DELIVERY    = "delivery"
    REFUND      = "refund"
    TECHNICAL   = "technical"
    BILLING     = "billing"
    ACCOUNT     = "account"
    PRODUCT_INFO= "product_info"
    COMPLAINT   = "complaint"
    OTHER       = "other"


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL  = "neutral"
    NEGATIVE = "negative"
    ANGRY    = "angry"


class Priority(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class AgentStatus(str, Enum):
    PROCESSING = "processing"
    RESOLVED   = "resolved"
    ESCALATED  = "escalated"
    NEEDS_INFO = "needs_info"


# ── Shared LangGraph state ──────────────────────────────────────────────────
class AgentState(BaseModel):
    customer_message:          str                   = ""
    conversation_id:           str                   = ""
    turn_count:                int                   = 0
    # understand node
    intent_summary:            str                   = ""
    extracted_entities:        Dict[str, Any]        = Field(default_factory=dict)
    # classify node
    issue_category:            Optional[IssueCategory]   = None
    classification_confidence: float                 = 0.0
    sentiment:                 Optional[SentimentLabel]  = None
    priority:                  Optional[Priority]    = None
    # routing
    routed_to:                 str                   = ""
    # handler node
    draft_response:            str                   = ""
    resolution_steps:          List[str]             = Field(default_factory=list)
    requires_escalation:       bool                  = False
    escalation_reason:         str                   = ""
    # final
    final_response:            str                   = ""
    status:                    AgentStatus           = AgentStatus.PROCESSING
    # audit
    node_trace:                List[str]             = Field(default_factory=list)
    processing_time_ms:        float                 = 0.0
    timestamp:                 str                   = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ── API models ──────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:         str            = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str]  = None


class ChatResponse(BaseModel):
    conversation_id:   str
    response:          str
    category:          IssueCategory
    sentiment:         SentimentLabel
    priority:          Priority
    confidence:        float
    status:            AgentStatus
    routed_to:         str
    escalated:         bool
    escalation_reason: Optional[str]  = None
    resolution_steps:  List[str]      = Field(default_factory=list)
    node_trace:        List[str]      = Field(default_factory=list)
    processing_time_ms:float
    timestamp:         str


class HealthResponse(BaseModel):
    status:       str
    llm_provider: str
    model:        str
    version:      str = "1.0.0"
