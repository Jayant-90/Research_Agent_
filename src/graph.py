from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import (
    ai_review_node,
    final_report_node,
    human_feedback_node,
    research_planning_node,
    research_writing_node,
)
from state import ResearchState

MAX_REVISIONS = 3


def route_after_ai_review(state: ResearchState) -> str:
    """Choose the next node after the AI review.

    Returns a key used by the conditional edge:
    - human_feedback: the draft is good enough, or the rewrite limit was hit
    - research_writing: the draft needs another automatic revision
    """
    if state.get("is_quality_approved") is True:
        return "human_feedback"
    revision_count = int(state.get("revision_count", 0))
    if revision_count >= MAX_REVISIONS:
        return "human_feedback"
    return "research_writing"


def route_after_human_feedback(state: ResearchState) -> str:
    """Choose the next node after the person responds.
    Returns a key used by the conditional edge:
    - final_report: the person approved the draft
    - research_writing: the person asked for changes
    """
    if state.get("human_approved") is True:
        return "final_report"
    return "research_writing"


def build_research_graph():
    """Create the research workflow and attach an in-memory checkpointer.

    MemorySaver stores checkpoints in RAM. That is enough for this local
    teaching app. The saved checkpoint is what lets human review pause the
    graph and resume it later. A production app would use a database
    checkpointer instead, because RAM is cleared when the app stops.
    """
    builder = StateGraph(ResearchState)

    builder.add_node("research_planning", research_planning_node)
    builder.add_node("research_writing", research_writing_node)
    builder.add_node("ai_review", ai_review_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_node("final_report", final_report_node)

    builder.add_edge(START, "research_planning")
    builder.add_edge("research_planning", "research_writing")
    builder.add_edge("research_writing", "ai_review")

    builder.add_conditional_edges(
        "ai_review",
        route_after_ai_review,
        {
            "research_writing": "research_writing",
            "human_feedback": "human_feedback",
        },
    )
    builder.add_conditional_edges(
        "human_feedback",
        route_after_human_feedback,
        {
            "research_writing": "research_writing",
            "final_report": "final_report",
        },
    )
    builder.add_edge("final_report", END)
    return builder.compile(checkpointer=MemorySaver())
