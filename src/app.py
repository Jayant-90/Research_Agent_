import os
import uuid

import streamlit as st

st.set_page_config(
    page_title="AI Research & Report Generator",
    page_icon="📝",
    layout="wide",
)

try:
    from graph import MAX_REVISIONS, build_research_graph
    from langgraph.types import Command
    from nodes import (
        QUALITY_APPROVAL_THRESHOLD,
        api_key_error,
        configured_model_name,
        load_project_env,
    )
except ModuleNotFoundError as exc:
    st.title("AI Research & Report Generator")
    st.error(
        f"A required package is missing: {exc.name}. "
        "Open a terminal in the ai-research-agent folder and run: "
        "pip install -r requirements.txt"
    )
    st.stop()


# These labels appear in the progress row. The keys match the node names in graph.py.
STAGE_LABELS = {
    "research_planning": "Research Planning",
    "research_writing": "Report Writing",
    "ai_review": "AI Review",
    "human_feedback": "Human Review",
    "final_report": "Final Report",
}
STAGE_ORDER = [
    "Research Planning",
    "Report Writing",
    "AI Review",
    "Human Review",
    "Final Report",
]

# A second safety cap. MAX_REVISIONS in graph.py is the rule students should
# edit. This limit only stops a broken graph from looping without an end.
RECURSION_LIMIT = 80


def initial_state(topic: str) -> dict:
    """Build the state dictionary for a brand-new research topic."""
    return {
        "topic": topic,
        "research_plan": [],
        "draft_report": "",
        "review_feedback": "",
        "quality_score": 0,
        "is_quality_approved": False,
        "human_feedback": "",
        "human_approved": False,
        "revision_count": 0,
        "final_report": "",
    }


def init_session_state() -> None:
    """Create the values Streamlit should remember between reruns."""
    defaults = {
        "thread_id": "",
        "status": "idle",
        "topic": "",
        "workflow_state": {},
        "activity_log": [],
        "current_stage": "",
        "pause_message": "",
        "error_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_graph():
    """Return one compiled graph for this browser session.

    Streamlit runs this script again after every button click. The checkpointer
    lives inside the compiled graph. If we built a new graph on every rerun,
    the saved checkpoint would disappear and human review could not continue.
    """
    if "graph" not in st.session_state:
        st.session_state.graph = build_research_graph()
    return st.session_state.graph


def make_config(thread_id: str) -> dict:
    """Point LangGraph at the checkpoint for one research session.

    thread_id is the name of the saved state. Resume must use the same id.
    A new id would start an empty session instead of continuing the paused one.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }


def reset_workflow() -> None:
    """Clear the current research and return to the topic form.

    The compiled graph is kept so its checkpointer object stays available.
    The next topic gets a new thread_id, so it does not reuse old state.
    """
    graph = st.session_state.get("graph")
    st.session_state.clear()
    if graph is not None:
        st.session_state.graph = graph
    init_session_state()


def remember_stage(label: str) -> None:
    """Append one finished step to the activity log shown on the page."""
    activity_log = list(st.session_state.activity_log)
    activity_log.append(label)
    st.session_state.activity_log = activity_log
    if label in STAGE_ORDER:
        st.session_state.current_stage = label


def snapshot_interrupts(snapshot) -> list:
    """Collect pause signals stored on a graph snapshot.

    Depending on the LangGraph version, interrupts are exposed on the snapshot
    itself or on the paused task. Checking both keeps human review working.
    """
    found = list(getattr(snapshot, "interrupts", ()) or ())
    if found:
        return found

    for task in getattr(snapshot, "tasks", ()) or ():
        found.extend(list(getattr(task, "interrupts", ()) or ()))
    return found


def message_from_interrupt(value) -> str:
    """Read the short pause message from an interrupt payload."""
    if isinstance(value, dict):
        return str(value.get("message", "")).strip()
    if isinstance(value, str):
        return value.strip()
    return ""


def message_from_chunk(chunk: dict) -> str:
    """Read a pause message from a stream update, when that update is an interrupt."""
    raw = chunk.get("__interrupt__")
    if not raw:
        return ""
    first = raw[0]
    value = getattr(first, "value", first)
    return message_from_interrupt(value)


def read_workflow_state(graph, config: dict) -> dict:
    """Load the saved state after a run pauses or finishes."""
    snapshot = graph.get_state(config)
    values = getattr(snapshot, "values", {}) or {}
    return dict(values)


def run_until_pause(graph, graph_input, config: dict, status_label: str) -> str:
    """Run the graph until it pauses for a person or reaches the final report.

    stream_mode="updates" yields one dictionary per finished node. The key is
    the node name and the value is the part of state that node changed.
    When human_feedback_node calls interrupt(), the stream also yields a
    special "__interrupt__" update and then stops.
    """
    saw_interrupt = False
    with st.status(status_label, expanded=True) as status_box:
        try:
            status_box.write("Each finished step will appear below.")
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue

                if "__interrupt__" in chunk:
                    saw_interrupt = True
                    pause_message = message_from_chunk(chunk)
                    if pause_message:
                        st.session_state.pause_message = pause_message
                    status_box.write("Paused for human review.")
                    continue

                for node_name in chunk:
                    label = STAGE_LABELS.get(node_name)
                    if label is None:
                        continue
                    # The human node finishing means the decision was saved.
                    # The pause itself is recorded separately below.
                    if node_name == "human_feedback":
                        remember_stage("Human decision recorded")
                    else:
                        remember_stage(label)
                    status_box.write(f"Completed: {label}")

            snapshot = graph.get_state(config)
            st.session_state.workflow_state = dict(getattr(snapshot, "values", {}) or {})
            paused = saw_interrupt or bool(snapshot_interrupts(snapshot))

            if paused:
                if not st.session_state.pause_message:
                    interrupts = snapshot_interrupts(snapshot)
                    if interrupts:
                        value = getattr(interrupts[0], "value", "")
                        st.session_state.pause_message = message_from_interrupt(value)
                st.session_state.current_stage = "Human Review"
                remember_stage("Waiting for human review")
                status_box.update(label="Waiting for your review", state="complete")
                return "human_review"

            if st.session_state.workflow_state.get("final_report"):
                st.session_state.current_stage = "Final Report"
                status_box.update(label="Final report is ready", state="complete")
                return "complete"

            status_box.update(label="The graph stopped early", state="error")
            raise RuntimeError(
                "The workflow ended before creating a final report and before "
                "asking for human review. Please start again."
            )
        except Exception:
            status_box.update(label="The workflow stopped because of an error", state="error")
            try:
                st.session_state.workflow_state = read_workflow_state(graph, config)
            except Exception:
                # Keep the original error if the checkpoint cannot be read.
                pass
            raise


def start_research(topic: str) -> None:
    """Start a new research run from the planning node."""
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Please enter a research topic.")

    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    st.session_state.topic = clean_topic
    st.session_state.activity_log = []
    st.session_state.current_stage = "Research Planning"
    st.session_state.pause_message = ""
    st.session_state.error_message = ""
    st.session_state.workflow_state = initial_state(clean_topic)

    graph = get_graph()
    config = make_config(thread_id)
    st.session_state.status = run_until_pause(
        graph,
        initial_state(clean_topic),
        config,
        "Working through the research graph...",
    )


def resume_research(approved: bool, feedback: str) -> None:
    """Continue the paused graph with the person's decision.

    Command(resume=...) becomes the return value of interrupt() inside
    human_feedback_node. Passing the original topic again would treat this
    as a new request. We pass only the decision, plus the same thread_id.
    """
    if not st.session_state.thread_id:
        raise ValueError("There is no paused research session to resume.")

    graph = get_graph()
    config = make_config(st.session_state.thread_id)
    decision = {"approved": approved, "feedback": feedback}
    label = "Creating the final report..." if approved else "Revising the report..."
    st.session_state.status = run_until_pause(
        graph,
        Command(resume=decision),
        config,
        label,
    )


def friendly_error(exc: Exception) -> str:
    """Turn a Python exception into a short message for the page."""
    text = str(exc).strip() or "Unknown error."
    api_key = (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )
    if api_key and api_key in text:
        text = text.replace(api_key, "[hidden]")

    name = type(exc).__name__
    if isinstance(exc, ValueError):
        return text
    if "Authentication" in name or "401" in text:
        return "Gemini rejected the API key. Check GEMINI_API_KEY in the .env file."
    if "NotFound" in name or "model_not_found" in text or "does not exist" in text.lower():
        return (
            "Gemini did not accept the model name. "
            "Check GEMINI_MODEL in the .env file."
        )
    if "RateLimit" in name or "429" in text:
        return "The Gemini rate limit was reached. Wait a moment, then try again."
    if "503" in text or "UNAVAILABLE" in text:
        return (
            "Gemini is temporarily unavailable because of high demand. "
            "Wait a minute, then try again."
        )
    if "Timeout" in name or "timed out" in text.lower():
        return "The Gemini request timed out. Check your connection and try again."
    if "API" in name or "Gemini" in name:
        return f"The Gemini request failed. {text}"
    return f"The workflow could not finish. {text}"


def report_file_name(topic: str) -> str:
    """Build a plain Markdown file name from the research topic."""
    letters = []
    for character in topic.lower():
        if character.isalnum():
            letters.append(character)
        else:
            letters.append("-")

    slug = "".join(letters).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug[:50].strip("-")
    if not slug:
        slug = "research-report"
    return f"{slug}.md"


def show_intro() -> None:
    """Show the title, short description, and fact-checking notice."""
    st.title("AI Research & Report Generator")
    st.write(
        "Enter a topic. The app builds a research plan, writes a report, "
        "reviews the draft, and then asks you to approve it or request changes. "
        "LangGraph runs those steps as a graph."
    )
    st.info(
        "The report is generated by a language model from its general knowledge. "
        "This app does not search the web or look up papers. Please fact-check "
        "the result before you rely on it."
    )
    st.caption(f"Model: {configured_model_name()}")


def show_progress(current_stage: str, finished: bool) -> None:
    """Show the five workflow stages and highlight the current one."""
    st.subheader("Workflow progress")
    current_index = STAGE_ORDER.index(current_stage) if current_stage in STAGE_ORDER else -1
    if finished:
        current_index = len(STAGE_ORDER)

    columns = st.columns(len(STAGE_ORDER))
    for index, (column, label) in enumerate(zip(columns, STAGE_ORDER)):
        with column:
            if index < current_index:
                st.success(label)
            elif index == current_index:
                st.info(label)
            else:
                st.write(label)

    if st.session_state.activity_log:
        path = " → ".join(st.session_state.activity_log)
        st.caption(f"Steps so far: {path}")


def show_research_plan(workflow_state: dict) -> None:
    """Show the subtopics when the planning step has produced them."""
    subtopics = workflow_state.get("research_plan") or []
    if not subtopics:
        return

    st.subheader("Research plan")
    for index, subtopic in enumerate(subtopics, start=1):
        st.write(f"{index}. {subtopic}")


def show_review(workflow_state: dict) -> None:
    """Show the score and comments from the AI review node."""
    score = int(workflow_state.get("quality_score") or 0)
    if score <= 0:
        return

    approved = bool(workflow_state.get("is_quality_approved"))
    revision_count = int(workflow_state.get("revision_count") or 0)

    st.subheader("AI review")
    score_column, decision_column, revision_column = st.columns(3)
    score_column.metric("Quality score", f"{score}/10")
    decision_column.metric("AI review", "Passed" if approved else "Needs work")
    revision_column.metric("Revision count", revision_count)

    if approved:
        st.success(
            f"The draft reached the approval threshold of {QUALITY_APPROVAL_THRESHOLD} out of 10."
        )
    elif revision_count >= MAX_REVISIONS:
        st.warning(
            f"The score is below {QUALITY_APPROVAL_THRESHOLD}, and the report has "
            f"already been drafted {revision_count} times. The automatic rewrite "
            "loop has stopped so you can approve this draft or request a change."
        )
    else:
        st.warning(
            f"The draft is below the approval threshold of {QUALITY_APPROVAL_THRESHOLD} out of 10."
        )

    st.write("AI review feedback")
    st.info(workflow_state.get("review_feedback", ""))

    human_feedback = str(workflow_state.get("human_feedback", "")).strip()
    if human_feedback:
        st.write("Latest request sent back to the writer")
        st.write(human_feedback)


def show_topic_form() -> None:
    """Collect the research topic and start the graph."""
    with st.form("start_form"):
        topic = st.text_area(
            "Research topic",
            placeholder="Impact of Generative AI on the Education Industry",
            height=120,
        )
        st.caption("Example: Impact of Generative AI on the Education Industry")
        started = st.form_submit_button("Start Research")

    if not started:
        return

    if not topic.strip():
        st.warning("Please enter a research topic before starting.")
        return

    try:
        start_research(topic)
    except Exception as exc:
        st.session_state.status = "error"
        st.session_state.error_message = friendly_error(exc)
    st.rerun()


def show_human_review(workflow_state: dict) -> None:
    """Show the draft and the approve / revise controls while the graph is paused."""
    st.subheader("Human review")
    if st.session_state.pause_message:
        st.write(st.session_state.pause_message)

    st.write("Current report")
    st.markdown(workflow_state.get("draft_report", ""))

    st.write("Feedback is used only when you request a revision.")
    with st.form("review_form"):
        feedback = st.text_area(
            "What should change?",
            height=140,
            placeholder="Example: Add a simple classroom example for each subtopic.",
        )
        approve_column, revise_column = st.columns(2)
        with approve_column:
            approve = st.form_submit_button("Approve Report")
        with revise_column:
            revise = st.form_submit_button("Request Revision")

    if not approve and not revise:
        return

    if revise and not feedback.strip():
        st.warning("Describe the changes you want, or click Approve Report.")
        return

    try:
        if approve:
            resume_research(approved=True, feedback="")
        else:
            resume_research(approved=False, feedback=feedback.strip())
    except Exception as exc:
        st.session_state.status = "error"
        st.session_state.error_message = friendly_error(exc)
    st.rerun()


def show_final_report(workflow_state: dict) -> None:
    """Show the approved report and the Markdown download button."""
    final_report = workflow_state.get("final_report", "")
    if not str(final_report).strip():
        st.error("The final report is empty. Please start a new topic.")
        return

    topic = workflow_state.get("topic") or st.session_state.topic
    revision_count = int(workflow_state.get("revision_count") or 0)

    st.subheader("Final report")
    st.write(f"Research topic: {topic}")
    st.write(f"Revision count: {revision_count}")
    st.success("The report is approved and ready to download.")
    st.download_button(
        label="Download Report",
        data=final_report,
        file_name=report_file_name(topic),
        mime="text/markdown",
    )
    st.markdown(final_report)


def show_error() -> None:
    """Show a workflow error and a way to begin again."""
    st.error(st.session_state.error_message or "The workflow could not finish.")
    if st.button("Start over"):
        reset_workflow()
        st.rerun()


def main() -> None:
    """Draw the page that matches the current workflow status.

    The graph runs only inside a button handler. On every other Streamlit
    rerun we redraw the saved topic, draft, and review. That is what keeps a
    refresh from starting the research over.
    """
    load_project_env()
    init_session_state()
    show_intro()

    key_problem = api_key_error()
    if key_problem:
        st.error(key_problem)
        st.stop()

    status = st.session_state.status
    finished = status == "complete"
    show_progress(st.session_state.current_stage, finished)

    if status == "idle":
        show_topic_form()
        return

    if status == "error":
        show_error()
        return

    workflow_state = st.session_state.workflow_state
    show_research_plan(workflow_state)
    show_review(workflow_state)

    if status == "human_review":
        show_human_review(workflow_state)
    elif status == "complete":
        show_final_report(workflow_state)

    if st.button("Start a new topic"):
        reset_workflow()
        st.rerun()


if __name__ == "__main__":
    main()
