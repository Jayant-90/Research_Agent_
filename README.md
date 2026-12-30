# AI Research & Report Generator

A small teaching project that builds a research report with LangGraph. You enter a topic. The app plans the report, writes a draft, reviews it, asks you to approve or request changes, and then creates a final Markdown report.

The code is intentionally simple. Each file has one job, and the graph is a short list of functions connected by edges.

## 1. Project overview

The application is a local Streamlit app. It uses a LangGraph workflow with five steps:

1. Plan the research.
2. Write a draft.
3. Review the draft with an AI reviewer.
4. Pause and ask a person to approve or request changes.
5. Write the final report after approval.

The language model writes from its general knowledge. It does not search the web. Treat the report as a learning draft and fact-check anything important.

## 2. Features

- Turns one topic into a plan of about 5 to 7 subtopics.
- Writes a beginner-friendly Markdown draft with headings, explanations, examples, and a conclusion.
- Scores the draft from 1 to 10 and sends it back for revision when the score is below 8.
- Stops the automatic rewrite loop after 3 drafts and asks a person to decide.
- Pauses with LangGraph `interrupt()` so a person can approve the draft or request changes.
- Resumes the same run with `Command(resume=...)` instead of starting over.
- Polishes an approved draft into a final report.
- Shows the result in Streamlit and downloads it as a Markdown file.

You can change the score threshold in `src/nodes.py` (`QUALITY_APPROVAL_THRESHOLD`) and the rewrite limit in `src/graph.py` (`MAX_REVISIONS`).

## 3. Technology stack

- Python 3.11 or newer
- LangGraph, for the workflow, conditional routing, checkpoints, and human review pause
- LangChain Google GenAI (`langchain-google-genai`), for the Gemini chat model
- Google Gemini API, for the model calls
- Streamlit, for the local web page
- python-dotenv, for reading `.env`

The model name and API key come from environment variables. They are not written in the Python files.

## 4. Project folder structure

```text
ai-research-agent/
├── src/
│   ├── app.py        # Streamlit page and resume buttons
│   ├── graph.py      # Nodes, edges, routing, and the checkpointer
│   ├── nodes.py      # Planning, writing, review, human pause, final report
│   ├── state.py      # Shared state fields
│   └── prompts.py    # Instructions sent to the model
├── .env              # Your local API key and model name (not committed)
├── .env.example      # Sample variable names without a real key
├── .gitignore
├── tests/
│   └── test_project.py  # Fake-model tests for the graph and the page
├── requirements.txt
└── README.md
```

## 5. LangGraph workflow

```mermaid
flowchart TD
    START([START]) --> planning[Research Planning]
    planning --> writing[Report Writing]
    writing --> review[AI Review]
    review --> quality{Quality approved?}
    quality -->|No, and under the revision limit| writing
    quality -->|Yes, or revision limit reached| human[Human Review]
    human --> person{Human approved?}
    person -->|Requests changes| writing
    person -->|Approves| finalReport[Final Report]
    finalReport --> END([END])
```

## 6. Explanation of each node

A node is one Python function. LangGraph calls the function with the current state. The function returns a dictionary of fields to update.

| Node | Function | What it does |
| --- | --- | --- |
| Research Planning | `research_planning_node` | Reads the topic and asks the model for 5 to 7 subtopics. |
| Report Writing | `research_writing_node` | Writes a draft from the plan. If feedback exists, it revises the draft and adds 1 to `revision_count`. |
| AI Review | `ai_review_node` | Scores the draft from 1 to 10, writes feedback, and sets `is_quality_approved` when the score is at least 8. |
| Human Review | `human_feedback_node` | Calls `interrupt()` to pause. After you respond, it saves `human_approved` and `human_feedback`. |
| Final Report | `final_report_node` | Rewrites the approved draft with a title, executive summary, introduction, research sections, key findings, and conclusion. |

The writing, review, and final-report prompts tell the model not to invent citations, paper titles, URLs, or statistics.

## 7. Explanation of graph state

Graph state is the shared dictionary passed from node to node. It is defined in `src/state.py` as a `TypedDict` named `ResearchState`.

| Field | Meaning |
| --- | --- |
| `topic` | The topic you entered. |
| `research_plan` | The list of subtopics. |
| `draft_report` | The current draft. |
| `review_feedback` | Comments from the AI reviewer. |
| `quality_score` | The review score from 1 to 10. |
| `is_quality_approved` | `True` when the score is 8 or higher. |
| `human_feedback` | The change request you typed. |
| `human_approved` | `True` when you approve the draft. |
| `revision_count` | How many drafts have been written. The first draft counts as 1. |
| `final_report` | The polished report created after approval. |

A node does not return the whole state. It returns only the fields it changed. LangGraph copies those fields into the shared state. For example, the review node returns the score, the approval flag, and the feedback. The topic and draft stay as they were.

## 8. Normal edges and conditional edges

An edge is the arrow from one node to the next.

A **normal edge** always goes to the same place:

- `START` to Research Planning
- Research Planning to Report Writing
- Report Writing to AI Review
- Final Report to `END`

A **conditional edge** chooses the next node by calling a function:

- `route_after_ai_review` sends a weak draft back to writing, or sends it to human review when the score passes or the revision limit is reached.
- `route_after_human_feedback` sends an approval to the final report, or sends a change request back to writing.

`START` and `END` are built-in markers. They are not functions in this project.

## 9. AI review loop

After the draft is written, the AI review node scores it.

- If `is_quality_approved` is `True` (score of 8 or higher), the graph goes to human review.
- If the score is lower and `revision_count` is still below `MAX_REVISIONS`, the graph goes back to the writing node. The new draft includes the review feedback.
- If the score is still lower after 3 drafts, the graph goes to human review anyway.

That last rule stops an endless automatic loop. You can still request more changes yourself. Each request goes through writing and review again. Once the draft count is at the limit, a low score comes back to you after one rewrite instead of looping on its own.

## 10. Human-in-the-loop interruption and resume

Human review uses three LangGraph ideas:

1. **Checkpointer.** `build_research_graph()` compiles the graph with `MemorySaver`. The checkpointer stores the state for a `thread_id`.
2. **Interrupt.** `human_feedback_node` calls `interrupt()`. The graph stops there and saves its place. The Streamlit page reads the saved draft and score.
3. **Resume.** When you click **Approve Report** or **Request Revision**, the app calls the graph again with `Command(resume=...)` and the same `thread_id`.

`Command(resume=...)` is not a new topic. It is the answer to the paused `interrupt()` call. LangGraph runs `human_feedback_node` from the top again. On that second run, `interrupt()` returns your decision immediately, and the graph continues to writing or to the final report.

Streamlit reruns `app.py` after every click. The compiled graph is stored in session state so the checkpointer is not thrown away on those reruns. A browser refresh still works while the Streamlit process is running. Closing the terminal clears `MemorySaver`, because it only stores data in memory.

Code above `interrupt()` runs again on resume. This node only reads state before the pause. The state update is below `interrupt()`, so it happens once, after you respond.

## 11. Installation instructions

Use Python 3.11 or newer. Check your version:

```bash
python --version
```

Open a terminal in the `ai-research-agent` folder, then follow the virtual environment steps below.

## 12. Virtual environment setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
venv\Scripts\activate
```

If PowerShell blocks the activate script, run this once for the current terminal window and then try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

Install the project packages:

```bash
pip install -r requirements.txt
```

You can also skip activation and call the virtual environment directly. On Windows:

```powershell
venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
venv/bin/python -m pip install -r requirements.txt
```

## 13. Environment variable configuration

Copy the example file if you do not already have a `.env` file:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS or Linux
cp .env.example .env
```

Open `.env` and set your own key:

```text
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Replace `your_gemini_api_key` with a real Gemini API key. Leave the model as `gemini-2.5-flash`, or change it to another Gemini model available to your account.

`.env` is listed in `.gitignore`. Do not put a real key in a Python file or in a screenshot.

The app reads `.env` again when the page refreshes. After you save the key, refresh the Streamlit page.

## 14. Application execution command

From the `ai-research-agent` folder, with the virtual environment activated:

```bash
streamlit run src/app.py
```

Without activation, on Windows:

```powershell
venv\Scripts\python -m streamlit run src/app.py
```

On macOS or Linux:

```bash
venv/bin/python -m streamlit run src/app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open that URL in your browser. If Streamlit asks for an email address on the first run, you can press Enter to skip it.

## 15. Example research topic

```text
Impact of Generative AI on the Education Industry
```

What you will see:

1. Enter the topic and click **Start Research**.
2. The progress row moves through Research Planning, Report Writing, and AI Review. The step list can show writing and review more than once when the draft is revised.
3. The page pauses on Human Review and shows the draft, the score, and the AI feedback.
4. Click **Request Revision** with a note, or click **Approve Report**.
5. After approval, the final report appears with a **Download Report** button. The file is Markdown.

A full run makes several model calls, so it can take a minute or more.

## 16. Limitations and fact-checking disclaimer

- The app does not browse the web, read your files, or look up academic papers.
- The model can be wrong, vague, or out of date. Do not treat the report as a cited source.
- The prompts tell the model not to invent citations, URLs, or statistics. It can still make a mistake. Fact-check important claims yourself.
- A low score can still reach human review after the revision limit. Approval is your decision.
- `MemorySaver` forgets all runs when the Streamlit process stops.
- The app needs an internet connection and a Gemini API key. Each run may use API quota or credits.
- This is a teaching project. It is not a research database and not a substitute for professional or academic review.
- If `GEMINI_MODEL` is missing or blank, the app uses `gemini-2.5-flash`. An unknown model name fails with a message that asks you to check `.env`.

## 17. Running the tests

The tests use a fake model. They do not call Gemini, and they do not need an API key or an internet connection.

From the `ai-research-agent` folder, with the virtual environment activated:

```bash
pytest -v
```

On Windows, without activation:

```powershell
venv\Scripts\python -m pytest -v
```

On macOS or Linux, without activation:

```bash
venv/bin/python -m pytest -v
```

You can also check that the Python files have no syntax errors:

```bash
python -m compileall src tests
```

`pytest` is included in `requirements.txt` so the same install command used for the app also installs the test runner.
