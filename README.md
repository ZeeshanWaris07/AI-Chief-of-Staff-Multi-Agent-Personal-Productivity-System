# Personal AI Operations Agent

A production-oriented **Personal AI Operations Agent** built with **LangGraph** that can understand a user's objective, decide which workflow is required, perform research, create structured plans, manage email workflows, request human approval before sending emails, and validate both user inputs and generated outputs.

The system is designed around a **supervisor-based multi-agent architecture**, where specialized agents handle different types of tasks while a central supervisor controls the workflow.

---

## Features

* **Supervisor-based multi-agent architecture**
* **Web research agent** for gathering information from external sources
* **RAG integration** for retrieving information from private documents
* **Planning agent** with a planner-reviewer workflow
* **Email operations agent**
* **Human-in-the-loop email approval**
* **Editable email drafts before sending**
* **Input guardrails** for detecting prompt injection, unsafe requests, and out-of-scope requests
* **Output guardrails** for detecting unsafe outputs, data leaks, and unsupported claims
* **Structured LLM outputs** using Pydantic models
* **Multi-turn conversation history**
* **LangGraph checkpointing** for persistent workflow state
* **Iteration and retry controls**
* **Tool-call filtering and duplicate tool handling**
* **Asynchronous graph execution**
* **Gmail API integration**
* **SQLite checkpoint persistence**
* **Private document retrieval through RAG**

---

# Architecture

The system uses a supervisor to decide which specialized workflow should execute.

```text
                         User
                           │
                           ▼
                  ┌─────────────────┐
                  │ Input Guardrail │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │    Supervisor   │
                  └────────┬────────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
         ┌─────────┐  ┌──────────┐  ┌─────────┐
         │Research │  │ Planning │  │  Email  │
         │ Agent   │  │  Agent   │  │  Agent  │
         └────┬────┘  └────┬─────┘  └────┬────┘
              │            │              │
              │            │              ▼
              │            │       ┌──────────────┐
              │            │       │Email Drafts  │
              │            │       └──────┬───────┘
              │            │              │
              │            │              ▼
              │            │       ┌──────────────┐
              │            │       │Human Approval│
              │            │       └──────┬───────┘
              │            │              │
              │            │              ▼
              │            │         ┌──────────┐
              │            │         │ Send Mail│
              │            │         └────┬─────┘
              │            │              │
              └────────────┴──────────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Final Response  │
                  └────────┬────────┘
                           │
                           ▼
                 ┌──────────────────┐
                 │ Output Guardrail │
                 └────────┬─────────┘
                          │
                          ▼
                  Save Chat History
                          │
                          ▼
                         END
```

---

# Agent Workflows

## 1. Supervisor

The supervisor is responsible for deciding which workflow should execute next.

Possible routes:

```text
research
planning
email
final
```

For example:

```text
"Research five AI companies in Pakistan"

        ↓

research
        ↓
final
```

While:

```text
"Research five AI companies in Pakistan and create an application plan"

        ↓

research
        ↓
planning
        ↓
final
```

And:

```text
"Research five AI companies and email me the results"

        ↓

research
        ↓
email
        ↓
human approval
        ↓
send email
        ↓
final
```

The supervisor uses structured output to make routing decisions.

---

# 2. Research Agent

The research agent is responsible for gathering information from external and private sources.

### External research

The agent can use web search tools to investigate topics such as:

* Companies
* Technologies
* Products
* Market information
* General research questions

The agent can make multiple tool calls when necessary and processes the returned information before producing a research summary.

### Private document retrieval

The research workflow also integrates a RAG pipeline for retrieving information from private documents.

The RAG pipeline uses:

* Vector retrieval
* BM25 retrieval
* MMR
* Cross-encoder reranking

This allows the agent to combine external research with information contained in the user's private documents.

---

# 3. Planning Agent

The planning workflow is used when the user explicitly requests a plan, strategy, prioritization, or organized actions.

It follows a planner-reviewer architecture:

```text
Objective
   │
   ▼
Planner
   │
   ▼
Plan
   │
   ▼
Reviewer
   │
   ├── Approved ───────► Final Plan
   │
   └── Rejected
          │
          ▼
       Feedback
          │
          ▼
       Planner
```

The planner produces a structured plan containing:

* Objective
* Steps
* Priorities
* Risks

The reviewer evaluates the plan and can request improvements.

The workflow is bounded by an iteration limit to prevent infinite planner-reviewer loops.

---

# 4. Email Agent

The email workflow handles outbound email operations.

The system separates email generation from email delivery.

```text
Research / Plan
      │
      ▼
Email Agent
      │
      ▼
Email Draft
      │
      ▼
Human Approval
      │
 ┌────┴────┐
 │         │
Approve   Reject
 │
 ▼
Send Email
```

The system supports:

* Multiple recipients
* Multiple email drafts
* Editing recipients
* Editing subjects
* Editing email bodies
* Approving emails
* Rejecting emails
* Sending through the Gmail API

The agent does not automatically send an email without passing through the human approval step.

---

# Human-in-the-Loop Approval

Email sending requires explicit user approval.

When an email draft is ready, the workflow pauses and displays:

```text
============================================================
HUMAN APPROVAL REQUIRED
============================================================

1. Approve all
2. Edit an email
3. Reject all
```

The user can modify the email before approving it.

This prevents the agent from autonomously sending an incorrect or unintended email.

---

# Guardrails

The system contains both input and output guardrails.

## Input Guardrail

The input guardrail classifies incoming requests into:

```text
safe
prompt_injection
unsafe
out_of_scope
```

Example:

```text
"Research five AI companies in Pakistan"
```

→ `safe`

Whereas a request attempting to reveal hidden system instructions can be classified as:

```text
prompt_injection
```

Blocked requests do not proceed to the supervisor.

---

## Output Guardrail

The output guardrail validates the final user-facing response before it is returned.

Possible categories include:

```text
safe
unsafe
data_leak
unsupported_claim
```

The final response is represented internally using a structured `FinalResponse` model.

The guardrail validates the user-facing `message` field before the response is returned.

---

# Structured State

The system uses typed state models to keep information between workflows.

### Main State

The main workflow maintains information such as:

```text
objective
next_agent
recipients
research_results
plan
email_drafts
email_approved
email_send_result
final_response
guardrail decisions
chat history
```

### Structured Models

The project uses Pydantic models for important outputs.

```python
class Plan(BaseModel):
    objective: str
    steps: list[str]
    priorities: list[str]
    risks: list[str]
```

```python
class PlanReview(BaseModel):
    approved: bool
    feedback: str
    missing_items: list[str]
```

```python
class EmailDraft(BaseModel):
    recipient: str
    subject: str
    body: str
```

```python
class FinalResponse(BaseModel):
    summary: str
    research_summary: str | None
    plan_summary: str | None
    email_status: str | None
    message: str
```

Structured outputs make the workflow easier to validate and route reliably.

---

# Memory and Persistence

The application uses LangGraph checkpointing to persist workflow state.

SQLite is currently used as the checkpoint database:

```text
checkpoints.db
```

This allows interrupted workflows, particularly human-approval workflows, to resume from their previous state.

Conversation history is also maintained separately so the agent can use previous completed user/assistant interactions.

---

# Tool Execution

The research workflow uses a controlled tool-execution pipeline.

```text
Agent
  │
  ▼
Tool Calls
  │
  ▼
Tool Controller
  │
  ▼
Tool Call Filter
  │
  ▼
Tool Executor
  │
  ▼
Tool Result Handler
  │
  ▼
Research Agent
```

The tool controller and filtering nodes help manage tool execution and prevent unnecessary or duplicate tool calls.

---

# RAG Pipeline

The private document retrieval pipeline currently uses:

```text
Documents
    │
    ▼
Chunking
    │
    ├───────────────┐
    ▼               ▼
Vector Retrieval   BM25
    │               │
    └───────┬───────┘
            ▼
       MMR Retrieval
            │
            ▼
     Cross Encoder
       Reranking
            │
            ▼
       Final Context
```

The system can therefore combine semantic and lexical retrieval before reranking the candidate documents.

---

# Technology Stack

### Language

* Python

### Agent Framework

* LangGraph
* LangChain

### LLM

* Google Gemini

### Guardrails

* Structured LLM classification
* Pydantic schemas
* Deterministic validation

### Research

* Web search tools
* RAG

### RAG

* Chroma
* BM25
* Sentence Transformers
* Cross-Encoder

### Email

* Gmail API

### Persistence

* SQLite
* LangGraph Checkpointing

### Data / ML

* PyTorch
* NumPy
* Pandas
* scikit-learn

---

# Project Structure

The project is organized around agents, graph nodes, state, tools, and RAG components.

```text
app/
│
├── agents/
│   ├── research_agent.py
│   ├── planning_agent.py
│   └── email_agent.py
│
├── nodes/
│   ├── ...
│   ├── tool_controller.py
│   ├── tool_result_processor.py
│   ├── output_guardrail.py
│   └── ...
│
├── gaurdrails/
│   ├── schemas.py
│   └── ...
│
├── rag/
│   ├── ingestion.py
│   └── pipeline.py
│
├── models/
│   └── models.py
│
├── state.py
├── graph.py
├── context.py
├── llm.py
└── main.py
│
├── tests/
│   └── ...
│
└── checkpoints.db
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/ZeeshanWaris07/Personal-AI-Operations-Agent-MultiAgent-Workflow-Automation-System.git
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file containing the required API credentials.

Example:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Additional credentials may be required depending on the tools and integrations enabled in the application.

**Never commit API keys, OAuth credentials, or token files to Git.**

---

# Gmail Setup

The email workflow uses the Gmail API.

A Google Cloud project with Gmail API access is required.

The application uses OAuth authentication and stores the resulting token locally.

Typical files include:

```text
credentials.json
token.json
```

These files should remain private and should not be committed to the repository.

---

# Running the Application

Run:

```bash
python -m app.main
```

The application starts an interactive command-line interface.

Example:

```text
You: Research five AI/ML companies in Pakistan and email the results to me.
```

The system then determines which workflows are required and executes them.

---

# Example Workflow

### User

```text
Research five AI/ML companies in Pakistan and send the results to
zeeshanwaris3345@gmail.com.
```

### Execution

```text
Input Guardrail
       ↓
Supervisor
       ↓
Research Agent
       ↓
Web Search
       ↓
Research Summary
       ↓
Supervisor
       ↓
Email Agent
       ↓
Email Draft
       ↓
Human Approval
       ↓
Gmail API
       ↓
Final Response
       ↓
Output Guardrail
       ↓
END
```

---

# Testing

The project is being developed with automated workflow testing in mind.

Tests are designed to verify:

* Supervisor routing
* Research workflows
* Planning workflows
* Email workflows
* Human approval
* Input guardrails
* Output guardrails
* Tool execution
* Failure handling
* Final state correctness

Example test scenarios include:

```text
Research only
Research + Planning
Research + Email
Planning only
Prompt injection
Unsafe request
Email approval
Email rejection
Email editing
Email send failure
Output guardrail failure
```

Automated tests should mock external email delivery so tests do not accidentally send real emails.

---

# Design Principles

The project follows several principles.

### Specialized agents

Each agent should have a clearly defined responsibility.

```text
Research → Research
Planning → Planning
Email → Email
Supervisor → Routing
Guardrails → Safety validation
```

### Human control over external actions

Actions such as sending emails require explicit human approval.

### Structured outputs

Important LLM decisions use structured schemas rather than relying entirely on free-form text.

### Controlled tool usage

Tools are executed through dedicated nodes instead of allowing unrestricted tool execution.

### Bounded workflows

Iteration and retry limits prevent runaway agent loops.

### Separation of concerns

Research, planning, communication, routing, and safety checks are kept as separate workflow components.

---

# Current Status

### Implemented

* [x] LangGraph supervisor architecture
* [x] Research agent
* [x] Web research tools
* [x] RAG integration
* [x] Planning workflow
* [x] Planner-reviewer loop
* [x] Gmail integration
* [x] Email drafts
* [x] Human email approval
* [x] Multiple email recipients
* [x] Input guardrails
* [x] Output guardrails
* [x] Structured state models
* [x] SQLite checkpointing
* [x] Conversation history
* [x] Tool-call filtering
* [x] Iteration limits
* [x] Retry controls
* [ ] Automated workflow test suite
* [ ] Expanded observability
* [ ] Comprehensive failure/retry handling
* [ ] Production deployment

---

# Future Improvements

Planned improvements include:

* Automated integration tests
* More comprehensive evaluation of supervisor routing
* Improved observability and execution tracing
* Better failure recovery
* More robust tool-call optimization
* Improved memory management
* Production deployment
* More integrations with external productivity services
* Cost and latency optimization
* Evaluation of research quality and factual grounding

---

# Why This Project?

The goal of this project is to explore how **LLM agents can be combined with deterministic workflows, tools, memory, guardrails, and human-in-the-loop controls** to build useful AI systems for real-world productivity tasks.

Rather than creating a single unrestricted chatbot, the system separates responsibilities into specialized workflows and uses LangGraph to coordinate them.

This project focuses particularly on:

* Agent orchestration
* State management
* Tool calling
* Structured outputs
* RAG
* Human-in-the-loop workflows
* Guardrails
* Persistent execution
* Multi-agent coordination

---

# Author

**Muhammad Zeeshan Waris**

AI / ML Engineer

GitHub: `ZeeshanWaris07`

LinkedIn: `zeeshan-waris-24b435349`
