
from langchain_core.messages import AIMessage
from app.state import MainState
from app.models.models import FinalResponse
from app.llm import llm


async def final_response(state: MainState):

    structured_llm = llm.with_structured_output(FinalResponse)

    prompt = f"""
You are the final response agent.

Create a useful and informative final response based ONLY on the
work completed by the Personal AI Operations Agent.

USER OBJECTIVE:
{state["objective"]}

RESEARCH RESULTS:
{state.get("research_results")}

PLAN:
{state.get("plan")}

EMAIL DRAFTS:
{state.get("email_drafts")}

EMAIL APPROVED:
{state.get("email_approved")}

EMAIL SEND RESULT:
{state.get("email_send_result")}

CONVERSATION:
{state.get("messages")}

Your response must contain useful information, not merely state
that the task was completed.

Fill the structured fields as follows:

summary:
Give a short overview of what was accomplished.

research_summary:
If research was performed, summarize the important actual findings,
including relevant names, facts, and details. Do not just say that
research was completed. If no research was performed, return null.

plan_summary:
If a plan was created, summarize the actual steps, priorities,
and important considerations. Do not just say that a plan was created.
If no plan was created, return null.

email_status:
Describe the actual email state:
- whether drafts were created
- whether they were approved
- whether they were rejected
- whether they were actually sent
Never claim an email was sent unless EMAIL SEND RESULT confirms it.
If no email workflow was requested, return null.

message:
Write the final natural-language response that should be shown to
the user. Include the most important findings and outcomes from the
research, plan, and email workflow when applicable.

Do not invent information.
Do not include raw tool results.
Do not create new research findings.
Do not claim work was completed if the corresponding state does not
contain evidence of it.

Return the result using the required FinalResponse structured format.
"""

    response = await structured_llm.ainvoke(prompt)

    return {
        "final_response": response,
        "messages": [
            AIMessage(
                content=response.message
            )
        ]
    }
