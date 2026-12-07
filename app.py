import os
import sys
import glob
import uuid
import tempfile

# ChromaDB needs a newer sqlite than Streamlit Cloud ships; this swaps it in if available
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

from datetime import datetime, timedelta
from typing import Annotated, TypedDict, Literal

import pandas as pd
import chromadb
import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

st.set_page_config(page_title="Subscription Bill Auditor", page_icon="🧾")

# ---------- API key ----------
api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY is missing. Add it in Streamlit secrets (or as an environment variable).")
    st.stop()
os.environ["GOOGLE_API_KEY"] = api_key

TMP = tempfile.gettempdir()

# ---------- Sample data and policies ----------
SAMPLE = [
    {"date": "2026-09-02", "merchant": "StreamFlix India", "amount": 649.0, "category": "Entertainment"},
    {"date": "2026-10-02", "merchant": "StreamFlix India", "amount": 649.0, "category": "Entertainment"},
    {"date": "2026-11-02", "merchant": "StreamFlix India", "amount": 899.0, "category": "Entertainment"},
    {"date": "2026-09-10", "merchant": "CloudFit Gym App", "amount": 499.0, "category": "Health"},
    {"date": "2026-10-10", "merchant": "CloudFit Gym App", "amount": 499.0, "category": "Health"},
    {"date": "2026-11-10", "merchant": "CloudFit Gym App", "amount": 499.0, "category": "Health"},
    {"date": "2026-11-14", "merchant": "QuickBite Delivery", "amount": 380.0, "category": "Food"},
    {"date": "2026-11-14", "merchant": "QuickBite Delivery", "amount": 380.0, "category": "Food"},
    {"date": "2026-11-18", "merchant": "Metro Rail Card", "amount": 250.0, "category": "Transport"},
]

POLICIES = [
    "StreamFlix India: Price increases require 30-day advance notice. Customers can request a pro-rata refund or downgrade via billing@streamflix.in within 14 days of a hike.",
    "CloudFit Gym App: Monthly subscriptions renew automatically unless cancelled 48 hours prior via support@cloudfit.in.",
    "QuickBite Delivery: Duplicate same-day charges are eligible for instant automated reversal by emailing disputes@quickbite.in with transaction dates.",
]


@st.cache_resource
def get_policy_collection():
    client = chromadb.Client()
    col = client.get_or_create_collection(name="merchant_policies")
    col.add(documents=POLICIES, ids=["p1", "p2", "p3"])
    return col


# ---------- Tools ----------
@tool
def audit_bank_statement(csv_path: str) -> dict:
    """Analyzes a bank statement CSV using Pandas to detect recurring subscriptions, sudden price hikes, and duplicate same-day charges."""
    data = pd.read_csv(csv_path)
    findings = {"recurring_subscriptions": [], "price_hikes": [], "duplicate_charges": []}

    for merchant, group in data.groupby("merchant"):
        group = group.sort_values("date")
        if len(group) >= 2 and group["date"].nunique() >= 2:
            amounts = group["amount"].tolist()
            last_date = group["date"].iloc[-1]
            findings["recurring_subscriptions"].append({
                "merchant": merchant,
                "charges": amounts,
                "latest_billing_date": last_date,
                "count": len(group),
            })
            if amounts[-1] > amounts[0]:
                pct_increase = round(((amounts[-1] - amounts[0]) / amounts[0]) * 100, 1)
                findings["price_hikes"].append({
                    "merchant": merchant,
                    "old_amount": amounts[0],
                    "new_amount": amounts[-1],
                    "increase_pct": pct_increase,
                })

    dupes = data[data.duplicated(subset=["date", "merchant", "amount"], keep=False)]
    if not dupes.empty:
        for (date, merchant, amount), _ in dupes.groupby(["date", "merchant", "amount"]):
            findings["duplicate_charges"].append({"date": date, "merchant": merchant, "amount": amount})

    return findings


@tool
def lookup_merchant_policy(merchant_name: str) -> str:
    """Searches ChromaDB for cancellation, refund, or dispute policies for a specific merchant."""
    results = get_policy_collection().query(query_texts=[merchant_name], n_results=1)
    if results["documents"] and results["documents"][0]:
        return results["documents"][0][0]
    return "No specific policy found. Use standard customer support dispute procedure."


@tool
def schedule_renewal_reminder(merchant_name: str, last_billing_date: str, amount: float) -> str:
    """Generates an .ics calendar reminder file 2 days before the next expected monthly renewal date."""
    last_date = datetime.strptime(last_billing_date, "%Y-%m-%d")
    next_billing = last_date + timedelta(days=30)
    reminder_date = next_billing - timedelta(days=2)

    ics_content = f"""BEGIN:VCALENDAR
VERSION:2.0
BEGIN:VEVENT
SUMMARY:Cancel/Review {merchant_name} Subscription (Rs.{amount})
DTSTART;VALUE=DATE:{reminder_date.strftime('%Y%m%d')}
DTEND;VALUE=DATE:{reminder_date.strftime('%Y%m%d')}
DESCRIPTION:Automated reminder from Bill Auditor Agent. Next charge of Rs.{amount} due on {next_billing.strftime('%Y-%m-%d')}.
END:VEVENT
END:VCALENDAR"""

    filename = f"reminder_{merchant_name.lower().replace(' ', '_')}.ics"
    with open(os.path.join(TMP, filename), "w") as f:
        f.write(ics_content)

    return f"Created calendar reminder file '{filename}' for {reminder_date.strftime('%Y-%m-%d')} (2 days before next Rs.{amount} renewal)."


@tool
def query_spending_stats(csv_path: str, category: str = None) -> dict:
    """Calculates total spending, category breakdowns, and merchant totals from the bank statement CSV."""
    data = pd.read_csv(csv_path)
    if category:
        filtered = data[data["category"].str.lower() == category.lower()]
        return {
            "category": category,
            "total_spent": float(filtered["amount"].sum()),
            "transaction_count": int(len(filtered)),
            "transactions": filtered.to_dict(orient="records"),
        }
    return {
        "overall_total": float(data["amount"].sum()),
        "by_category": data.groupby("category")["amount"].sum().to_dict(),
        "by_merchant": data.groupby("merchant")["amount"].sum().to_dict(),
    }


tools = [audit_bank_statement, lookup_merchant_policy, schedule_renewal_reminder, query_spending_stats]


# ---------- Graph ----------
class DisputeEmail(BaseModel):
    recipient: str = Field(description="Merchant support/billing email address")
    subject: str = Field(description="Clear dispute or cancellation email subject")
    body: str = Field(description="Polite, factual email referencing exact dates and amounts")


class AuditorState(TypedDict):
    messages: Annotated[list, add_messages]
    draft_email: dict
    final_status: str


@st.cache_resource
def build_graph():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", max_retries=5)
    llm_with_tools = llm.bind_tools(tools)

    def auditor_node(state: AuditorState):
        sys_prompt = SystemMessage(content=(
            "You are an autonomous Financial & Subscription Auditor. "
            "1. Call `audit_bank_statement` on the CSV path given in the user's message. "
            "2. For any price hikes or duplicate charges, call `lookup_merchant_policy` to get dispute rules. "
            "3. For recurring subscriptions without price hikes, call `schedule_renewal_reminder` using the `latest_billing_date` from the audit results. "
            "Finally, summarize all findings, created calendar reminder files, and potential annual savings clearly."
        ))
        response = llm_with_tools.invoke([sys_prompt] + state["messages"])
        return {"messages": [response]}

    def route_auditor(state: AuditorState) -> Literal["tools", "draft_action"]:
        if state["messages"][-1].tool_calls:
            return "tools"
        return "draft_action"

    def draft_action_node(state: AuditorState):
        structured_llm = llm.with_structured_output(DisputeEmail)
        prompt = (
            "Based on the audit findings and merchant policies in our conversation, "
            "draft ONE highest-priority dispute or refund email (e.g., for a price hike or a duplicate charge)."
        )
        email_obj = structured_llm.invoke(state["messages"] + [HumanMessage(content=prompt)])
        return {"draft_email": email_obj.model_dump()}

    def human_approval_node(state: AuditorState):
        decision = interrupt({
            "message": "Review drafted dispute email before dispatching:",
            "draft_email": state["draft_email"],
        })
        if decision.strip().lower() == "approve":
            return {"final_status": "APPROVED"}
        return {"final_status": "REJECTED"}

    def dispatch_email_node(state: AuditorState):
        if state.get("final_status") != "APPROVED":
            return {"final_status": "Cancelled by user. No email sent."}
        email = state["draft_email"]
        # Simulated: no real email is sent
        return {"final_status": f"DISPATCHED (simulated) email to {email['recipient']} | Subject: '{email['subject']}'"}

    builder = StateGraph(AuditorState)
    builder.add_node("auditor", auditor_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("draft_action", draft_action_node)
    builder.add_node("human_gate", human_approval_node)
    builder.add_node("dispatch", dispatch_email_node)

    builder.add_edge(START, "auditor")
    builder.add_conditional_edges("auditor", route_auditor)
    builder.add_edge("tools", "auditor")
    builder.add_edge("draft_action", "human_gate")
    builder.add_edge("human_gate", "dispatch")
    builder.add_edge("dispatch", END)

    graph = builder.compile(checkpointer=MemorySaver())
    return graph, llm


graph, llm = build_graph()
qa_tools = [audit_bank_statement, query_spending_stats, lookup_merchant_policy]
qa_llm = llm.bind_tools(qa_tools)
tool_map = {t.name: t for t in qa_tools}


def to_text(content) -> str:
    """Gemini can return a list of content blocks; keep only the text."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


# ---------- Session state ----------
def reset():
    st.session_state.clear()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.stage = "idle"


if "thread_id" not in st.session_state:
    reset()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ---------- UI ----------
st.title("🧾 Subscription Bill Auditor Agent")
st.caption("LangGraph + Gemini + ChromaDB, with human approval before any action")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. The AI brain calls tools (audit, policy lookup, reminders)\n"
        "2. It drafts a dispute email\n"
        "3. The graph **pauses** for your approval\n"
        "4. You can then ask follow-up questions"
    )
    st.info("Emails are simulated. Nothing is actually sent.")
    if st.button("Start over"):
        reset()
        st.rerun()

source = st.radio("Data source", ["Use sample statement", "Upload my CSV"], horizontal=True,
                  disabled=st.session_state.stage != "idle")

csv_path = None
tid = st.session_state.thread_id
if source == "Use sample statement":
    csv_path = os.path.join(TMP, f"{tid}_sample.csv")
    pd.DataFrame(SAMPLE).to_csv(csv_path, index=False)
else:
    up = st.file_uploader("CSV with columns: date, merchant, amount, category (dates as YYYY-MM-DD)", type="csv")
    if up is not None:
        df_up = pd.read_csv(up)
        if {"date", "merchant", "amount", "category"}.issubset(df_up.columns):
            csv_path = os.path.join(TMP, f"{tid}_upload.csv")
            df_up.to_csv(csv_path, index=False)
        else:
            st.error("CSV must have the columns: date, merchant, amount, category")

if csv_path:
    st.dataframe(pd.read_csv(csv_path), use_container_width=True)

if st.button("Run audit", type="primary", disabled=(csv_path is None or st.session_state.stage != "idle")):
    for old in glob.glob(os.path.join(TMP, "reminder_*.ics")):
        os.remove(old)
    try:
        with st.spinner("Agent is working: calling tools and reasoning..."):
            result = graph.invoke(
                {"messages": [HumanMessage(content=(
                    f"Audit my bank statement at '{csv_path}' for hidden subscriptions, price hikes, "
                    "or duplicate charges, and set calendar reminders for recurring bills."
                ))]},
                config=config,
            )
        st.session_state.summary = to_text(result["messages"][-1].content)
        interrupts = result.get("__interrupt__")
        if interrupts:
            st.session_state.draft = interrupts[0].value["draft_email"]
            st.session_state.stage = "awaiting_approval"
        else:
            st.session_state.stage = "done"
            st.session_state.status = "No email was drafted."
    except Exception as e:
        st.error(f"Something went wrong: {e}")

if st.session_state.stage in ("awaiting_approval", "done"):
    st.subheader("Audit summary")
    st.markdown(st.session_state.summary)

if st.session_state.stage == "awaiting_approval":
    st.subheader("Paused: your approval is needed")
    d = st.session_state.draft
    st.markdown(f"**To:** {d['recipient']}  \n**Subject:** {d['subject']}")
    st.text(d["body"])
    c1, c2 = st.columns(2)
    decision = None
    if c1.button("✅ Approve"):
        decision = "approve"
    if c2.button("❌ Reject"):
        decision = "reject"
    if decision:
        final = graph.invoke(Command(resume=decision), config=config)
        st.session_state.status = final["final_status"]
        st.session_state.stage = "done"
        st.rerun()

if st.session_state.stage == "done":
    st.success(st.session_state.status)

    for path in sorted(glob.glob(os.path.join(TMP, "reminder_*.ics"))):
        with open(path) as f:
            st.download_button(f"📅 Download {os.path.basename(path)}", f.read(),
                               file_name=os.path.basename(path), key=path)

    st.subheader("Ask follow-up questions")
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = list(graph.get_state(config).values["messages"])
        st.session_state.chat = []

    for m in st.session_state.chat:
        st.chat_message(m["role"]).write(m["text"])

    if q := st.chat_input("e.g. Which is my most expensive subscription?"):
        st.chat_message("user").write(q)
        hist = st.session_state.qa_history
        hist.append(HumanMessage(content=q))
        try:
            with st.spinner("Thinking..."):
                for _ in range(4):  # allow a few rounds of tool calls
                    ai = qa_llm.invoke(hist)
                    hist.append(ai)
                    if not ai.tool_calls:
                        break
                    for tc in ai.tool_calls:
                        out = tool_map[tc["name"]].invoke(tc["args"])
                        hist.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
            answer = to_text(hist[-1].content)
        except Exception as e:
            answer = f"Something went wrong: {e}"
        st.chat_message("assistant").write(answer)
        st.session_state.chat += [{"role": "user", "text": q}, {"role": "assistant", "text": answer}]
