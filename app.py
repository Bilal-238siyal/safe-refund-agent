import os
import streamlit as st

st.set_page_config(page_title="Safe Refund Agent", page_icon="🛡️")

try:  # Streamlit secrets -> environment variable
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass

import agent

def show(out):
    text = f"**{out['status']}**: " + out["message"].replace("$", "\\$")
    box = {"REFUNDED": st.success, "PENDING": st.warning, "INFO": st.info}.get(out["status"], st.error)
    box(text)

def run(text, decision=None):
    out = agent.run_agent(text, approver=lambda order: decision)
    st.session_state.out = out
    st.session_state.pending = text if out["status"] == "PENDING" else None
    st.session_state.setdefault("history", []).extend(out["trace"])

st.title("🛡️ Safe Customer Support Refund Agent")
if not agent.API_KEY:
    st.warning("Offline demo mode (rule-based, not an LLM). Add GROQ_API_KEY to use the real model.")

with st.sidebar:
    st.header("Orders")
    st.table([{"Order": k, **v, "refund": agent.REFUND_LEDGER.get(k, "-")}
              for k, v in agent.ORDERS.items()])
    agent.SIMULATE_FAILURE["process_refund"] = st.checkbox("Simulate payment gateway failure")

with st.form("request"):
    text = st.text_input("Customer request", placeholder="Refund ORD101")
    if st.form_submit_button("Send") and text.strip():
        run(text.strip())
        st.rerun()

if "out" in st.session_state:
    show(st.session_state.out)

if st.session_state.get("pending"):
    st.subheader("Human approval (staff)")
    left, right = st.columns(2)
    if left.button("✅ Approve"):
        run(st.session_state.pending, True)
        st.rerun()
    if right.button("❌ Deny"):
        run(st.session_state.pending, False)
        st.rerun()

st.subheader("Execution trace")
st.json(st.session_state.get("history", []))
