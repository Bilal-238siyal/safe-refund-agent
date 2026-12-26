# Safe Customer Support Refund Agent

An LLM agent that retrieves orders, checks refund eligibility and processes **simulated** refunds.

## Safety features
- Policy, order ID and duplicate checks enforced in Python, not by the LLM
- Human approval before every refund
- Prompt injection filter, execution trace, safe stop on tool failure

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key      # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```
Without a key the app runs in an offline rule-based demo mode.

## Files
- `app.py`: web interface
- `agent.py`: agent, tools and guardrails
- `Task2_Safe_Refund_Agent.ipynb`: Colab notebook with test cases

## Limitations
Demo only: data is kept in memory and shared by all visitors, and anyone using the app can click Approve. A real system needs a database and a staff login.
