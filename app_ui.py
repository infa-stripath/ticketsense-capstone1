"""TicketSense UI (Streamlit). It only calls the API, so the Groq key stays on the server.

1. Terminal 1:  uvicorn main:app --reload
2. Terminal 2:  streamlit run app_ui.py        (opens http://localhost:8501)
"""
import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
MAX_CHARS = 2000

# Order ids that exist in the demo data (see ORDERS in the notebook / main.py).
EXAMPLES = {
    "Track an order": "Where is my order KRT-747592? Please track it.",
    "Cancel an order": "I want to cancel order KRT-774714.",
    "Unclear message": "Hi, I have a problem with my account and I am not happy.",
}

st.set_page_config(page_title="TicketSense", page_icon="🎫")
st.title("🎫 TicketSense")
st.caption("Kartly order desk: the AI labels the ticket, resolves routine ones, and sends the rest to a human.")

st.session_state.setdefault("history", [])
st.session_state.setdefault("text", "")
st.session_state.setdefault("last", None)


def next_ticket_id():
    return f"UI-{len(st.session_state.history) + 1:03d}"


def use_example(text):
    st.session_state.text = text


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("API")
    api_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
    if st.button("Check health"):
        try:
            ok = httpx.get(f"{api_url}/healthz", timeout=5).json().get("status") == "ok"
            st.success("API is up") if ok else st.error("API answered, but not with status ok")
        except httpx.HTTPError:
            st.error("API not running")

# ---------------------------------------------------------------- input
st.subheader("New ticket")
st.write("Try an example:")
for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(label, on_click=use_example, args=(text,), width="stretch")

ticket_id = st.text_input("Ticket id (optional)", placeholder=next_ticket_id())
st.text_area("Customer message", key="text", max_chars=MAX_CHARS, height=140,
             placeholder="Where is my order KRT-123456?")

# ---------------------------------------------------------------- send
if st.button("Send", type="primary"):
    payload = {"ticket_id": ticket_id.strip() or next_ticket_id(), "text": st.session_state.text}
    try:
        with st.spinner("Asking TicketSense..."):
            response = httpx.post(f"{api_url}/tickets", json=payload, timeout=60)
    except httpx.ConnectError:
        st.session_state.last = {"kind": "error", "message": "API not running. Start it with: uvicorn main:app --reload"}
    except httpx.TimeoutException:
        st.session_state.last = {"kind": "error", "message": "The API took too long to answer (60 s)."}
    except httpx.HTTPError as err:
        st.session_state.last = {"kind": "error", "message": f"Request failed: {type(err).__name__}"}
    else:
        request_id = response.headers.get("X-Request-ID", "")
        if response.status_code == 200:
            body = response.json()
            st.session_state.last = {"kind": "ok", "request_id": request_id, **body}
            st.session_state.history.append({
                "ticket_id": payload["ticket_id"], "request_id": request_id, "intent": body["intent"],
                "action": body["action"], "needs_human": body["needs_human"]})
        elif response.status_code == 422:
            details = [f"{'.'.join(str(p) for p in d['loc'])}: {d['msg']}" for d in response.json().get("detail", [])]
            st.session_state.last = {"kind": "invalid", "request_id": request_id, "details": details}
        else:
            st.session_state.last = {"kind": "error", "message": f"Unexpected answer from the API: HTTP {response.status_code}"}

# ---------------------------------------------------------------- result
last = st.session_state.last
if last:
    st.subheader("Result")
    if last["kind"] == "error":
        st.error(last["message"])
    elif last["kind"] == "invalid":
        st.warning("The API rejected this ticket (422):")
        for line in last["details"]:
            st.write(f"- {line}")
        st.caption(f"X-Request-ID: {last['request_id']}")
    else:
        if last["needs_human"]:
            st.warning("👤 Needs a human: this ticket goes to the human queue.")
        else:
            st.success("Resolved automatically")
        col1, col2 = st.columns(2)
        col1.metric("Intent", last["intent"])
        col2.metric("Action", last["action"])
        st.markdown("**Reply to the customer**")
        st.info(last["reply"])
        st.caption(f"X-Request-ID: {last['request_id']}")

# ---------------------------------------------------------------- history
if st.session_state.history:
    st.subheader("Tickets in this session")
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
    if st.button("Clear history"):
        st.session_state.history = []
        st.session_state.last = None
        st.rerun()
