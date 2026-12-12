import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="FinSight AI", layout="wide")

if "token" not in st.session_state:
    st.title("FinSight AI Login")
    email = st.text_input("Email", value="alice@nexascale.in")
    pw = st.text_input("Password", type="password", value="alice123")
    if st.button("Login"):
        res = requests.post(f"{API_URL}/login", data={"username": email, "password": pw})
        if res.status_code == 200:
            st.session_state.token = res.json()["access_token"]
            st.session_state.user_email = email
            st.rerun()
        else:
            st.error("Invalid email or password")
    st.stop()

with st.sidebar:
    st.write(f"Signed in: **{st.session_state.user_email}**")
    if st.button("Logout"):
        st.session_state.clear()
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

hide_prefixes = ("hello", "hi!", "hi,", "sorry", "i cannot", "insufficient evidence")

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_evidence = msg.get("context") and not msg["content"].strip().lower().startswith(hide_prefixes)
        if show_evidence:
            with st.expander("View Retrieved Evidence"):
                for chunk in msg["context"]:
                    st.code(chunk)
        if msg["role"] == "assistant" and i > 0:
            q_text = st.session_state.messages[i - 1]["content"]
            headers = {"Authorization": f"Bearer {st.session_state.token}"}
            c1, c2 = st.columns([1, 10])
            if c1.button("👍", key=f"up_{i}"):
                requests.post(f"{API_URL}/feedback", json={"question": q_text, "answer": msg["content"], "rating": "up"}, headers=headers)
                st.toast("Saved 👍")
            if c2.button("👎", key=f"down_{i}"):
                requests.post(f"{API_URL}/feedback", json={"question": q_text, "answer": msg["content"], "rating": "down"}, headers=headers)
                st.toast("Saved 👎")

if prompt := st.chat_input("Ask FinSight AI..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    with st.spinner("Thinking..."):
        res = requests.post(f"{API_URL}/ask", json={"query": prompt}, headers=headers)
    data = res.json() if res.status_code == 200 else {"answer": f"Error: {res.text}", "context": []}
    st.session_state.messages.append({"role": "assistant", "content": data["answer"], "context": data.get("context", [])})
    st.rerun()