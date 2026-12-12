import os
import re
import pandas as pd
import requests
import altair as alt
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

def render_chart(text: str):
    lines = [l.strip() for l in text.splitlines() if "|" in l]
    if len(lines) < 4:
        return
    headers = [c.strip().replace("**", "") for c in lines[0].strip("|").split("|")]
    keep_idx = [i for i in range(1, len(headers)) if "%" not in headers[i]]
    rows = []
    for line in lines[2:]:
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        row = {headers[0]: cells[0]}
        for i in keep_idx:
            m = re.search(r"-?\d+(?:\.\d+)?", cells[i].replace(",", ""))
            if m:
                row[headers[i]] = float(m.group())
        if len(row) > 1:
            rows.append(row)
    if len(rows) >= 2:
        df = pd.DataFrame(rows).melt(id_vars=headers[0], var_name="Series", value_name="Value")
        chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X(f"{headers[0]}:N", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False, labelLimit=160)),
                xOffset="Series:N",
                y=alt.Y("Value:Q", title=None),
                color=alt.Color("Series:N", title=None, legend=alt.Legend(orient="bottom")),
            )
        )
        st.altair_chart(chart, use_container_width=True)

st.set_page_config(page_title="FinSight AI", layout="wide")

if "token" not in st.session_state:
    st.title("FinSight AI Login")
    email = st.text_input("Email", placeholder="alice@nexascale.in")
    pw = st.text_input("Password", type="password")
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
        if msg["role"] == "assistant":
            render_chart(msg["content"])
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