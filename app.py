import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="FinSight AI", layout="wide")

if "token" not in st.session_state:
    st.title("Login")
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

st.success(f"Logged in as {st.session_state.user_email}")