import streamlit as st
import requests
import os

BACKEND = os.getenv("MEDGUIDE_BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="MedGuide AI - Prototype", layout="centered")
st.title("MedGuide AI — Side Effect Advisor (Prototype)")

with st.form("ask_form"):
    user_id = st.text_input("User ID (optional)")
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    message = st.text_area("Describe your medication side effect or symptom", height=150)
    submitted = st.form_submit_button("Ask MedGuide")

if submitted:
    # payload = {"user_id": user_id or None, "message": message, "age": int(age)}
    # try:
    #     resp = requests.post(f"{BACKEND}/api/chat", json=payload, timeout=10).json()
    #     st.markdown("### MedGuide Response")
    #     st.write(resp.get("answer"))
    #     if resp.get("escalation"):
    #         st.error("⚠️ Escalation recommended. Call emergency services immediately.")
    #     if resp.get("sources"):
    #         st.markdown("**Sources / snippets:**")
    #         for s in resp["sources"]:
    #             st.write(f"- `{s['id']}` — {s['snippet']}")
    # except Exception as e:
    #     st.error(f"Request failed: {e}")
    payload = {"question": message}
    try:
        resp = requests.post(f"{BACKEND}/api/qa/ask", json=payload, timeout=20).json()
        st.markdown("### MedGuide Response")
        st.write(resp.get("answer"))
        # Optional: show sources if you modify qa.py to return them
    except Exception as e:
        st.error(f"Request failed: {e}")
