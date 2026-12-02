import os
import json
import io
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import core
import database as db
from genai import generate_explanation

load_dotenv()
st.set_page_config(page_title="AI ScamShield", page_icon="🛡️", layout="wide")
db.initialize()

st.markdown("""
<style>
:root { color-scheme: light; }
.block-container {padding-top: 1.7rem; max-width: 1250px;}
[data-testid="stMetric"] {background:#f5f8fc;padding:14px;border-radius:12px;border:1px solid #e7edf5;}
.hero {padding:24px;border-radius:18px;background:linear-gradient(120deg,#10243e,#176b87);color:white;margin-bottom:18px;}
.hero h1 {color:white;margin:0 0 7px 0;font-size:2.1rem;}
.hero p {color:#dceaf4;margin:0;}
.small-muted {color:#718096;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)


def auth_screen():
    st.markdown('<div class="hero"><h1>🛡️ AI ScamShield</h1><p>Check suspicious messages and URLs with machine learning and Generative AI explanations.</p></div>', unsafe_allow_html=True)
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            user = db.login(username, password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error("Username or password is incorrect.")
    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username")
            new_password = st.text_input("Choose a password", type="password")
            confirm = st.text_input("Confirm password", type="password")
            create = st.form_submit_button("Create account", use_container_width=True)
        if create:
            if new_password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    user = db.register(new_username, new_password)
                    st.session_state.user = user
                    st.success("Account created.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    st.caption("This is an academic prototype. Do not enter passwords, OTPs, or private financial information into the analyzer.")


if "user" not in st.session_state:
    auth_screen()
    st.stop()

user = st.session_state.user
with st.sidebar:
    st.title("🛡️ ScamShield")
    st.caption(f"Signed in as **{user['username']}**")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Analyze", "History & Reports", "Model Lab", "About"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Model status")
    if core.artifacts_ready():
        st.success("Models trained")
    else:
        st.warning("Models not trained")
        st.caption("Open Model Lab to download datasets and train.")
    if st.button("Sign out", use_container_width=True):
        del st.session_state.user
        st.rerun()


def load_current_models():
    try:
        return core.load_models()
    except Exception as exc:
        st.error(f"Models are not ready: {exc}")
        st.info("Open Model Lab and select Train / retrain models.")
        return None


def show_risk_badge(level):
    color = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}.get(level, "⚪")
    st.markdown(f"### {color} {level} Risk")


if page == "Dashboard":
    st.markdown('<div class="hero"><h1>Welcome to ScamShield</h1><p>Your personal workspace for checking suspicious messages and links.</p></div>', unsafe_allow_html=True)
    summary = db.get_summary(user["id"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total analyses", summary["total"])
    c2.metric("High risk", summary["high"])
    c3.metric("Medium risk", summary["medium"])
    c4.metric("Low risk", summary["low"])
    st.subheader("Recent activity")
    rows = db.get_history(user["id"], 8)
    if rows:
        frame = pd.DataFrame(rows)[["created_at", "input_type", "classification", "risk_level", "risk_score"]]
        frame.columns = ["Date", "Input type", "Result", "Risk", "Risk score"]
        st.dataframe(frame, use_container_width=True, hide_index=True)
    else:
        st.info("No analyses yet. Open Analyze to check your first message or URL.")
    st.subheader("How it works")
    a, b, c = st.columns(3)
    a.markdown("**1. Submit**\n\nPaste a suspicious message or URL.")
    b.markdown("**2. Analyze**\n\nTrained ML models look for spam and phishing patterns.")
    c.markdown("**3. Understand**\n\nGenAI explains the evidence and suggests safe actions.")


elif page == "Analyze":
    st.title("Analyze a message or URL")
    st.write("Enter a message, a website address, or both. You can use the examples to test the application.")
    examples = {
        "Prize message example": (
            "Congratulations! You have won a cash prize. Claim now and verify your bank account immediately.",
            "http://claim-reward-example.com/verify"
        ),
        "Job offer example": (
            "Work from home and earn a guaranteed income. Pay a small registration fee today to secure your position.",
            ""
        ),
        "Ordinary message example": (
            "Hi, are we still meeting at the library at 3 pm? I will bring the notes.",
            ""
        )
    }
    selected = st.selectbox("Load a sample (optional)", ["Choose an example"] + list(examples))
    if selected in examples:
        st.session_state.sample_text, st.session_state.sample_url = examples[selected]
    with st.form("analysis_form"):
        message = st.text_area(
            "Message or email content",
            value=st.session_state.get("sample_text", ""),
            height=170,
            placeholder="Paste the suspicious message here..."
        )
        url = st.text_input(
            "URL (optional)",
            value=st.session_state.get("sample_url", ""),
            placeholder="https://example.com"
        )
        submitted = st.form_submit_button("Analyze content", type="primary", use_container_width=True)
    if submitted:
        models = load_current_models()
        if models:
            text_model, url_model, _ = models
            try:
                result = core.analyze(message, url, text_model, url_model)
                with st.spinner("Preparing explanation..."):
                    explanation, used_genai = generate_explanation(result)
                analysis_id = db.save_analysis(user["id"], result, explanation, used_genai)
                st.session_state.last_result = result
                st.session_state.last_explanation = explanation
                st.session_state.last_genai_used = used_genai
                st.session_state.last_analysis_id = analysis_id
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")

    if "last_result" in st.session_state:
        result = st.session_state.last_result
        st.divider()
        st.subheader("Analysis report")
        left, right = st.columns([1, 2])
        with left:
            show_risk_badge(result["risk_level"])
            st.metric("Risk score", f"{result['risk_score']}%")
            st.caption("Prototype heuristic score, not a calibrated probability.")
        with right:
            st.markdown(f"**{result['classification']}**")
            st.write(st.session_state.last_explanation)
            st.caption("Explanation: " + ("Live Generative AI" if st.session_state.last_genai_used else "Evidence-based fallback"))
        st.subheader("Detected indicators")
        if result["indicators"]:
            for item in result["indicators"]:
                st.warning(item)
        else:
            st.success("No rule-based warning indicators were detected.")
        st.subheader("Individual model results")
        if result["components"]:
            st.dataframe(pd.DataFrame(result["components"]), use_container_width=True, hide_index=True)
        st.subheader("Recommended actions")
        for item in [
            "Do not share passwords, PINs, OTPs, or banking information.",
            "Verify the sender through an official website or phone number.",
            "Avoid opening links when you are unsure who sent them.",
            "Report suspected fraud to the relevant platform or organization."
        ]:
            st.write("• " + item)
        report = {
            "analysis_id": st.session_state.last_analysis_id,
            "result": result,
            "explanation": st.session_state.last_explanation,
            "genai_used": st.session_state.last_genai_used
        }
        st.download_button(
            "Download this report as JSON",
            data=json.dumps(report, indent=2),
            file_name=f"scamshield_report_{st.session_state.last_analysis_id}.json",
            mime="application/json"
        )


elif page == "History & Reports":
    st.title("Analysis history")
    rows = db.get_history(user["id"], 500)
    if not rows:
        st.info("Your analysis history will appear here.")
    else:
        frame = pd.DataFrame(rows)
        display = frame[["id", "created_at", "input_type", "classification", "risk_level", "risk_score"]].copy()
        display.columns = ["ID", "Date", "Input type", "Classification", "Risk", "Score"]
        st.dataframe(display, use_container_width=True, hide_index=True)
        csv_data = frame.to_csv(index=False).encode("utf-8")
        st.download_button("Export all history as CSV", csv_data, "scamshield_history.csv", "text/csv")
        selected_id = st.number_input("Enter an analysis ID to view or delete", min_value=1, step=1)
        match = next((row for row in rows if row["id"] == selected_id), None)
        if match:
            with st.expander("View selected analysis", expanded=True):
                st.write("**Submitted message:**", match["submitted_text"] or "Not provided")
                st.write("**Submitted URL:**", match["submitted_url"] or "Not provided")
                st.write("**Result:**", match["classification"])
                st.write("**Explanation:**", match["explanation"])
                if st.button("Delete this analysis", type="secondary"):
                    db.delete_analysis(user["id"], int(selected_id))
                    st.success("Analysis deleted.")
                    st.rerun()


elif page == "Model Lab":
    st.title("Model Lab and Evaluation")
    st.write("Train the models, compare algorithms, and review their held-out test performance.")
    if st.button("Train / retrain models", type="primary", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()
        try:
            report = core.train_all(lambda fraction, message: (progress.progress(fraction), status.info(message)))
            st.success("Training and evaluation completed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.exception(exc)
    if core.artifacts_ready():
        _, _, report = core.load_models()
        st.success("Trained model files are available.")
        st.caption("The test set is held out from training using an 80/20 stratified random split.")
        for key, title in [("text", "Text classification"), ("url", "URL phishing classification")]:
            section = report[key]
            st.subheader(title)
            st.write(f"Selected model: **{section['selected_model']}**")
            st.write(f"Dataset rows: **{section['dataset_rows']:,}**")
            comparison = []
            for name, metrics in section["candidates"].items():
                comparison.append({
                    "Model": name,
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1": metrics["f1"]
                })
            st.dataframe(pd.DataFrame(comparison).set_index("Model"), use_container_width=True)
            best = section["candidates"][section["selected_model"]]
            st.write("Confusion matrix (rows = actual class, columns = predicted class)")
            st.dataframe(
                pd.DataFrame(best["confusion_matrix"],
                    index=["Actual legitimate/ham", "Actual spam/phishing"],
                    columns=["Predicted legitimate/ham", "Predicted spam/phishing"]),
                use_container_width=True
            )
            with st.expander("Detailed classification report"):
                st.json(best["classification_report"])
        st.download_button(
            "Download evaluation report",
            data=json.dumps(report, indent=2),
            file_name="scamshield_model_evaluation.json",
            mime="application/json"
        )
    else:
        st.warning("No trained models found. Select Train / retrain models to download the datasets and train the classifiers.")
        st.info("First-time training requires an internet connection and may take several minutes.")


elif page == "About":
    st.title("About AI ScamShield")
    st.write("""
    AI ScamShield is an academic project that combines machine learning and Generative AI
    to help users review suspicious text messages and URLs.

    **Machine learning:** TF-IDF text representations with Logistic Regression and
    Multinomial Naive Bayes. The best model is selected using held-out F1 score.

    **Generative AI:** An optional language model produces a plain-language explanation
    from the model outputs and detected indicators. If the API is unavailable, a local
    evidence-based explanation is used.

    **Data and privacy:** User accounts and analysis history are stored in a local SQLite
    database. Submitted content is sent to the configured LLM provider only when a live
    API key is configured. Avoid entering private information.

    **Important limitation:** The SMS dataset distinguishes spam from legitimate messages,
    not scams from non-scams. The URL model learns patterns from its dataset and does not
    visit websites or verify their current safety. A low-risk result is not proof that
    content is safe.
    """)
    st.subheader("Dataset references")
    st.markdown("""
    - [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
    - [Phishing URL dataset repository](https://github.com/RajaMuhammadAwais/phishing-url-dataset)
    - [LegitPhish research dataset](https://data.mendeley.com/datasets/hx4m73v2sf/2)
    """)
    st.subheader("Generative AI configuration")
    if os.getenv("OPENAI_API_KEY"):
        st.success("An OpenAI API key is configured. Live explanations will be attempted.")
    else:
        st.info("No OpenAI API key found. The application uses its local evidence-based explanation fallback.")
