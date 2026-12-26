"""
Upgrades 1, 2 & 3 — Streamlit Web Interface with Policy PDF & Live CV Support.
"""

import json
import os
import sys
import tempfile

import streamlit as st

sys.path.append(os.path.dirname(__file__))

from cv.detector import analyze_damage_image  # noqa: E402
from main import process_claim  # noqa: E402

CAR_IMAGE_URL = (
    "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=200&q=80"
)

st.set_page_config(
    page_title="Auto-Adjuster AI",
    page_icon=CAR_IMAGE_URL,
    layout="centered",
)

col1, col2 = st.columns([1, 5], vertical_alignment="center")
with col1:
    st.image(CAR_IMAGE_URL, width=90)
with col2:
    st.title("Auto-Adjuster AI")

st.write(
    "Upload a car damage photo (Live CV) or a CV JSON, plus an optional insurance "
    "policy PDF to generate automated coverage decisions."
)

uploaded_image = st.file_uploader(
    "Upload Car Damage Photo (JPG/PNG — Live CV)", type=["jpg", "jpeg", "png"]
)
uploaded_file = st.file_uploader("Or Upload CV Damage JSON", type=["json"])
uploaded_policy = st.file_uploader(
    "Upload Insurance Policy (PDF or TXT — optional)", type=["pdf", "txt"]
)
use_sample = st.checkbox("Or use default sample claim (CLM-TEST-001)", value=True)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Uploaded Vehicle Photo", width=320)

if st.button("Process Claim", type="primary"):
    json_path = None
    policy_path = None
    claim_id = "CLM-TEST-001"

    if uploaded_image is not None:
        ext = os.path.splitext(uploaded_image.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext, mode="wb") as tmp:
            tmp.write(uploaded_image.getvalue())
            img_path = tmp.name

        with st.spinner("Running Live Computer Vision damage detection..."):
            cv_result = analyze_damage_image(img_path, claim_id=claim_id)
        st.info(f"CV Source: {cv_result.get('source', 'live')}")

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".json", mode="w", encoding="utf-8"
        ) as tmp:
            json.dump(cv_result, tmp)
            json_path = tmp.name
    elif uploaded_file is not None:
        raw_data = json.load(uploaded_file)
        claim_id = raw_data.get("claim_id", "CLM-TEST-001")
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".json", mode="w", encoding="utf-8"
        ) as tmp:
            json.dump(raw_data, tmp)
            json_path = tmp.name
    elif use_sample and os.path.exists("src/mock_cv_output.json"):
        json_path = "src/mock_cv_output.json"
    else:
        st.error("Please upload a photo, a JSON file, or enable the sample claim.")

    if uploaded_policy is not None:
        ext = os.path.splitext(uploaded_policy.name)[1] or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext, mode="wb") as tmp:
            tmp.write(uploaded_policy.read())
            policy_path = tmp.name

    if json_path:
        with st.spinner("Analyzing damages against policy rules..."):
            report = process_claim(claim_id, json_path, policy_path=policy_path)

        st.subheader(f"Claim Report: {report['claim_id']}")
        if report["status"] == "ROUTED_TO_HUMAN":
            st.warning(f"Routed to Human Adjuster: {report['reason']}")
        else:
            st.success("Automated Processing Complete")
            for idx, item in enumerate(report["results"], start=1):
                with st.expander(
                    f"Finding {idx}: {item['damage_type'].title()} on "
                    f"{item['part'].title()} (Confidence: {item['confidence_tier']})",
                    expanded=True,
                ):
                    st.markdown(f"**AI Decision:** {item['decision']}")
                    st.markdown(f"**Matched Policy Rule:**\n> {item['matched_rule']}")
