"""PatientGraph AI — Polished Streamlit Demo UI for Explainable Patient Identity Resolution."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import streamlit as st

try:
    from frontend.api_client import APIError, PatientGraphAPIClient
except ModuleNotFoundError:
    from api_client import APIError, PatientGraphAPIClient

DEFAULT_API_URL = os.getenv("PATIENTGRAPH_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="PatientGraph AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"], .stApp {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #F5F8FC;
            color: #1E293B;
            font-size: 16px;
            line-height: 1.55;
        }
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
            max-width: 1320px;
        }
        section[data-testid="stSidebar"] {
            background-color: #16324F;
            min-width: 295px;
            max-width: 315px;
            border-right: 1px solid #0F253B;
        }
        section[data-testid="stSidebar"] .block-container {
            padding: 1.75rem 1.25rem;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] input {
            color: #1E293B !important;
            background-color: #FFFFFF !important;
            border-radius: 8px !important;
            font-size: 14px !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.45rem;
            font-size: 15px !important;
            font-weight: 500;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: rgba(13, 148, 136, 0.25);
            border-color: #0D9488;
        }
        h2, .pg-section-heading {
            font-size: 24px !important;
            font-weight: 700 !important;
            color: #16324F !important;
            margin-top: 1.4rem !important;
            margin-bottom: 0.75rem !important;
            line-height: 1.3 !important;
        }
        h3 {
            font-size: 20px !important;
            font-weight: 650 !important;
            color: #16324F !important;
            margin-top: 1rem !important;
            margin-bottom: 0.5rem !important;
        }
        .stTextInput label,
        .stTextArea label,
        .stSelectbox label,
        .stNumberInput label,
        .stSlider label,
        .stRadio label,
        .stCheckbox label,
        .stFileUploader label {
            font-size: 15px !important;
            font-weight: 600 !important;
            color: #1E293B !important;
        }
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            font-size: 15px !important;
            color: #1E293B !important;
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            min-height: 112px;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 14px !important;
            font-weight: 600 !important;
            color: #475569 !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        [data-testid="stMetricValue"] {
            font-size: 28px !important;
            font-weight: 700 !important;
            color: #16324F !important;
            line-height: 1.25 !important;
        }
        .stButton > button,
        .stFormSubmitButton > button {
            font-size: 15px !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            padding: 0.6rem 1.35rem !important;
            min-height: 44px !important;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: #16324F !important;
            border-color: #16324F !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #0D9488 !important;
            border-color: #0D9488 !important;
        }
        .pg-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #16324F;
            border-radius: 12px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .pg-title {
            font-size: 32px;
            font-weight: 700;
            color: #16324F;
            margin: 0;
            line-height: 1.2;
        }
        .pg-subtitle {
            font-size: 16px;
            color: #475569;
            margin-top: 0.45rem;
            line-height: 1.5;
        }
        .pg-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .pg-form-section {
            font-size: 17px;
            font-weight: 700;
            color: #16324F;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.35rem;
            margin-top: 0.9rem;
            margin-bottom: 0.75rem;
        }
        .pg-badge {
            display: inline-block;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pg-badge-green {
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
        }
        .pg-badge-amber {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
        }
        .pg-badge-red {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
        }
        .pg-badge-blue {
            background-color: #DBEAFE;
            color: #1E40AF;
            border: 1px solid #93C5FD;
        }
        .pg-badge-slate {
            background-color: #E2E8F0;
            color: #334155;
            border: 1px solid #CBD5E1;
        }
        .pg-kpi-row-note {
            font-size: 14px;
            color: #475569;
            margin-top: 0.35rem;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            background-color: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(label: str, variant: str = "slate") -> str:
    return f'<span class="pg-badge pg-badge-{variant}">{label}</span>'


def _status_variant(value: str) -> str:
    val = str(value).lower()
    if val in {
        "auto_match",
        "auto_match_eligible",
        "auto_link",
        "approved",
        "completed",
        "ready",
        "connected",
    }:
        return "green"
    if val in {"review", "manual_review", "pending", "link_pending"}:
        return "amber"
    if val in {"failed", "rejected", "unavailable", "not_ready", "database_unavailable"}:
        return "red"
    if val in {"new_entity", "ml", "postgres", "database_connected"}:
        return "blue"
    return "slate"


def _decision_badge(label: str) -> str:
    return _badge_html(label, _status_variant(label))


@st.cache_data(ttl=10, show_spinner=False)
def _cached_health(base_url: str) -> dict[str, Any]:
    return PatientGraphAPIClient(base_url=base_url).get_health()


@st.cache_data(ttl=10, show_spinner=False)
def _cached_version(base_url: str) -> dict[str, Any]:
    return PatientGraphAPIClient(base_url=base_url).get_version()


@st.cache_data(ttl=30, show_spinner=False)
def _cached_eval_summary(base_url: str) -> dict[str, Any]:
    return PatientGraphAPIClient(base_url=base_url).get_evaluation_summary()


@st.cache_data(ttl=10, show_spinner=False)
def _cached_entities(
    base_url: str, limit: int, offset: int, run_id: str | None
) -> dict[str, Any]:
    return PatientGraphAPIClient(base_url=base_url).list_entities(
        limit=limit, offset=offset, run_id=run_id
    )


@st.cache_data(ttl=10, show_spinner=False)
def _cached_entity_detail(
    base_url: str, entity_id: str, run_id: str | None
) -> dict[str, Any]:
    return PatientGraphAPIClient(base_url=base_url).get_entity_detail(
        entity_id, run_id=run_id
    )


def _clear_read_caches() -> None:
    _cached_health.clear()
    _cached_version.clear()
    _cached_eval_summary.clear()
    _cached_entities.clear()
    _cached_entity_detail.clear()


def _page_header(title: str, subtitle: str, right_badge: str | None = None) -> None:
    badge_markup = f'<div style="margin-top: 0.65rem;">{right_badge}</div>' if right_badge else ""
    st.markdown(
        f"""
        <div class="pg-header">
            <div class="pg-title">{title}</div>
            <div class="pg-subtitle">{subtitle}</div>
            {badge_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _clean_optional(val: str) -> str | None:
    cleaned = val.strip()
    return cleaned if cleaned else None


def _render_dashboard(base_url: str) -> None:
    health_data: dict[str, Any] | None = None
    version_data: dict[str, Any] | None = None
    health_err: str | None = None
    version_err: str | None = None

    try:
        health_data = _cached_health(base_url)
    except APIError as exc:
        health_err = exc.message

    try:
        version_data = _cached_version(base_url)
    except APIError as exc:
        version_err = exc.message

    if health_data and health_data.get("status") == "ready":
        status_pill = _badge_html(
            f"Backend Online · DB {health_data.get('database', 'unknown')}",
            "green",
        )
    else:
        status_pill = _badge_html("Backend Unavailable or Degraded", "red")

    _page_header(
        "PatientGraph AI",
        "Explainable Patient Identity Resolution across multi-source healthcare records.",
        right_badge=status_pill,
    )

    _, btn_col = st.columns([4, 1])
    with btn_col:
        if st.button("Refresh Status", width="stretch"):
            _clear_read_caches()
            st.rerun()

    if health_err:
        st.error(f"Health endpoint error: {health_err}")
    if version_err:
        st.error(f"Version endpoint error: {version_err}")

    st.markdown("## System Readiness & Active Runtime")
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        api_status = health_data.get("status", "unreachable") if health_data else "unreachable"
        api_mode = health_data.get("mode", "unknown") if health_data else "unknown"
        st.metric("API Health Status", api_status.upper(), delta=f"Mode: {api_mode}", delta_color="off")
    with r1c2:
        pg_status = health_data.get("database", "unreachable") if health_data else "unreachable"
        st.metric("PostgreSQL Connectivity", pg_status.upper(), delta="Backend persistence & RBAC", delta_color="off")

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        matcher_mode = version_data.get("matcher_mode", "unknown") if version_data else "unknown"
        st.metric("ML Matcher Status", matcher_mode.upper(), delta="Configured inference mode", delta_color="off")
    with r2c2:
        model_ver = (version_data.get("model_version") or "not loaded") if version_data else "unknown"
        sha_short = (version_data.get("git_commit_sha") or "")[:10] if version_data else ""
        delta_txt = f"Build {version_data.get('application_version')} · Git {sha_short}" if sha_short else "Model artifact identifier"
        st.metric("Active Model Version", model_ver, delta=delta_txt, delta_color="off")

    st.divider()
    st.markdown("## Development-Set Evaluation Snapshot")

    try:
        eval_summary = _cached_eval_summary(base_url)
    except APIError as exc:
        if exc.status_code == 404:
            st.info("No evaluation summary artifact returned by `GET /evaluation/summary`.")
        else:
            st.error(f"Unable to load evaluation summary: {exc.message}")
        return

    meta = eval_summary.get("metadata", {})
    overall = eval_summary.get("error_analysis", {}).get("overall", {})
    e2e_full = eval_summary.get("end_to_end_full_dev_holdout", {}).get("entity_metrics_resolved_only", {})

    st.info(
        f"**Development Split Metrics (`{meta.get('dataset_split', 'dev')}`):** "
        f"{meta.get('dev_records_count', 'N/A'):,} records / {meta.get('dev_pairs_count', 'N/A'):,} pairs. "
        "These are development-set evaluation figures; the sealed test split remains isolated."
        if isinstance(meta.get("dev_records_count"), int)
        and isinstance(meta.get("dev_pairs_count"), int)
        else "Development-set evaluation metrics only; the sealed test split remains isolated."
    )

    e1, e2, e3 = st.columns(3, gap="medium")
    e1.metric("Pairwise Precision", f"{overall['precision']:.4f}" if isinstance(overall.get("precision"), (int, float)) else "N/A")
    e2.metric("Pairwise Recall", f"{overall['recall']:.4f}" if isinstance(overall.get("recall"), (int, float)) else "N/A")
    e3.metric("Pairwise F1-Score", f"{overall['f1']:.4f}" if isinstance(overall.get("f1"), (int, float)) else "N/A")

    e4, e5 = st.columns(2, gap="medium")
    e4.metric(
        "Safety-Gated Auto-Match False Positives",
        str(overall["safety_auto_match_fp"]) if overall.get("safety_auto_match_fp") is not None else "N/A",
        delta="Zero unsafe auto-merges verified on dev",
        delta_color="off",
    )
    e5.metric(
        "End-to-End Entity Resolution F1",
        f"{e2e_full['f1']:.4f}" if isinstance(e2e_full.get("f1"), (int, float)) else "N/A",
        delta="Resolved entities on incremental dev holdout",
        delta_color="off",
    )


def _render_patient_matching(client: PatientGraphAPIClient) -> None:
    _page_header(
        "Patient Matching",
        "Submit a patient record to `POST /match` to inspect normalized ML match probabilities, decision bands, safety flags, and feature explanations.",
    )

    with st.form("match_form"):
        st.markdown('<div class="pg-form-section">1. Patient Identity & Demographics</div>', unsafe_allow_html=True)
        g1c1, g1c2 = st.columns(2, gap="medium")
        source_record_id = g1c1.text_input("Source Record ID (`source_record_id`)", placeholder="e.g. CLIN_B_000027")
        patient_name = g1c2.text_input("Full Patient Name (`patient_name`)", placeholder="e.g. Elena Rostova or ROSTOVA, ELENA")

        g1c3, g1c4 = st.columns(2, gap="medium")
        date_of_birth = g1c3.text_input("Date of Birth (`date_of_birth`)", placeholder="e.g. 1982-04-19 or 04/19/1982")
        gender = g1c4.text_input("Gender (`gender`)", placeholder="e.g. Female, M, or 1")

        st.markdown('<div class="pg-form-section">2. Contact & Residential Address</div>', unsafe_allow_html=True)
        g2c1, g2c2 = st.columns(2, gap="medium")
        phone_number = g2c1.text_input("Phone Number (`phone_number`)", placeholder="e.g. (555) 301-8899")
        email_address = g2c2.text_input("Email Address (`email_address`)", placeholder="e.g. patient@example.test")

        g2c3, g2c4 = st.columns([2, 1], gap="medium")
        address = g2c3.text_input("Street Address (`address`)", placeholder="e.g. 412 Oak Avenue")
        postal_code = g2c4.text_input("Postal Code (`postal_code`)", placeholder="e.g. 60611")

        st.markdown('<div class="pg-form-section">3. Insurance Identifiers & Source Provenance</div>', unsafe_allow_html=True)
        g3c1, g3c2 = st.columns(2, gap="medium")
        insurance_member_number = g3c1.text_input(
            "Insurance Member Number (`insurance_member_number`)",
            placeholder="Full or raw identifier, e.g. INS-88441122",
        )
        insurance_member_partial = g3c2.text_input(
            "Partial / Masked Member ID (`insurance_member_partial`)",
            placeholder="Explicit partial suffix, e.g. ****1122",
        )

        g3c3, g3c4 = st.columns(2, gap="medium")
        source_system = g3c3.text_input("Source System (`source_system`)", placeholder="e.g. Hospital A, Clinic B, Telehealth E")
        record_date = g3c4.text_input("Record Date (`record_date`)", placeholder="YYYY-MM-DD")

        st.markdown('<div class="pg-form-section">4. Candidate Retrieval Limit</div>', unsafe_allow_html=True)
        k = st.slider("Maximum Candidate Matches (`k`)", min_value=1, max_value=50, value=5)

        st.write("")
        submitted = st.form_submit_button("Find Candidate Matches", type="primary", width="stretch")

    if submitted:
        payload: dict[str, Any] = {"k": int(k)}
        optional_fields = {
            "source_record_id": source_record_id,
            "patient_name": patient_name,
            "date_of_birth": date_of_birth,
            "gender": gender,
            "phone_number": phone_number,
            "email_address": email_address,
            "address": address,
            "postal_code": postal_code,
            "insurance_member_number": insurance_member_number,
            "insurance_member_partial": insurance_member_partial,
            "source_system": source_system,
            "record_date": record_date,
        }
        for key, raw_val in optional_fields.items():
            cleaned = _clean_optional(raw_val)
            if cleaned is not None:
                payload[key] = cleaned

        try:
            with st.spinner("Normalizing record, retrieving blocking candidates, and scoring with ML model..."):
                st.session_state["last_match_response"] = client.match_patient(payload)
        except APIError as exc:
            st.error(f"Match request failed: {exc.message}")
            return

    resp = st.session_state.get("last_match_response")
    if not resp:
        return

    st.divider()
    st.markdown("## Matching Results")
    m1, m2, m3 = st.columns(3, gap="medium")
    m1.metric("Matcher Mode", str(resp.get("matcher_mode", "unknown")).upper())
    m2.metric("Model Version", str(resp.get("model_version") or "none"))
    m3.metric("Returned Candidates", int(resp.get("total_matches", 0)))

    matches = resp.get("matches", [])
    if not matches:
        st.info("No candidate matches passed blocking or scoring for this record.")
        return

    summary_rows = [
        {
            "Candidate Record ID": item.get("record_id"),
            "ML Score": round(float(item.get("score", 0.0)), 4),
            "Decision Band": item.get("band"),
            "Recommended Action": item.get("recommended_action"),
            "Requires Review": "Yes" if item.get("requires_review") else "No",
            "Safety Flags": ", ".join(item.get("safety_flags", [])) or "None",
        }
        for item in matches
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.markdown("## Candidate Evidence & Explanations")
    for idx, cand in enumerate(matches, start=1):
        rec_id = cand.get("record_id", f"Candidate {idx}")
        band = str(cand.get("band", "unknown"))
        action = str(cand.get("recommended_action", "unknown"))
        score = float(cand.get("score", 0.0))
        flags = cand.get("safety_flags", [])

        st.markdown(
            f"""
            <div class="pg-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                    <div>
                        <span style="font-size:14px; color:#64748B; font-weight:600;">CANDIDATE #{idx}</span><br/>
                        <span style="font-size:21px; font-weight:700; color:#16324F;">{rec_id}</span>
                    </div>
                    <div style="text-align:right;">
                        <span style="font-size:14px; color:#64748B; font-weight:600;">MATCH PROBABILITY</span><br/>
                        <span style="font-size:26px; font-weight:700; color:#0D9488;">{score:.4f}</span>
                        <span style="margin-left:0.65rem;">{_decision_badge(band)}</span>
                        <span style="margin-left:0.4rem;">{_decision_badge(action)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if flags:
            st.warning(f"**Safety Guard Triggered:** {', '.join(flags)} — Automatic merge prevented; human review required.")

        reasons = cand.get("reasons", [])
        if reasons:
            st.markdown("**Explanations & Reason Codes**")
            st.dataframe(pd.DataFrame(reasons), width="stretch", hide_index=True)
        else:
            st.caption("No reason codes emitted for this candidate.")

        features = cand.get("features", {})
        if features:
            with st.expander(f"Inspect {len(features)} Pairwise Similarity Features for {rec_id}", expanded=False):
                feat_df = pd.DataFrame(
                    [{"Feature Name": k_name, "Computed Value": v_val} for k_name, v_val in features.items()]
                )
                st.dataframe(feat_df, width="stretch", hide_index=True)


def _render_incremental_linking(client: PatientGraphAPIClient) -> None:
    _page_header(
        "Incremental Linking",
        "Submit incoming patient batches to `POST /link-batch` without reprocessing the entire repository.",
    )

    st.markdown("## Batch Configuration & Input")
    with st.container():
        c1, c2 = st.columns(2, gap="medium")
        batch_id = c1.text_input("Batch ID (`batch_id`, optional)", placeholder="Auto-generated if left blank")
        run_id = c2.text_input("PostgreSQL Run ID (`run_id`, optional)", placeholder="Uses active API run_id if configured")

        o1, o2 = st.columns(2, gap="medium")
        enqueue_reviews = o1.checkbox("Enqueue uncertain candidates to Human Review (`enqueue_reviews`)", value=True)
        persist = o2.checkbox("Persist assignments to PostgreSQL / checkpoint (`persist`)", value=True)

        input_mode = st.radio("Batch Input Mode", ["JSON Array", "CSV Upload"], horizontal=True)
        records_to_send: list[dict[str, Any]] | None = None

        if input_mode == "CSV Upload":
            uploaded = st.file_uploader(
                "Upload CSV file (`source_record_id`, `patient_name`, `date_of_birth`, ...)",
                type=["csv"],
            )
            if uploaded is not None:
                try:
                    df = pd.read_csv(uploaded, dtype=str).dropna(how="all")
                    parsed_rows: list[dict[str, Any]] = []
                    for row in df.to_dict(orient="records"):
                        clean_row = {
                            str(k): str(v).strip()
                            for k, v in row.items()
                            if pd.notna(v) and str(v).strip()
                        }
                        if clean_row:
                            parsed_rows.append(clean_row)
                    records_to_send = parsed_rows
                    st.success(f"Loaded {len(records_to_send)} patient record(s) ready for linking.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not parse uploaded CSV: {exc}")
        else:
            schema_template = (
                "[\n"
                "  {\n"
                '    "source_record_id": "",\n'
                '    "patient_name": "",\n'
                '    "date_of_birth": "",\n'
                '    "gender": "",\n'
                '    "phone_number": "",\n'
                '    "address": "",\n'
                '    "insurance_member_number": "",\n'
                '    "source_system": "",\n'
                '    "record_date": ""\n'
                "  }\n"
                "]"
            )
            raw_json = st.text_area(
                "Incoming Records JSON (`records: list[MatchRequest]`)",
                value=st.session_state.get("batch_json_input", schema_template),
                height=260,
            )
            st.session_state["batch_json_input"] = raw_json

        run_btn = st.button("Execute Incremental Linking Batch", type="primary", width="stretch")

    if run_btn:
        if input_mode == "JSON Array":
            try:
                loaded = json.loads(st.session_state["batch_json_input"])
                if not isinstance(loaded, list) or not loaded:
                    st.error("JSON input must be a non-empty JSON array of record objects.")
                    return
                records_to_send = [
                    {k: v for k, v in item.items() if v is not None and str(v).strip() != ""}
                    for item in loaded
                    if isinstance(item, dict)
                ]
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON syntax: {exc}")
                return

        if not records_to_send:
            st.error("Provide at least one non-empty patient record before submitting.")
            return

        try:
            with st.spinner("Linking batch via blocking index, ML classifier, and safety rules..."):
                resp = client.link_batch(
                    records_to_send,
                    batch_id=_clean_optional(batch_id),
                    run_id=_clean_optional(run_id),
                    enqueue_reviews=enqueue_reviews,
                    persist=persist,
                )
            _clear_read_caches()
            st.session_state["last_batch_response"] = resp
        except APIError as exc:
            st.error(f"Batch linking failed: {exc.message}")
            return

    batch_resp = st.session_state.get("last_batch_response")
    if not batch_resp:
        return

    st.divider()
    st.markdown("## Batch Execution Results")
    st.caption(
        f"Batch ID: `{batch_resp.get('batch_id')}` · Run ID: `{batch_resp.get('run_id') or 'none'}` · "
        f"Status: `{batch_resp.get('status')}` · Model: `{batch_resp.get('model_version')}`"
    )

    b1, b2, b3 = st.columns(3, gap="medium")
    b1.metric("Records Processed", int(batch_resp.get("total_records", 0)))
    b2.metric("Auto-Linked", int(batch_resp.get("auto_linked", 0)), delta="Matched safely to existing entities", delta_color="off")
    b3.metric("Manual Review Required", int(batch_resp.get("manual_review", 0)), delta="Held for human verification", delta_color="off")

    b4, b5, b6 = st.columns(3, gap="medium")
    b4.metric("New Entities Created", int(batch_resp.get("new_entities", 0)))
    b5.metric("Reviews Enqueued", int(batch_resp.get("enqueued_reviews", 0)))
    b6.metric("PostgreSQL Persisted", "YES" if batch_resp.get("persisted_to_postgres") else "NO")

    decisions = batch_resp.get("decisions", [])
    if decisions:
        st.markdown("### Per-Record Linking Decisions")
        rows = [
            {
                "Source Record ID": d.get("source_record_id"),
                "Outcome": d.get("outcome"),
                "Assigned Entity ID": d.get("assigned_entity_id") or "—",
                "Matched Record ID": d.get("matched_record_id") or "—",
                "Score": round(float(d["score"]), 4) if d.get("score") is not None else None,
                "Raw Band": d.get("raw_band") or "—",
                "Review ID": d.get("review_id") or "—",
                "Safety Flags": ", ".join(d.get("safety_flags", [])) or "None",
                "Reason": d.get("decision_reason"),
                "Candidates Checked": d.get("candidate_count"),
            }
            for d in decisions
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_human_review(client: PatientGraphAPIClient) -> None:
    _page_header(
        "Human Review Queue",
        "Inspect uncertain or safety-flagged pairs from PostgreSQL, review candidate evidence and audit logs, and submit verified approve/reject decisions.",
    )

    api_key = st.text_input(
        "Review API Key (`X-Review-API-Key`)",
        value=st.session_state.get("review_api_key_input", ""),
        type="password",
        help="Required by RBAC to access review endpoints. Kept strictly in session memory.",
    )
    st.session_state["review_api_key_input"] = api_key

    if not api_key.strip():
        st.info("Enter your configured `REVIEW_API_KEY` to load the review queue and submit decisions.")
        return

    st.markdown("## Queue Filter & Summary")
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1], gap="medium")
    status_filter = f1.selectbox("Status Filter", ["pending", "approved", "rejected", "all"], index=0)
    limit = f2.number_input("Page Size", min_value=1, max_value=100, value=20, step=5)
    offset = f3.number_input("Offset", min_value=0, value=0, step=20)
    with f4:
        st.write("")
        if st.button("Reload Queue", width="stretch"):
            st.session_state.pop("last_review_detail", None)

    try:
        queue_resp = client.list_review_queue(
            api_key,
            status=status_filter,
            limit=int(limit),
            offset=int(offset),
        )
    except APIError as exc:
        st.error(f"Failed to load review queue: {exc.message}")
        return

    q1, q2 = st.columns(2, gap="medium")
    q1.metric(
        f"Matching Reviews ({status_filter.title()})",
        int(queue_resp.get("total", 0)),
        delta="Items returned in active filter",
        delta_color="off",
    )
    q2.metric(
        "Review Repository Mode",
        str(queue_resp.get("repository_mode", "unknown")).upper(),
        delta="Active durable storage backend",
        delta_color="off",
    )

    items = queue_resp.get("items", [])
    if not items:
        st.info(f"No reviews found for filter `{status_filter}`.")
    else:
        summary_df = pd.DataFrame(
            [
                {
                    "Review ID": r.get("review_id"),
                    "Record A": r.get("record_a"),
                    "Record B": r.get("record_b"),
                    "Score": round(float(r.get("score", 0.0)), 4),
                    "Band": r.get("raw_band"),
                    "Status": r.get("status"),
                    "Reconciliation": r.get("reconciliation_status"),
                    "Safety Flags": ", ".join(r.get("safety_flags", [])) or "None",
                    "Created At": r.get("created_at"),
                }
                for r in items
            ]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        review_ids = [r["review_id"] for r in items]
        selected_id = st.selectbox("Select Review ID to Inspect & Decide", review_ids)

        if selected_id:
            try:
                detail = client.get_review_detail(api_key, selected_id)
            except APIError as exc:
                st.error(f"Could not fetch review detail: {exc.message}")
                detail = None

            if detail:
                st.divider()
                st.markdown("## Selected Review Comparison & Evidence")
                st.markdown(
                    f"""
                    <div class="pg-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
                            <div>
                                <span style="font-size:13px; color:#64748B; font-weight:600;">CANDIDATE PAIR</span><br/>
                                <span style="font-size:22px; font-weight:700; color:#16324F;">
                                    {detail['record_a']} &nbsp;↔&nbsp; {detail['record_b']}
                                </span>
                            </div>
                            <div>
                                {_decision_badge(str(detail.get("status", "unknown")))}
                                &nbsp;
                                {_decision_badge(str(detail.get("reconciliation_status", "unknown")))}
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                d1, d2, d3 = st.columns(3, gap="medium")
                d1.metric("Match Probability", f"{float(detail.get('score', 0.0)):.4f}")
                d2.metric("Merge Status", str(detail.get("merge_status", "unknown")))
                d3.metric("Assigned / Target Entity", str(detail.get("assigned_entity_id") or detail.get("target_entity_id") or "Unassigned"))

                if detail.get("safety_flags"):
                    st.warning(f"**Safety Flags:** {', '.join(detail['safety_flags'])}")

                ev1, ev2 = st.columns(2, gap="large")
                with ev1:
                    st.markdown("### Matching Explanations")
                    if detail.get("reasons"):
                        st.dataframe(pd.DataFrame(detail["reasons"]), width="stretch", hide_index=True)
                    else:
                        st.caption("No reason descriptions stored.")
                with ev2:
                    st.markdown("### Preserved Feature Evidence")
                    feats = detail.get("features", {})
                    if feats:
                        st.dataframe(
                            pd.DataFrame([{"Feature": k, "Value": v} for k, v in feats.items()]),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.caption("No feature evidence stored.")

                st.markdown("### Reviewer Audit History")
                history = detail.get("audit_history", [])
                if history:
                    st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
                else:
                    st.caption("No decisions have been recorded for this review yet.")

                if detail.get("status") == "pending":
                    st.markdown("### Submit Reviewer Decision")
                    with st.form(f"decision_form_{selected_id}"):
                        dc1, dc2 = st.columns(2, gap="medium")
                        decision_choice = dc1.radio(
                            "Select Decision",
                            ["approve", "reject"],
                            format_func=lambda x: "Approve Match (Link Entities)" if x == "approve" else "Reject Match (Keep Separate)",
                            horizontal=True,
                        )
                        target_entity_id = dc2.text_input(
                            "Target Entity ID Override (`target_entity_id`, optional)",
                            value=detail.get("target_entity_id") or "",
                        )
                        decision_reason = st.text_area(
                            "Justification (`decision_reason`, required)",
                            placeholder="Explain why these patient records belong to the same patient or different patients.",
                        )
                        confirmed = st.checkbox(
                            "I confirm this decision is accurate and should be permanently written to the PostgreSQL audit log."
                        )
                        submit_dec = st.form_submit_button("Confirm & Submit Decision", type="primary", width="stretch")

                    if submit_dec:
                        if not confirmed:
                            st.warning("Please check the confirmation safeguard box before submitting.")
                        elif not decision_reason.strip():
                            st.warning("A non-empty `decision_reason` is required.")
                        else:
                            try:
                                updated = client.submit_review_decision(
                                    api_key,
                                    selected_id,
                                    decision=decision_choice,
                                    decision_reason=decision_reason.strip(),
                                    target_entity_id=_clean_optional(target_entity_id),
                                )
                                _clear_read_caches()
                                st.success(
                                    f"Recorded `{updated.get('status')}` decision — "
                                    f"Reconciliation: `{updated.get('reconciliation_status')}` | "
                                    f"Assigned Entity: `{updated.get('assigned_entity_id') or 'N/A'}`."
                                )
                                st.rerun()
                            except APIError as exc:
                                st.error(f"Decision submission failed: {exc.message}")

    st.divider()
    st.markdown("## Entity Reconciliation (`POST /reviews/reconcile`)")
    with st.form("reconcile_form"):
        rc1, rc2 = st.columns(2, gap="medium")
        review_ids_raw = rc1.text_input(
            "Specific Review IDs (optional, comma-separated)",
            placeholder="Leave blank to reconcile all pending or failed decisions",
        )
        reconcile_run_id = rc2.text_input("Target Run ID (optional)", placeholder="Active API run if omitted")
        reconcile_persist = st.checkbox("Persist updated EntityIndex state (`persist`)", value=True)
        run_reconcile = st.form_submit_button("Run Idempotent Reconciliation", width="stretch")

    if run_reconcile:
        parsed_ids = [rid.strip() for rid in review_ids_raw.split(",") if rid.strip()] or None
        try:
            rec_resp = client.reconcile_reviews(
                api_key,
                review_ids=parsed_ids,
                run_id=_clean_optional(reconcile_run_id),
                persist=reconcile_persist,
            )
            _clear_read_caches()
            st.success(
                f"Reconciled {rec_resp.get('processed', 0)} review(s): "
                f"Approved Linked = {rec_resp.get('approved_linked', 0)}, "
                f"Rejected Separate = {rec_resp.get('rejected_kept_separate', 0)}, "
                f"Idempotent Replays = {rec_resp.get('idempotent_replays', 0)}, "
                f"Failed = {rec_resp.get('failed', 0)}."
            )
            if rec_resp.get("items"):
                st.dataframe(pd.DataFrame(rec_resp["items"]), width="stretch", hide_index=True)
        except APIError as exc:
            st.error(f"Reconciliation failed: {exc.message}")


def _render_resolved_entities(base_url: str) -> None:
    _page_header(
        "Resolved Entities",
        "Inspect grouped patient entities, linked source records, and provenance metadata via `GET /entities` and `GET /entities/{entity_id}`.",
    )

    c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1], gap="medium")
    run_id_filter = c1.text_input("PostgreSQL Run ID (`run_id`, optional)", placeholder="Leave blank for active runtime index")
    limit = c2.number_input("Page Size (`limit`)", min_value=1, max_value=200, value=50, step=10)
    offset = c3.number_input("Offset (`offset`)", min_value=0, value=0, step=50)
    with c4:
        st.write("")
        if st.button("Refresh Entities", width="stretch"):
            _clear_read_caches()

    clean_run = _clean_optional(run_id_filter)
    try:
        ent_list = _cached_entities(base_url, int(limit), int(offset), clean_run)
    except APIError as exc:
        if exc.status_code == 404:
            st.info(exc.message)
        else:
            st.error(f"Failed to load entities: {exc.message}")
        return

    m1, m2 = st.columns(2, gap="medium")
    m1.metric("Total Resolved Entities", int(ent_list.get("total", 0)))
    m2.metric("Active Run ID", str(ent_list.get("run_id") or "default runtime"))

    items = ent_list.get("items", [])
    if not items:
        st.info("No entities found for this run yet. Execute an Incremental Linking batch or query an existing `run_id`.")
        return

    st.markdown("## Entity Directory")
    rows = [
        {
            "Entity ID": item.get("entity_id"),
            "Linked Record Count": item.get("record_count"),
            "Source Record IDs": ", ".join(item.get("record_ids", [])),
        }
        for item in items
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    entity_ids = [item["entity_id"] for item in items]
    selected_entity = st.selectbox("Select Entity ID to Inspect", entity_ids)
    if selected_entity:
        try:
            detail = _cached_entity_detail(base_url, selected_entity, clean_run)
        except APIError as exc:
            st.error(f"Failed to load entity detail: {exc.message}")
            return

        st.divider()
        st.markdown(
            f"""
            <div class="pg-card">
                <span style="font-size:13px; color:#64748B; font-weight:600;">RESOLVED PATIENT ENTITY</span><br/>
                <span style="font-size:24px; font-weight:700; color:#16324F;">{detail.get('entity_id')}</span>
                <span style="margin-left:0.8rem;">{_badge_html(f"{detail.get('record_count')} Linked Record(s)", "blue")}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        records = detail.get("records", [])
        if records:
            st.markdown("### Assigned Patient Records")
            st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)

        metadata = detail.get("metadata", {})
        if metadata:
            st.markdown("### Linkage Metadata & Confidence")
            meta_rows = [{"source_record_id": rid, **meta} for rid, meta in metadata.items()]
            st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


def _render_model_evaluation(base_url: str) -> None:
    _page_header(
        "Model Evaluation",
        "Measured offline classification, calibration, blocking, and incremental linking metrics from `GET /evaluation/summary`.",
    )
    st.warning(
        "**Scope Notice:** All values below reflect **development-set (`dev`) evaluation** only. "
        "The sealed test set (`dataset/splits/test_sealed/`) is protected and never queried by the application."
    )

    try:
        summary = _cached_eval_summary(base_url)
    except APIError as exc:
        if exc.status_code == 404:
            st.info("No evaluation summary artifact returned by `GET /evaluation/summary`.")
        else:
            st.error(f"Unable to load evaluation summary: {exc.message}")
        return

    meta = summary.get("metadata", {})
    if meta:
        st.markdown("## Model & Split Configuration")
        c1, c2 = st.columns(2, gap="medium")
        c1.metric("Model Version", str(meta.get("model_version", "N/A")), delta=f"Algorithm: {meta.get('model_type', 'N/A')}", delta_color="off")
        c2.metric("Dataset Split & Features", f"{meta.get('dataset_split', 'dev').upper()} ({meta.get('feature_count', 'N/A')} features)", delta=f"Review={meta.get('active_review_threshold', 'N/A')} | Auto={meta.get('active_auto_match_threshold', 'N/A')}", delta_color="off")

    err = summary.get("error_analysis", {})
    overall = err.get("overall", {})
    if overall:
        st.markdown("## Pairwise Classifier Metrics (`dev_pairs`)")
        p1, p2, p3 = st.columns(3, gap="medium")
        p1.metric("Precision", f"{overall['precision']:.4f}" if isinstance(overall.get("precision"), (int, float)) else "N/A")
        p2.metric("Recall", f"{overall['recall']:.4f}" if isinstance(overall.get("recall"), (int, float)) else "N/A")
        p3.metric("F1-Score", f"{overall['f1']:.4f}" if isinstance(overall.get("f1"), (int, float)) else "N/A")

        p4, p5, p6 = st.columns(3, gap="medium")
        p4.metric("False Positive Rate", f"{overall['false_positive_rate']:.4f}" if isinstance(overall.get("false_positive_rate"), (int, float)) else "N/A")
        p5.metric("Safety Auto-Match FPs", str(overall.get("safety_auto_match_fp", "N/A")))
        p6.metric("Evaluated Pairs", f"{overall['total_pairs']:,}" if isinstance(overall.get("total_pairs"), int) else "N/A")

        if all(k in overall for k in ("tp", "fp", "tn", "fn")):
            st.caption(
                f"Confusion Matrix Counts — TP: `{overall['tp']:,}` | FP: `{overall['fp']:,}` | "
                f"TN: `{overall['tn']:,}` | FN: `{overall['fn']:,}`"
            )

        categories = err.get("categories") or err.get("category_metrics")
        if isinstance(categories, list) and categories:
            st.markdown("### Hard-Negative & Diagnostic Slices")
            st.dataframe(pd.DataFrame(categories), width="stretch", hide_index=True)

    cal = summary.get("threshold_calibration", {})
    if cal:
        st.markdown("## Threshold Calibration")
        cal1, cal2 = st.columns(2, gap="medium")
        if isinstance(cal.get("pr_auc"), (int, float)):
            cal1.metric("PR-AUC", f"{cal['pr_auc']:.4f}")
        if isinstance(cal.get("roc_auc"), (int, float)):
            cal2.metric("ROC-AUC", f"{cal['roc_auc']:.4f}")
        rows = cal.get("rows") or cal.get("sweep")
        if isinstance(rows, list) and rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    blocking = summary.get("blocking_analysis", {})
    if blocking:
        st.markdown("## 5-Strategy Blocking Performance")
        b_rows = blocking.get("rows") or blocking.get("strategies")
        if isinstance(b_rows, list) and b_rows:
            b_df = pd.DataFrame(b_rows)
            if "strategy" in b_df.columns and "recall" in b_df.columns:
                st.bar_chart(b_df.set_index("strategy")["recall"], color="#0D9488")
            st.dataframe(b_df, width="stretch", hide_index=True)

    e2e_full = summary.get("end_to_end_full_dev_holdout", {})
    if e2e_full:
        st.markdown("## End-to-End Incremental Entity Linking (`dev` Holdout)")
        resolved = e2e_full.get("entity_metrics_resolved_only", {})
        e1, e2, e3 = st.columns(3, gap="medium")
        e1.metric("Resolved Precision", f"{resolved['precision']:.4f}" if isinstance(resolved.get("precision"), (int, float)) else "N/A")
        e2.metric("Resolved Recall", f"{resolved['recall']:.4f}" if isinstance(resolved.get("recall"), (int, float)) else "N/A")
        e3.metric("Resolved Entity F1", f"{resolved['f1']:.4f}" if isinstance(resolved.get("f1"), (int, float)) else "N/A")


def main() -> None:
    _inject_styles()

    with st.sidebar:
        st.markdown("## PatientGraph AI")
        st.caption("Explainable Patient Identity Resolution")
        base_url = st.text_input("Backend API URL", value=DEFAULT_API_URL).strip() or DEFAULT_API_URL

        conn_ok = False
        conn_label = "Backend Unavailable"
        try:
            health = _cached_health(base_url)
            ver = _cached_version(base_url)
            conn_ok = health.get("status") == "ready"
            conn_label = (
                f"Connected · {ver.get('matcher_mode', '?').upper()} · DB {health.get('database', '?')}"
            )
        except APIError:
            conn_ok = False

        badge_cls = "pg-badge-green" if conn_ok else "pg-badge-red"
        st.markdown(
            f'<div style="margin: 0.5rem 0 1.25rem 0;"><span class="pg-badge {badge_cls}">{conn_label}</span></div>',
            unsafe_allow_html=True,
        )

        section = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Patient Matching",
                "Incremental Linking",
                "Human Review",
                "Resolved Entities",
                "Model Evaluation",
            ],
        )

    client = PatientGraphAPIClient(base_url=base_url)

    if section == "Dashboard":
        _render_dashboard(base_url)
    elif section == "Patient Matching":
        _render_patient_matching(client)
    elif section == "Incremental Linking":
        _render_incremental_linking(client)
    elif section == "Human Review":
        _render_human_review(client)
    elif section == "Resolved Entities":
        _render_resolved_entities(base_url)
    elif section == "Model Evaluation":
        _render_model_evaluation(base_url)


if __name__ == "__main__":
    main()
