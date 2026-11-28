"""Streamlit web application for the Student Feedback Sentiment Analyzer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import load_trained_model, predict_dataframe, predict_single
from src.utils import (
    CLEAN_DATASET_PATH,
    REPORTS_DIR,
    SENTIMENT_ORDER,
    load_json,
    read_csv_safe,
)

SENTIMENT_COLORS = {
    "Positive": "#16a34a",
    "Neutral": "#64748b",
    "Negative": "#dc2626",
}

EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"

st.set_page_config(
    page_title="Student Feedback Sentiment Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
            .metric-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 1rem 1.2rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }
            .metric-label { font-size: 0.85rem; color: #475569; margin-bottom: 0.25rem; }
            .metric-value { font-size: 1.65rem; font-weight: 700; color: #0f172a; }
            .metric-sub { font-size: 0.8rem; color: #64748b; margin-top: 0.15rem; }
            .badge {
                display: inline-block;
                padding: 0.35rem 0.9rem;
                border-radius: 999px;
                font-weight: 700;
                font-size: 1rem;
                color: #ffffff;
            }
            .badge-positive { background-color: #16a34a; }
            .badge-neutral { background-color: #64748b; }
            .badge-negative { background-color: #dc2626; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model():
    """Load the persisted trained model once across Streamlit reruns."""
    return load_trained_model()


@st.cache_data
def get_evaluation_artifacts() -> dict[str, Any]:
    """Load saved evaluation reports and dataset summaries."""
    summary = load_json(EVALUATION_SUMMARY_PATH) if EVALUATION_SUMMARY_PATH.exists() else {}
    comparison_df = (
        pd.read_csv(MODEL_COMPARISON_PATH)
        if MODEL_COMPARISON_PATH.exists()
        else pd.DataFrame()
    )
    class_report_df = (
        pd.read_csv(CLASSIFICATION_REPORT_PATH)
        if CLASSIFICATION_REPORT_PATH.exists()
        else pd.DataFrame()
    )
    test_pred_df = (
        pd.read_csv(TEST_PREDICTIONS_PATH)
        if TEST_PREDICTIONS_PATH.exists()
        else pd.DataFrame()
    )
    clean_df = (
        pd.read_csv(CLEAN_DATASET_PATH) if CLEAN_DATASET_PATH.exists() else pd.DataFrame()
    )
    return {
        "summary": summary,
        "comparison_df": comparison_df,
        "class_report_df": class_report_df,
        "test_pred_df": test_pred_df,
        "clean_df": clean_df,
    }


def _render_kpi_cards(
    total: int,
    counts: dict[str, int],
    percentages: dict[str, float],
) -> None:
    cols = st.columns(4)
    cards = [
        ("Total Analyzed Feedback", f"{total:,}", "100.0% of view", "#1d4ed8"),
        (
            "Positive Feedback",
            f"{counts.get('Positive', 0):,}",
            f"{percentages.get('Positive', 0.0):.2f}%",
            SENTIMENT_COLORS["Positive"],
        ),
        (
            "Negative Feedback",
            f"{counts.get('Negative', 0):,}",
            f"{percentages.get('Negative', 0.0):.2f}%",
            SENTIMENT_COLORS["Negative"],
        ),
        (
            "Neutral Feedback",
            f"{counts.get('Neutral', 0):,}",
            f"{percentages.get('Neutral', 0.0):.2f}%",
            SENTIMENT_COLORS["Neutral"],
        ),
    ]
    for col, (label, value, sub, accent) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 4px solid {accent};">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _plot_sentiment_distribution(counts: dict[str, int], title_prefix: str) -> None:
    dist_df = pd.DataFrame(
        {
            "Sentiment": SENTIMENT_ORDER,
            "Count": [int(counts.get(s, 0)) for s in SENTIMENT_ORDER],
        }
    )
    total = dist_df["Count"].sum()
    dist_df["Percentage"] = (
        (dist_df["Count"] / total * 100).round(2) if total > 0 else 0.0
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            dist_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            text="Count",
            color_discrete_map=SENTIMENT_COLORS,
            title=f"{title_prefix} — Sentiment Counts",
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(showlegend=False, yaxis_title="Feedback Records", height=380)
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_pie = px.pie(
            dist_df,
            names="Sentiment",
            values="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.45,
            title=f"{title_prefix} — Sentiment Share (%)",
        )
        fig_pie.update_traces(textinfo="percent+label")
        fig_pie.update_layout(height=380)
        st.plotly_chart(fig_pie, width="stretch")


def render_dashboard(artifacts: dict[str, Any]) -> None:
    st.title("🎓 Student Feedback Sentiment Analyzer")
    st.markdown(
        "An end-to-end NLP & Machine Learning application that classifies written student feedback "
        "into **Positive**, **Neutral**, and **Negative** categories using TF-IDF feature extraction "
        "and supervised classification."
    )

    summary = artifacts["summary"]
    dataset_info = summary.get("dataset_summary", {})
    bulk_summary = st.session_state.get("bulk_summary")

    source_options = ["Validated Training/Test Dataset"]
    if bulk_summary:
        source_options.append("Latest Bulk CSV Analysis (Current Session)")

    selected_view = st.radio(
        "Select Analytics Scope",
        options=source_options,
        horizontal=True,
    )

    if selected_view == "Latest Bulk CSV Analysis (Current Session)" and bulk_summary:
        total = bulk_summary["analyzed_rows"]
        counts = bulk_summary["sentiment_counts"]
        percentages = bulk_summary["sentiment_percentages"]
        title_prefix = "Uploaded CSV Predictions"
    else:
        total = int(dataset_info.get("clean_rows", 0))
        counts = dataset_info.get("clean_class_distribution", {})
        percentages = dataset_info.get("clean_class_percentages", {})
        title_prefix = "Validated HEI Dataset"

    _render_kpi_cards(total=total, counts=counts, percentages=percentages)
    st.markdown("")
    _plot_sentiment_distribution(counts=counts, title_prefix=title_prefix)

    if summary:
        st.subheader("Active Model Snapshot")
        m_cols = st.columns(4)
        test_m = summary.get("selected_test_metrics", {})
        m_cols[0].metric("Selected Model", summary.get("selected_model", "N/A"))
        m_cols[1].metric("Test Accuracy", f"{test_m.get('accuracy', 0.0) * 100:.2f}%")
        m_cols[2].metric("Test Macro F1", f"{test_m.get('f1_macro', 0.0):.4f}")
        m_cols[3].metric("TF-IDF Vocabulary", f"{summary.get('vocab_size', 0):,} terms")


def render_individual_analysis(model: Any) -> None:
    st.header("💬 Individual Feedback Analysis")
    st.write(
        "Enter a student feedback comment below to predict its sentiment polarity and inspect "
        "model-estimated class probabilities."
    )

    if "single_feedback_input" not in st.session_state:
        st.session_state["single_feedback_input"] = ""

    sample_cols = st.columns(3)
    if sample_cols[0].button("Load Positive Example", width="stretch"):
        st.session_state["single_feedback_input"] = (
            "The professor explains concepts clearly and is always supportive during lab sessions."
        )
    if sample_cols[1].button("Load Negative Example", width="stretch"):
        st.session_state["single_feedback_input"] = (
            "Teacher has no subject knowledge and wastes class time without practical examples."
        )
    if sample_cols[2].button("Load Neutral Example", width="stretch"):
        st.session_state["single_feedback_input"] = (
            "Teacher should provide more practical assignments and check papers uniformly."
        )

    feedback_text = st.text_area(
        "Written Student Feedback",
        key="single_feedback_input",
        height=130,
        placeholder="e.g., The course lectures were well structured and the instructor answered all questions clearly.",
    )

    if st.button("Analyze Sentiment", type="primary"):
        result = predict_single(feedback_text, model=model)
        if not result.is_valid:
            st.warning(result.message or "Please provide valid feedback text.")
            return

        sentiment = result.predicted_sentiment
        badge_cls = f"badge-{sentiment.lower()}"
        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.subheader("Prediction Result")
            st.markdown(
                f'<span class="badge {badge_cls}">{sentiment}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            if result.confidence is not None:
                st.metric(
                    "Model-Estimated Confidence",
                    f"{result.confidence * 100:.2f}%",
                )
            st.caption(
                "Note: Confidence reflects the model-estimated probability for the predicted class, "
                "not a guarantee of prediction certainty."
            )

        with c2:
            prob_df = pd.DataFrame(
                {
                    "Sentiment": SENTIMENT_ORDER,
                    "Estimated Probability": [
                        result.probabilities.get(lbl, 0.0) for lbl in SENTIMENT_ORDER
                    ],
                }
            )
            prob_df["Percentage"] = (prob_df["Estimated Probability"] * 100).round(2)
            fig = px.bar(
                prob_df,
                x="Percentage",
                y="Sentiment",
                orientation="h",
                color="Sentiment",
                text=prob_df["Percentage"].map(lambda v: f"{v:.1f}%"),
                color_discrete_map=SENTIMENT_COLORS,
                title="Model-Estimated Sentiment Probabilities",
            )
            fig.update_layout(
                xaxis_range=[0, 105],
                xaxis_title="Probability (%)",
                yaxis_title="",
                showlegend=False,
                height=280,
            )
            st.plotly_chart(fig, width="stretch")


def render_bulk_csv_analysis(model: Any) -> None:
    st.header("📂 Bulk CSV Analysis")
    st.write(
        "Upload a CSV file containing student feedback records, select the feedback column, "
        "run batch sentiment classification, and download the annotated results."
    )

    sample_csv = (
        "student_id,course,feedback_text\n"
        "101,CS201,The instructor explains complex algorithms very clearly.\n"
        "102,CS201,Lab sessions are disorganized and instructions are unclear.\n"
        "103,MA102,More practice problems should be included before midterms.\n"
        "104,PH101,Very cooperative faculty and helpful study material.\n"
    )
    st.download_button(
        label="Download Sample CSV Template",
        data=sample_csv.encode("utf-8"),
        file_name="sample_student_feedback.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload Student Feedback CSV",
        type=["csv"],
        help="Supports UTF-8, UTF-8-SIG, CP1252, and Latin-1 encoded CSV files.",
    )

    if uploaded_file is None:
        st.info("Upload a `.csv` file above to begin batch analysis.")
        return

    try:
        df_uploaded, encoding_used = read_csv_safe(uploaded_file.getvalue())
    except ValueError as exc:
        st.error(f"Invalid CSV file: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error reading CSV file: {exc}")
        return

    if df_uploaded.empty or len(df_uploaded.columns) == 0:
        st.error("The uploaded CSV contains no columns or rows.")
        return

    st.success(
        f"Loaded `{uploaded_file.name}` ({len(df_uploaded):,} rows, encoding: `{encoding_used}`)."
    )

    columns = df_uploaded.columns.tolist()
    preferred_names = ("feedback", "comments", "comment", "review", "text", "feedback_text")
    default_idx = next(
        (i for i, col in enumerate(columns) if str(col).strip().lower() in preferred_names),
        0,
    )
    selected_col = st.selectbox("Select Feedback Text Column", options=columns, index=default_idx)

    if st.button("Run Bulk Sentiment Analysis", type="primary"):
        try:
            result_df, summary = predict_dataframe(
                df_uploaded, text_column=selected_col, model=model
            )
        except ValueError as exc:
            st.error(f"Validation error: {exc}")
            return

        st.session_state["bulk_result_df"] = result_df
        st.session_state["bulk_summary"] = summary

    if "bulk_result_df" in st.session_state and "bulk_summary" in st.session_state:
        result_df = st.session_state["bulk_result_df"]
        summary = st.session_state["bulk_summary"]

        st.markdown("---")
        _render_kpi_cards(
            total=summary["analyzed_rows"],
            counts=summary["sentiment_counts"],
            percentages=summary["sentiment_percentages"],
        )
        if summary["skipped_empty_rows"] > 0:
            st.info(
                f"{summary['skipped_empty_rows']} empty or whitespace-only row(s) were preserved "
                "and marked as `Skipped (Empty)`."
            )

        _plot_sentiment_distribution(
            counts=summary["sentiment_counts"],
            title_prefix="Batch CSV Analysis",
        )

        st.subheader("Annotated Feedback Results")
        filter_opts = ["All", *SENTIMENT_ORDER]
        if summary["skipped_empty_rows"] > 0:
            filter_opts.append("Skipped (Empty)")
        selected_filter = st.selectbox("Filter by Predicted Sentiment", options=filter_opts)

        display_df = (
            result_df
            if selected_filter == "All"
            else result_df[result_df["predicted_sentiment"] == selected_filter]
        )
        st.dataframe(display_df, width="stretch", height=360)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Analyzed CSV",
            data=csv_bytes,
            file_name="analyzed_student_feedback.csv",
            mime="text/csv",
            type="primary",
        )


def render_model_performance(artifacts: dict[str, Any]) -> None:
    st.header("📊 Model Evaluation & Performance")

    summary = artifacts["summary"]
    comparison_df = artifacts["comparison_df"]
    class_report_df = artifacts["class_report_df"]
    test_pred_df = artifacts["test_pred_df"]

    if not summary:
        st.error("Evaluation artifacts not found. Run `python -m src.train` first.")
        return

    st.success(f"**Selected Final Model:** {summary['selected_model']}")
    st.write(summary.get("selection_justification", ""))

    split_counts = summary.get("split_counts", {})
    s_cols = st.columns(4)
    s_cols[0].metric("Clean Samples", f"{split_counts.get('total_clean_samples', 0):,}")
    s_cols[1].metric("Training Split (80%)", f"{split_counts.get('train_samples', 0):,}")
    s_cols[2].metric("Untouched Test Split (20%)", f"{split_counts.get('test_samples', 0):,}")
    s_cols[3].metric("CV Folds (Train Only)", str(summary.get("cv_folds", 5)))

    test_m = summary.get("selected_test_metrics", {})
    st.subheader("Final Untouched Test-Set Metrics")
    m_cols = st.columns(5)
    m_cols[0].metric("Accuracy", f"{test_m.get('accuracy', 0.0):.4f}")
    m_cols[1].metric("Macro Precision", f"{test_m.get('precision_macro', 0.0):.4f}")
    m_cols[2].metric("Macro Recall", f"{test_m.get('recall_macro', 0.0):.4f}")
    m_cols[3].metric("Macro F1-Score", f"{test_m.get('f1_macro', 0.0):.4f}")
    m_cols[4].metric("Weighted F1-Score", f"{test_m.get('f1_weighted', 0.0):.4f}")

    st.subheader("Model Comparison (CV & Test Set)")
    if not comparison_df.empty:
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        test_only = comparison_df[comparison_df["stage"] == "Phase 4 - Test Set"]
        if not test_only.empty:
            melted = test_only.melt(
                id_vars=["model"],
                value_vars=["accuracy", "f1_macro", "f1_weighted", "neutral_recall"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="model",
                barmode="group",
                text=melted["Score"].map(lambda x: f"{x:.3f}"),
                title="Untouched Test-Set Comparison: Naive Bayes vs Logistic Regression",
            )
            fig_cmp.update_layout(yaxis_range=[0, 1.0], height=380)
            st.plotly_chart(fig_cmp, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix (Untouched Test Set)")
        cm = test_m.get("confusion_matrix")
        labels = test_m.get("labels", SENTIMENT_ORDER)
        if cm:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 15},
                )
            )
            fig_cm.update_layout(
                xaxis_title="Predicted Sentiment",
                yaxis_title="Actual Sentiment",
                yaxis=dict(autorange="reversed"),
                height=380,
            )
            st.plotly_chart(fig_cm, width="stretch")
        elif CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH))

    with c2:
        st.subheader("Per-Class Classification Report")
        if not class_report_df.empty:
            st.dataframe(class_report_df, width="stretch", hide_index=True)

        with st.expander("Tuned Hyperparameters (Selected & Runner-Up)"):
            models_info = summary.get("models", {})
            st.json(
                {
                    "Logistic Regression": models_info.get("logistic_regression", {}).get(
                        "best_params", {}
                    ),
                    "Multinomial Naive Bayes": models_info.get("multinomial_nb", {}).get(
                        "best_params", {}
                    ),
                }
            )

    if not test_pred_df.empty:
        st.subheader("Actual vs Predicted Error Analysis (Test Set)")
        correct_count = int(test_pred_df["is_correct"].sum())
        total_count = int(len(test_pred_df))
        st.write(
            f"Correctly classified **{correct_count}/{total_count}** untouched test samples "
            f"(**{correct_count / total_count * 100:.2f}%**). Inspect misclassified samples below "
            "to understand boundary ambiguity between Negative and Neutral feedback."
        )
        show_mode = st.radio(
            "Sample View",
            options=["Misclassified Samples", "Correctly Classified Samples"],
            horizontal=True,
        )
        subset = (
            test_pred_df[~test_pred_df["is_correct"]]
            if show_mode == "Misclassified Samples"
            else test_pred_df[test_pred_df["is_correct"]]
        )
        st.dataframe(subset.head(25), width="stretch", height=320)


def render_about_project(artifacts: dict[str, Any]) -> None:
    st.header("ℹ️ About the Project")
    dataset_info = artifacts.get("summary", {}).get("dataset_summary", {})

    st.markdown(
        """
        ### Project Introduction
        Educational institutions collect large volumes of open-ended student feedback every semester.
        Manually reading and categorizing hundreds or thousands of comments is slow and inconsistent.
        **Student Feedback Sentiment Analyzer** automates this process using classical Natural Language
        Processing (NLP) and supervised Machine Learning.

        ### Objectives
        - Automatically classify written student feedback into **Positive**, **Negative**, and **Neutral**.
        - Build a leakage-free, reproducible Scikit-learn pipeline (`TextPreprocessor` → `TfidfVectorizer` → Classifier).
        - Compare **Multinomial Naive Bayes** and **Logistic Regression** fairly using stratified cross-validation.
        - Provide single-text inference, bulk CSV batch analysis, interactive charts, and downloadable outputs.

        ### Methodology
        1. **Data Validation & Deduplication**: Normalized sentiment labels, verified text encoding (`cp1252`),
           and removed 23 exact/normalized duplicates plus 2 conflicting-label duplicate rows prior to splitting.
        2. **NLP Preprocessing**: Lowercase normalization, HTML/URL stripping, negation-preserving contraction
           expansion (`don't` → `do not`), and whitespace normalization. Stopword removal was tested during
           cross-validation and disabled because preserving short-text function words improved Macro F1.
        3. **Feature Extraction**: TF-IDF vectorization fitted exclusively on training folds inside a Scikit-learn Pipeline.
        4. **Controlled Optimization & Selection**: One 5-fold stratified `GridSearchCV` cycle on training data only
           optimizing **Macro F1-score**, followed by a single evaluation on the untouched 20% test split.

        ### Technologies Used
        - **Language & Data**: Python 3, Pandas, NumPy
        - **NLP & ML**: Scikit-learn (Pipeline, TF-IDF, MultinomialNB, LogisticRegression, GridSearchCV), NLTK, Joblib
        - **Visualization & UI**: Streamlit, Plotly, Matplotlib
        - **Quality Assurance**: Pytest
        """
    )

    st.subheader("Dataset Summary & Limitations")
    st.markdown(
        f"""
        - **Source**: [{dataset_info.get('repository_url', 'mbalvi/student_feedback_data')}]({dataset_info.get('repository_url', 'https://github.com/mbalvi/student_feedback_data')}) (`{dataset_info.get('license', 'GPL-3.0')}`)
        - **Records**: {dataset_info.get('raw_rows', 1086)} raw rows → **{dataset_info.get('clean_rows', 1061)}** unique validated rows
        - **Known Limitations**:
          - **Small sample size & class imbalance**: Only 99 Neutral records (9.33%) exist in the dataset (5.54× imbalance ratio), limiting Neutral recall.
          - **Short, noisy text**: Median comment length is 7 words and includes spelling typos and informal phrasing.
          - **Label ambiguity**: Constructive suggestions (e.g., *"teachers should avoid favouritism"*) overlap semantically between Negative and Neutral annotations.
          - **Out-of-vocabulary terms**: Rare words not observed in the 848 training comments do not contribute to TF-IDF features.

        ### Future Scope
        - Expand the labeled Neutral corpus with domain-curated institutional survey data.
        - Add aspect-based categorization (Teaching Methodology, Course Content, Labs, Assessment).
        - Support multi-semester trend tracking across departments and courses.
        """
    )


def main() -> None:
    _inject_custom_css()

    try:
        model = get_model()
    except Exception as exc:
        st.error(f"Failed to load trained model: {exc}")
        st.stop()

    artifacts = get_evaluation_artifacts()

    with st.sidebar:
        st.title("🎓 Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Dashboard",
                "Individual Feedback Analysis",
                "Bulk CSV Analysis",
                "Model Performance",
                "About Project",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        summary = artifacts.get("summary", {})
        if summary:
            st.caption(f"**Model:** {summary.get('selected_model', 'N/A')}")
            test_m = summary.get("selected_test_metrics", {})
            st.caption(f"**Test Macro F1:** {test_m.get('f1_macro', 0.0):.4f}")
            st.caption(f"**Test Accuracy:** {test_m.get('accuracy', 0.0) * 100:.2f}%")

    if page == "Dashboard":
        render_dashboard(artifacts)
    elif page == "Individual Feedback Analysis":
        render_individual_analysis(model)
    elif page == "Bulk CSV Analysis":
        render_bulk_csv_analysis(model)
    elif page == "Model Performance":
        render_model_performance(artifacts)
    else:
        render_about_project(artifacts)


if __name__ == "__main__":
    main()
