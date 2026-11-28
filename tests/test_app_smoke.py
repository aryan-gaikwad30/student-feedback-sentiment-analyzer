"""Smoke tests for the Streamlit application using Streamlit AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_boots_and_navigates_all_pages():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Default page is Dashboard
    assert any("Student Feedback Sentiment Analyzer" in t.value for t in at.title)

    # Navigate to Individual Feedback Analysis and run a prediction
    at.sidebar.radio[0].set_value("Individual Feedback Analysis").run()
    assert not at.exception
    at.text_area[0].set_value("The professor explains concepts very clearly and is helpful.").run()
    analyze_btn = [b for b in at.button if b.label == "Analyze Sentiment"][0]
    analyze_btn.click().run()
    assert not at.exception

    # Navigate to Bulk CSV Analysis
    at.sidebar.radio[0].set_value("Bulk CSV Analysis").run()
    assert not at.exception

    # Navigate to Model Performance
    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception

    # Navigate to About Project
    at.sidebar.radio[0].set_value("About Project").run()
    assert not at.exception
