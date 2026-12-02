from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts():

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "frontend" / "app.py"),
        default_timeout=30,
    )

    app.run()

    assert not app.exception

    assert app.title[0].value == (
        "Text-to-SQL Multi-Agent System"
    )


def test_streamlit_query_input_exists():

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "frontend" / "app.py"),
        default_timeout=30,
    )

    app.run()

    assert not app.exception

    assert len(app.text_area) == 1

    assert any(
        button.label == "Execute Query"
        for button in app.button
    )


def test_example_question_selection():

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "frontend" / "app.py"),
        default_timeout=30,
    )

    app.run()

    app.selectbox[0].select(
        "Toplam kaç müşteri var?"
    ).run()

    assert not app.exception

    assert app.text_area[0].value == (
        "Toplam kaç müşteri var?"
    )
