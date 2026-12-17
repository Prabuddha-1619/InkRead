from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_app():
    root=Path(__file__).resolve().parents[1]
    app=AppTest.from_file(str(root/"app.py"),default_timeout=30).run()
    assert not app.exception
    app.radio[0].set_value("Dataset sample").run()
    assert not app.exception
    assert app.title[0].value=="2"
    app.selectbox[0].select("A").run()
    assert not app.exception
    assert app.title[0].value=="A"
    app.sidebar.radio[0].set_value("Letters A–Z").run()
    assert not app.exception
    assert app.title[0].value=="A"
