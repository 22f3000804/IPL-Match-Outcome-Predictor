from streamlit.testing.v1 import AppTest


def test_dashboard_renders_a_prediction():
    app = AppTest.from_file("../app/streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) == 2                     # one probability per team
    assert "betting" in app.info[0].value           # disclaimer always shown

    app.selectbox[1].select("Kolkata Knight Riders").run()
    assert not app.exception
    assert app.metric[1].label == "Kolkata Knight Riders"
