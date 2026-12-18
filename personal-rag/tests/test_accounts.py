import json, threading
from urllib.parse import urlsplit, parse_qs
from unittest.mock import patch, MagicMock
import requests, pytest
from rag import accounts

raw = json.dumps(
    {
        "installed": {
            "client_id": "test.apps.googleusercontent.com",
            "client_secret": "example",
            "token_uri": "https://invalid.example",
        }
    }
)


def test_callback(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCMIND_ACCOUNTS", str(tmp_path))
    errors = []

    def browser(link):
        params = parse_qs(urlsplit(link).query)
        assert params["code_challenge_method"] == ["S256"]
        assert params["scope"] == [accounts.scope("drive")]

        def request():
            try:
                callback = params["redirect_uri"][0]
                assert (
                    requests.get(
                        callback, params={"state": "invalid"}, timeout=4
                    ).status_code
                    == 400
                )
                assert (
                    requests.get(
                        callback,
                        params={"state": params["state"][0], "code": "ok"},
                        timeout=4,
                    ).status_code
                    == 200
                )
            except Exception as e:
                errors.append(e)

        threading.Thread(target=request).start()

    with (
        patch.object(accounts.InstalledAppFlow, "fetch_token") as fetch,
        patch.object(accounts.InstalledAppFlow, "credentials") as creds,
    ):
        creds.to_json.return_value = '{"mock":true}'
        accounts.connect("drive", raw, browser, port=0, timeout=6)
        fetch.assert_called_once_with(code="ok", timeout=30)
    assert not errors
    assert accounts.token_path("drive").read_text() == '{"mock":true}'
    assert not accounts.token_path("gmail").exists()
    assert (
        accounts.config(raw)["installed"]["token_uri"]
        == "https://oauth2.googleapis.com/token"
    )


def test_invalid_client():
    with pytest.raises(ValueError):
        accounts.config('{"web":{}}')


def test_account_screen(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path

    monkeypatch.setenv("DOCMIND_ACCOUNTS", str(tmp_path))
    ui = AppTest.from_file(str(Path("app/ui.py").resolve()), default_timeout=20).run()
    ui.sidebar.radio[0].set_value("Connected accounts").run()
    assert not ui.exception
    assert any(b.label == "Start connection" for b in ui.button)
    accounts.token_path("drive").write_text("{}")
    with (
        patch("app.accounts_ui.authorized"),
        patch(
            "app.accounts_ui.choices",
            return_value=("demo@example.org", {"abc": "Folder"}),
        ),
    ):
        ui.run()
        assert not ui.exception
        assert ui.selectbox[0].value is None
        ui.button[0].click().run()
        assert not accounts.token_path("drive").exists()
