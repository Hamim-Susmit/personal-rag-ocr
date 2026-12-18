"""Desktop OAuth with a short-lived loopback callback and local credentials."""

import json, os, secrets, tempfile, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit, parse_qs
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import AuthorizedSession, Request
from scripts.google_sync import pages

SERVICES = {"drive": "Google Drive", "gmail": "Gmail"}


def directory():
    root = Path(
        os.getenv("DOCMIND_ACCOUNTS", str(Path.home() / ".docmind" / "accounts"))
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def token_path(source):
    if source not in SERVICES:
        raise ValueError("Unsupported service")
    return directory() / (source + ".json")


def scope(source):
    return "https://www.googleapis.com/auth/" + source + ".readonly"


def config(raw):
    try:
        app = json.loads(raw)["installed"]
        client = app["client_id"]
        secret = app["client_secret"]
        if not client.endswith(".apps.googleusercontent.com") or not secret:
            raise ValueError()
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        raise ValueError(
            "Choose the Desktop app JSON downloaded from Google Cloud."
        ) from exc
    return {
        "installed": {
            "client_id": client,
            "client_secret": secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/v2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }


def save(source, creds):
    dest = token_path(source)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as tmp:
        tmp.write(creds.to_json())
    os.replace(tmp.name, dest)


class Callback(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlsplit(self.path)
        data = parse_qs(url.query)
        if url.path != "/" or not secrets.compare_digest(
            data.get("state", [""])[0].encode(), self.server.state.encode()
        ):
            self.send_error(400, "Invalid sign-in state")
            return
        self.server.code = data.get("code", [""])[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(
            b"Return to DocMind to check the connection. You can close this tab."
        )


def connect(source, raw, show_link, port=8765, timeout=180):
    flow = InstalledAppFlow.from_client_config(
        config(raw), [scope(source)], autogenerate_code_verifier=True
    )
    host = os.getenv("DOCMIND_CALLBACK_BIND", "127.0.0.1")
    with HTTPServer((host, port), Callback) as server:
        flow.redirect_uri = f"http://127.0.0.1:{server.server_port}/"
        url, server.state = flow.authorization_url(
            prompt="consent select_account", access_type="offline"
        )
        server.code = None
        server.timeout = 1
        end = time.monotonic() + timeout
        show_link(url)
        while server.code is None and time.monotonic() < end:
            server.handle_request()
        if not server.code:
            raise ValueError("Sign-in declined or expired. Try again.")
        flow.fetch_token(code=server.code, timeout=30)
        creds = flow.credentials
        if not creds.refresh_token:
            raise ValueError("No offline access granted. Reconnect the account.")
        save(source, creds)


def authorized(source):
    creds = Credentials.from_authorized_user_file(str(token_path(source)))
    if not creds.has_scopes([scope(source)]):
        raise ValueError("Reconnect this service.")
    if not creds.valid:
        creds.refresh(Request())
        save(source, creds)
    return AuthorizedSession(creds)


def choices(http, source):
    if source == "drive":
        r = http.get(
            "https://www.googleapis.com/drive/v3/about",
            params={"fields": "user(emailAddress)"},
            timeout=30,
        )
        r.raise_for_status()
        email = r.json()["user"]["emailAddress"]
        entries = pages(
            http,
            "https://www.googleapis.com/drive/v3/files",
            "files",
            q="mimeType='application/vnd.google-apps.folder' and trashed=false",
            fields="nextPageToken,files(id,name)",
        )
        folders = {"root": "My Drive (top-level files)"}
    else:
        r = http.get(
            "https://gmail.googleapis.com/gmail/v1/users/me/profile", timeout=30
        )
        r.raise_for_status()
        email = r.json()["emailAddress"]
        entries = pages(
            http, "https://gmail.googleapis.com/gmail/v1/users/me/labels", "labels"
        )
        folders = {}
    folders.update({x["id"]: x["name"] for x in entries})
    return email, folders
