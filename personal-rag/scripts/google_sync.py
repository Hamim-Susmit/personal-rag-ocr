"""One-way import from a selected Drive folder or Gmail label."""

import argparse, base64, json, os, re, tempfile
from contextlib import closing
from pathlib import Path
from rag.core.config import get_settings
from rag.core.uploads import ALLOWED, MAX_BYTES
from rag.workspace import Library


def session(source, client, token):
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials

    scopes = ["https://www.googleapis.com/auth/" + source + ".readonly"]
    creds = (
        Credentials.from_authorized_user_file(str(token)) if token.exists() else None
    )
    if creds and not creds.has_scopes(scopes):
        raise ValueError("Use a separate token per service")
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(client, scopes)
        creds = flow.run_local_server(port=0)
    with tempfile.NamedTemporaryFile(mode="w", dir=token.parent, delete=False) as f:
        f.write(creds.to_json())
    os.replace(f.name, token)
    return AuthorizedSession(creds)


def pages(http, url, field, **params):
    while True:
        r = http.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        yield from data.get(field, [])
        if not data.get("nextPageToken"):
            break
        params["pageToken"] = data["nextPageToken"]


def parts(part):
    if part.get("filename"):
        yield part
    for nested in part.get("parts", []):
        yield from parts(nested)


def candidates(http, source, selection):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", selection):
        raise ValueError("Expected a folder or label ID")
    if source == "drive":
        base = "https://www.googleapis.com/drive/v3/files"
        for f in pages(
            http,
            base,
            "files",
            q=f"'{selection}' in parents and trashed=false",
            fields="nextPageToken,files(id,name,version,size,mimeType)",
        ):
            if f["mimeType"].startswith("application/vnd.google-apps."):
                continue
            yield (
                f["id"] + ":" + str(f["version"]),
                f["name"],
                int(f.get("size", 0)),
                base + "/" + f["id"] + "?alt=media",
                None,
            )
    else:
        base = "https://gmail.googleapis.com/gmail/v1/users/me/messages"
        for item in pages(
            http, base, "messages", labelIds=selection, q="has:attachment"
        ):
            url = base + "/" + item["id"]
            response = http.get(url, timeout=30)
            response.raise_for_status()
            for part in parts(response.json()["payload"]):
                body = part["body"]
                yield (
                    item["id"] + ":" + part["partId"],
                    part["filename"],
                    body["size"],
                    url + "/attachments/" + body.get("attachmentId", ""),
                    body.get("data"),
                )


def sync(lib, http, source, selection, account=None):
    from hashlib import sha256

    namespace = (
        source
        if not account
        else source + ":" + sha256(account.casefold().encode()).hexdigest()
    )
    lib.db.execute(
        "CREATE TABLE IF NOT EXISTS imports(source TEXT, remote TEXT,local TEXT, PRIMARY KEY(source,remote))"
    )
    added = 0
    for key, name, size, url, inline in candidates(http, source, selection):
        if not 0 < size <= MAX_BYTES or Path(name).suffix.lower() not in ALLOWED:
            continue
        if lib.db.execute(
            "SELECT 1 FROM imports WHERE source=? AND remote=?", (namespace, key)
        ).fetchone():
            continue
        if not inline:
            with http.get(url, timeout=60, stream=True) as r:
                r.raise_for_status()
                raw = bytearray()
                for block in r.iter_content(65536):
                    raw.extend(block)
                    if len(raw) > 2 * MAX_BYTES:
                        raise ValueError("Download exceeds limit")
                if source == "gmail":
                    inline = json.loads(raw)["data"]
        data = base64.urlsafe_b64decode(inline + "===") if inline else bytes(raw)
        try:
            local = lib.upload(name, data)
        except ValueError as exc:
            if str(exc) != "Already indexed":
                raise
            local = "duplicate"
        with lib.db:
            lib.db.execute("INSERT INTO imports VALUES(?,?,?)", (namespace, key, local))
        added += 1
    return {"processed": added, "index": lib.refresh()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["gmail", "drive"])
    parser.add_argument("selection")
    parser.add_argument("--client", required=True)
    parser.add_argument("--token", required=True, type=Path)
    args = parser.parse_args()
    with (
        session(args.source, args.client, args.token) as http,
        closing(Library(get_settings())) as lib,
    ):
        print(sync(lib, http, args.source, args.selection))
