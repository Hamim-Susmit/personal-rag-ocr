import os
from contextlib import closing
from collections import Counter
from itertools import combinations
import json
import streamlit as st
from rag.core.config import get_settings
from rag.core.uploads import ALLOWED
from rag.workspace import Library, describe, EMAIL

st.set_page_config(page_title="DocMind · Personal library", layout="wide")
owner = os.getenv("DOCMIND_GOOGLE_OWNER", "").strip().casefold()
if os.getenv("DOCMIND_REQUIRE_LOGIN") == "1" and not owner:
    st.error("Google owner configuration required")
    st.stop()
if owner:
    if not st.user.get("is_logged_in", False):
        if st.button("Sign in with Google"):
            st.login()
        st.stop()
    if st.sidebar.button("Sign out"):
        st.logout()
    if (
        st.user.get("email_verified") is not True
        or st.user.get("email", "").casefold() != owner
    ):
        st.error("This Google account is not authorized.")
        st.stop()
st.sidebar.title("DocMind")
view = st.sidebar.radio(
    "Workspace",
    [
        "Library",
        "Search & chat",
        "Connections",
        "Activity",
        "Intelligence",
        "Connected accounts",
    ],
)
st.sidebar.caption("Single-user workspace · Local storage")
s = get_settings()


def show_sources(sources):
    for item in sources:
        st.text(f"[{item['number']}] {item['file']} · {item['locator']}")
        st.code(item["text"], language=None)


def render(lib):
    docs = {d["doc_id"]: d for d in lib.catalog()}

    def name(i):
        return docs[i]["file_name"]

    st.title(view)
    if view == "Connected accounts":
        from app.accounts_ui import render_accounts

        return render_accounts(lib)
    if view == "Intelligence":
        from rag.intelligence import classify, clusters, transcribe

        st.caption(
            "Assign folders in Library to train a local category predictor. Use at least two distinct folders."
        )
        texts = {i: " ".join(r["text"] for r in lib.preview(i)) for i in docs}
        examples = [(d["folder"], texts[i]) for i, d in docs.items() if d["folder"]]
        if len(texts) >= 2:
            n = st.slider("Topic groups", 1, len(texts), 2)
            if st.button("Analyze collection"):
                groups = clusters(list(texts.values()), n)
                st.dataframe(
                    [
                        {
                            "File": name(i),
                            "Topic": g,
                            "Folder or prediction": docs[i]["folder"]
                            or classify(examples, texts[i])
                            or "Unclassified",
                        }
                        for i, g in zip(docs, groups)
                    ]
                )
        st.subheader("Handwriting")
        image = st.file_uploader("One cropped line", type=["png", "jpg", "jpeg"])
        if image and st.button("Transcribe locally"):
            from PIL import Image

            with Image.open(image) as img:
                st.session_state.transcript = transcribe(img, os.getenv("TROCR_DIR"))
        if "transcript" in st.session_state:
            line = st.text_area("Review transcription", st.session_state.transcript)
            if st.button("Index reviewed text"):
                lib.upload("transcript.txt", line.encode())
                lib.refresh()
                del st.session_state.transcript
                st.rerun()
        return
    if view == "Library":
        with st.form("ingest", clear_on_submit=True):
            files = st.file_uploader(
                "Add trusted files · 25 MiB each",
                type=sorted(x[1:] for x in ALLOWED),
                accept_multiple_files=True,
            )
            if st.form_submit_button("Save and refresh index", type="primary"):
                seen = set()
                for f in files:
                    data = f.getvalue()
                    try:
                        if data in seen:
                            raise ValueError("Duplicate in batch")
                        lib.upload(f.name, data)
                        seen.add(data)
                    except (OSError, ValueError) as e:
                        st.warning(str(e))
                st.session_state.report = lib.refresh()
                st.rerun()
        if "report" in st.session_state:
            st.json(st.session_state.report, expanded=False)
        term = st.text_input("Filter by filename, folder, tag or note").casefold()
        star = st.checkbox("Bookmarks only")
        ids = [
            i
            for i, d in docs.items()
            if (not star or d["star"])
            and term
            in " ".join(
                d[k] or "" for k in ("file_name", "folder", "tags", "note")
            ).casefold()
        ]
        if not ids:
            st.info("No matching documents. Add a file or refresh the index.")
            return
        doc = st.selectbox("Document", ids, format_func=name)
        d = docs[doc]
        rows = lib.preview(doc)
        content = "\n".join(r["text"] for r in rows)
        st.caption(f"{len(rows)} passages · Indexed {d['updated_at']} UTC")
        with st.expander("Organize and annotate"):
            with st.form(doc):
                fields = [
                    st.text_input(k.title(), d[k] or "")
                    for k in ("folder", "tags", "note")
                ]
                favorite = st.checkbox("Bookmark", bool(d["star"]))
                if st.form_submit_button("Save details"):
                    lib.organize(doc, *fields, favorite)
                    st.rerun()
        with st.expander("Suggested category, keywords, contacts and tasks"):
            st.json(describe(content))
        st.download_button(
            "Export text with email addresses masked",
            EMAIL.sub("[email]", content),
            "masked.txt",
        )
        if name(doc).lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and st.button(
            "Build searchable PDF from original scan"
        ):
            st.download_button(
                "Download searchable scan",
                lib.scan_pdf(doc),
                "scan.pdf",
                "application/pdf",
            )
        i = st.selectbox(
            "Preview passage",
            range(len(rows)),
            format_func=lambda j: f"{j + 1} · {rows[j]['locator']}",
            key=doc + "page",
        )
        r = rows[i]
        st.json(json.loads(r["metadata_json"]), expanded=False)
        old = lib.db.execute(
            "SELECT original FROM edits WHERE chunk_id=?", (r["chunk_id"],)
        ).fetchone()
        if old:
            with st.expander("Previous passage versions"):
                for version in lib.db.execute(
                    "SELECT created,body FROM revisions WHERE chunk_id=? ORDER BY rowid DESC",
                    (r["chunk_id"],),
                ):
                    st.caption(version[0] + " UTC")
                    st.code(version[1], language=None)
                st.caption("Original extraction")
                st.code(old[0], language=None)
        value = st.text_area(
            "Indexed text",
            r["text"],
            height=220,
            key=r["chunk_id"] + str(hash(r["text"])),
        )
        st.caption(
            "Corrections update this passage only. Corrections and deletion clear saved chats."
        )
        if st.button("Save correction", disabled=value == r["text"]):
            lib.correct(r["chunk_id"], value)
            st.rerun()
        if st.checkbox(
            "Permanently delete this upload and clear chat history", key="delete" + doc
        ):
            if st.button("Confirm deletion"):
                lib.remove(doc)
                st.rerun()
    elif view == "Search & chat":
        scope = st.multiselect(
            "Limit to documents (empty searches all)",
            list(docs),
            format_func=name,
            max_selections=3,
        )
        mode = st.radio(
            "Retrieval", ["Hybrid", "Semantic", "Keyword", "Rerank", "Graph"]
        )
        task = st.selectbox(
            "Task",
            [
                "Answer",
                "Summarize",
                "Compare and flag contradictions",
                "Extract deadlines and actions",
                "Translate",
                "Generate study questions",
                "Extract structured fields",
            ],
        )
        q = st.text_input("Question or instructions")
        if st.button("Find passages") and q.strip():
            hits, label = lib.search(q, mode, scope)
            st.caption(f"{label} · {len(hits)} matches")
            for c in hits:
                st.text(c.file_name + " · " + c.locator)
                st.code(c.text, language=None)
        cloud = False
        if os.getenv("OPENAI_API_KEY") and os.getenv("DOCMIND_OPENAI_MODEL"):
            cloud = st.checkbox(
                "Send the question, filenames and supporting text to OpenAI for this request. API charges may apply.",
                key="cloud" + str(st.session_state.get("turn", 0)),
            )
        if st.button("Ask OpenAI" if cloud else "Ask Ollama", type="primary"):
            if task == "Answer" and not q.strip():
                st.warning("Enter a question.")
            elif task != "Answer" and not scope:
                st.warning("Select documents for this task.")
            else:
                placeholder = st.empty()
                st.session_state.turn = st.session_state.get("turn", 0) + 1
                try:
                    result = lib.ask(
                        q or task,
                        mode,
                        scope,
                        task,
                        cloud=cloud,
                        on_text=lambda t: placeholder.text("Unverified draft · " + t),
                    )
                finally:
                    placeholder.empty()
                st.caption(result["mode"])
        if st.button("Clear conversations"):
            with lib.db:
                lib.db.execute("DELETE FROM history")
        for row in lib.db.execute("SELECT * FROM history ORDER BY id DESC LIMIT 20"):
            with st.container(border=True):
                st.text(row["question"])
                st.text(row["answer"])
                st.caption(f"{row['created']} UTC · {row['elapsed']} s")
                with st.expander("Evidence"):
                    show_sources(json.loads(row["sources"]))
    elif view == "Connections":
        details = {
            i: describe("\n".join(r["text"] for r in lib.preview(i))) for i in docs
        }
        st.subheader("Timeline")
        st.dataframe(
            [
                {"Date": day, "File": name(i)}
                for day, i in sorted(
                    (day, i) for i, d in details.items() for day in d["dates"]
                )
            ]
        )
        st.subheader("Shared contacts and keywords")
        for a, b in combinations(docs, 2):
            shared = set(details[a]["contacts"] + details[a]["keywords"]) & set(
                details[b]["contacts"] + details[b]["keywords"]
            )
            if shared:
                st.text(f"{name(a)} ↔ {name(b)} · {', '.join(sorted(shared))}")
    else:
        count, latency = lib.db.execute(
            "SELECT count(*),avg(elapsed) FROM history"
        ).fetchone()
        for col, key, val in zip(
            st.columns(4),
            ["Documents", "Passages", "Saved answers", "Mean seconds"],
            [
                len(docs),
                sum(d["chunks"] for d in docs.values()),
                count,
                round(latency or 0, 2),
            ],
        ):
            col.metric(key, val)
        if docs:
            st.bar_chart(
                dict(Counter(d["file_name"].split(".")[-1] for d in docs.values()))
            )
        st.dataframe(
            [
                dict(r)
                for r in lib.db.execute(
                    "SELECT * FROM events ORDER BY rowid DESC LIMIT 100"
                )
            ]
        )


with closing(Library(s)) as lib:
    try:
        render(lib)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))
