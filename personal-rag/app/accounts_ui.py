import streamlit as st
from rag.accounts import SERVICES, authorized, choices, connect, token_path
from scripts.google_sync import sync


def render_accounts(lib):
    st.caption(
        "Connect personal accounts to this installation. Anyone with access to the running app can use its connections."
    )
    service = st.radio(
        "Service", list(SERVICES), format_func=SERVICES.get, horizontal=True
    )
    path = token_path(service)
    if not path.exists():
        st.info(
            "Google requests read-only access to the entire service. You choose which folder or label to import after connecting."
        )
        with st.expander("Get a Google Desktop client file"):
            st.markdown("""1. Open [Google Cloud Console](https://console.cloud.google.com/) and create a project.
2. Enable Drive API or Gmail API. Configure Google Auth Platform and add your address as a test user if in testing mode.
3. Under Clients, create a **Desktop app** and download its JSON file. Keep it private.""")
        with st.form("connect_" + service, clear_on_submit=True):
            file = st.file_uploader("Google Desktop client JSON", type=["json"])
            submit = st.form_submit_button("Start connection", type="primary")
        if submit:
            if not file or file.size > 65536:
                st.warning("Choose a Google Desktop client JSON file.")
                return
            slot = st.empty()
            try:
                connect(
                    service,
                    file.getvalue(),
                    lambda url: slot.link_button(
                        "Continue to Google · expires in 3 minutes", url
                    ),
                )
            except ValueError:
                st.error(
                    "Check the Desktop client file and complete sign-in within three minutes."
                )
            except Exception:
                st.error(
                    "Could not connect. Check port 8765, your network and OAuth client settings."
                )
            else:
                st.rerun()
            finally:
                slot.empty()
        return

    st.caption(
        "Disconnect removes the local token. Imported documents stay in your library."
    )
    if st.button("Disconnect " + SERVICES[service]):
        path.unlink(missing_ok=True)
        st.rerun()
    st.markdown("[Manage Google permissions](https://myaccount.google.com/connections)")
    try:
        with authorized(service) as http:
            email, items = choices(http, service)
            st.text("Connected as " + email)
            if not items:
                st.info("No folders or labels found.")
                return
            select = st.selectbox(
                "Drive folder" if service == "drive" else "Gmail label",
                sorted(items, key=lambda k: items[k].casefold()),
                index=None,
                format_func=lambda i: f"{items[i]} · {i}",
                key=service + email,
            )
            st.caption(
                "Imports supported files up to 25 MiB each. Drive imports direct files only, excluding Google-native files. Gmail imports attachments from matching messages. Run again for new items. Remote deletions do not remove local copies."
            )
            if select and st.button("Import from selection", type="primary"):
                with st.spinner("Downloading and indexing locally…"):
                    report = sync(lib, http, service, select, account=email)
                st.json(report)
    except Exception:
        st.error(
            "Unable to load or import. Check API access, available storage and network. Reconnect if authorization expired. Already downloaded files may remain."
        )
