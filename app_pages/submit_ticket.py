import datetime as dt
import hashlib

import pandas as pd
import streamlit as st

from supportiq import config
from supportiq.data import ingestion, schema
from supportiq.ui import components as ui
from supportiq.ui.state import get_repo

ui.page_header("Submit Ticket",
               "Add one ticket by typing it in, or upload many at once from a CSV file. "
               "Everything is saved to My tickets.")

repo = get_repo()
NOT_SET = "(not specified)"
FORM_KEYS = ["f_customer", "f_subject", "f_message", "f_channel", "f_department", "f_date"]

single_tab, upload_tab = st.tabs(["Single ticket", "Upload CSV"])

# ======================================================================== single ticket
with single_tab:
    last = st.session_state.pop("last_submit", None)
    if last:
        st.success(f"Ticket **{last['ticket_id']}** was saved to My tickets.")
        ui.page_link("app_pages/ticket_management.py", "Open it in Ticket Management",
                     ":material/inbox:")
        for w in last["warnings"]:
            st.warning(w)

    with st.form("ticket_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        customer = c1.text_input("Customer ID or reference (optional)", key="f_customer",
                                 placeholder="e.g. CUST-10482")
        subject = c2.text_input("Subject (optional)", key="f_subject",
                                placeholder="e.g. Order not received")
        message = st.text_area(
            "Customer message *", key="f_message", height=150,
            max_chars=config.MESSAGE_HARD_LIMIT,
            placeholder="Paste or type the customer's message exactly as they wrote it.")
        c3, c4, c5 = st.columns(3)
        channel = c3.selectbox("Channel (optional)", [NOT_SET] + schema.CHANNELS,
                               key="f_channel")
        department = c4.text_input("Department (optional)", key="f_department",
                                   placeholder="e.g. Billing")
        ticket_date = c5.date_input("Ticket date", value=dt.date.today(),
                                    max_value=dt.date.today(), key="f_date",
                                    help="Today's date records the exact submission time. "
                                         "An earlier date is stored without a time.")
        submitted = st.form_submit_button("Save ticket", type="primary")

    if submitted:
        result = ingestion.submit_ticket(
            repo, message=message, customer_id=customer or None, subject=subject or None,
            channel=None if channel == NOT_SET else channel,
            department=department or None, ticket_date=ticket_date)
        if result.ok:
            st.session_state["last_submit"] = {"ticket_id": result.ticket_id,
                                               "warnings": result.warnings}
            for k in FORM_KEYS:  # clear the form only after a successful save
                st.session_state.pop(k, None)
            st.rerun()
        else:
            for e in result.errors:
                st.error(e)
            for w in result.warnings:
                st.warning(w)

    st.caption("Analysis (category, sentiment, priority) will run on saved tickets once those "
               "phases are built.")

# ========================================================================== CSV upload
with upload_tab:
    with st.expander("What should the CSV look like?", expanded=False):
        st.markdown("Only **ticket_id** and **message** are required. Dates must be written "
                    "as `YYYY-MM-DD` or `YYYY-MM-DD HH:MM`.")
        st.dataframe(pd.DataFrame(
            [{"column": c, "required": "Yes" if c in schema.REQUIRED_COLUMNS else "No",
              "description": schema.COLUMN_DESCRIPTIONS[c]} for c in schema.ALL_COLUMNS]),
            hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download template CSV", config.UPLOAD_TEMPLATE_CSV.read_bytes(),
                           file_name="supportiq_template.csv", mime="text/csv")
        d2.download_button("Download a practice file with mistakes",
                           config.MESSY_DEMO_CSV.read_bytes(),
                           file_name="supportiq_practice_with_errors.csv", mime="text/csv",
                           help="Upload this to see how problems are reported.")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="csv_upload",
                                help=f"Up to {config.MAX_UPLOAD_MB:g} MB and "
                                     f"{config.MAX_UPLOAD_ROWS:,} rows.")

    if uploaded is not None:
        data = uploaded.getvalue()
        file_key = hashlib.sha256(data).hexdigest()
        imported = st.session_state.setdefault("imported_files", {})

        if file_key in imported:
            st.success(f"This file was imported: {imported[file_key]}")
            st.caption("Upload a different file to import more tickets.")
        else:
            cache = st.session_state.get("upload_validation")
            if not cache or cache["key"] != file_key:
                with st.spinner("Checking the file…"):
                    result = ingestion.validate_upload(repo, data)
                cache = {"key": file_key, "result": result}
                st.session_state["upload_validation"] = cache
            result = cache["result"]

            if not result.ok:
                st.error("This file can't be imported:")
                for issue in result.file_errors:
                    st.markdown(f"- {ui.escape_md(issue.message)}")
            else:
                s = result.summary()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Rows in file", f"{s['rows_read']:,}")
                m2.metric("Ready to import", f"{s['rows_valid']:,}")
                m3.metric("Rejected", f"{s['rows_rejected']:,}")
                m4.metric("Warnings", f"{s['warnings']:,}")

                renamed = {k: v for k, v in result.column_mapping.items() if k != v}
                if renamed:
                    st.caption("Columns matched by name: " + ", ".join(
                        f"'{ui.escape_md(k)}' → {v}" for k, v in renamed.items()))

                t1, t2, t3 = st.tabs(["Preview", f"Rejected rows ({s['rows_rejected']})",
                                      f"Warnings ({s['warnings']})"])
                with t1:
                    if result.valid.empty:
                        st.info("No rows passed the checks.")
                    else:
                        st.dataframe(result.valid.head(50), hide_index=True)
                        if len(result.valid) > 50:
                            st.caption(f"Showing the first 50 of {len(result.valid):,} rows.")
                with t2:
                    if result.rejected.empty:
                        st.success("No rows were rejected.")
                    else:
                        st.markdown("These rows will **not** be imported. Fix them in your file "
                                    "and upload it again.")
                        st.dataframe(result.rejected, hide_index=True)
                        st.download_button("Download rejected rows",
                                           result.rejected.to_csv(index=False).encode("utf-8"),
                                           file_name="rejected_rows.csv", mime="text/csv")
                with t3:
                    warnings = result.issues_frame()
                    warnings = warnings[warnings["severity"] == "warning"]
                    if warnings.empty:
                        st.success("No warnings.")
                    else:
                        st.markdown("These rows **will** be imported; the notes explain what "
                                    "was adjusted.")
                        st.dataframe(warnings.drop(columns=["severity"]), hide_index=True)

                n = s["rows_valid"]
                if st.button(f"Import {n:,} valid ticket(s)", type="primary", disabled=n == 0,
                             key="import_button"):
                    outcome = ingestion.import_validated(repo, result, file_name=uploaded.name)
                    if outcome.ok:
                        imported[file_key] = (f"{outcome.imported:,} ticket(s) saved, "
                                              f"{outcome.rejected:,} rejected row(s) skipped.")
                        st.session_state.pop("upload_validation", None)
                        st.rerun()
                    else:
                        st.error(outcome.message)
