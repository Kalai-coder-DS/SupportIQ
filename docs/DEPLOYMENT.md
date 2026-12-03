# Deploying SupportIQ

> **Status:** SupportIQ has **not** been deployed yet. These instructions were written in
> December 2026 from Streamlit's documentation; hosting services change, so check the linked
> pages if a step looks different.

## Recommended: Streamlit Community Cloud (free)

Streamlit Community Cloud runs Streamlit apps straight from a GitHub repository.

### Before you deploy

- The repository must be on GitHub (it is). The trained model (`artifacts/`), sample data and
  `.streamlit/config.toml` are committed, so the app works without any extra steps.
- `requirements.txt` lists every package; Community Cloud installs it automatically.
- Never commit `.env` (it is in `.gitignore`).

### Steps

1. Sign in at **share.streamlit.io** with your GitHub account.
2. Click **Create app** / **New app** and choose:
   - Repository: `Kalai-coder-DS/SupportIQ-AI-Powered-Customer-Support-Ticket-Intelligence-Platform`
   - Branch: `main`
   - Main file path: `app.py`
3. Click **Advanced settings**:
   - **Python version:** choose **3.12**. The version can only be changed later by deleting
     and redeploying the app, and a `runtime.txt` file is not used for this.
   - **Secrets (optional, for AI replies):** paste the same settings you would put in `.env`,
     in TOML format. Top-level secrets are passed to the app as environment variables, which
     is how SupportIQ reads them:

     ```toml
     SUPPORTIQ_LLM_PROVIDER = "anthropic"
     SUPPORTIQ_LLM_API_KEY = "your-key-here"
     ```
4. Click **Deploy** and wait a few minutes. Your app gets an address ending in `.streamlit.app`.
5. Open it, choose **Demo data** in the sidebar and click **Load demo data** to check it works.

### Limitations of the free tier — read before sharing

| Limitation | What it means for SupportIQ |
|---|---|
| **Storage is temporary.** Local files are not kept; only files in the GitHub repository are restored when the app restarts or redeploys. | The SQLite database (`db/supportiq.db`) — submitted tickets, uploads, statuses and notes — is **lost** on restart, redeploy or after sleeping. Treat the hosted app as a **demo**; reload the demo data after a restart. |
| **Apps sleep** after 12 hours without visitors. | The first visitor sees a "wake up" button and waits a short while. |
| **Shared, limited resources** (roughly 1–2.7 GB memory; limits can change without notice). | Fine for the demo data. Very large uploads (tens of thousands of tickets) may be slow or hit memory limits. |
| **Public by default.** | Anyone with the link can use the app and see whatever is in its database. **Do not upload real customer data** to a public demo. |
| **No uptime guarantee.** | Not suitable for production use. |

For real use, replace SQLite with a hosted database (for example PostgreSQL) so data survives
restarts, and add sign-in. That is listed under *Future improvements* in the README.

### Updating the deployed app

Push changes to the `main` branch; Community Cloud picks them up automatically. Python version
changes need a delete-and-redeploy (see step 3).

## Other options

- **Run locally** (the most reliable for real data): `streamlit run app.py` on your own machine.
  Data stays in `db/supportiq.db` and survives restarts.
- **Other hosts / containers:** any service that can run `pip install -r requirements.txt` and
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` can host SupportIQ. Check
  whether its disk is persistent before relying on the SQLite file.

## References

- Deploy your app on Community Cloud — https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Secrets management for Community Cloud — https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
- Upgrade your app's Python version — https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python
- Manage your app (resources, hibernation) — https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
- Forum answer on local SQLite files being ephemeral — https://discuss.streamlit.io/t/can-streamlit-community-cloud-recover-a-lost-local-sqlite-file-after-a-reboot-redeploy/121770
