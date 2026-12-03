# SupportIQ — User Guide

This guide is for anyone using SupportIQ, with no technical background needed. It walks through
each page in the order you would usually use them.

## Before you start

Start the app (see the README's *Installation* and *How to run*), and your browser opens at
`http://localhost:8501`. The **menu on the left** lists the pages. Below it, the **Data** box
lets you switch between:

- **My tickets** — tickets you type in or upload. Everything new is always saved here.
- **Demo data (synthetic)** — 3,000 made-up tickets for exploring. They never mix with yours.

### What the labels mean

Every result carries a small label showing where it came from:

| Label | Meaning |
|---|---|
| **ML model** | A program that learned from labelled example tickets. It can be wrong. |
| **Rule-based** | Fixed rules you can read — the app shows exactly which words triggered them. |
| **Statistic** | Counts and averages calculated from your tickets. |
| **AI suggestion — not sent** | A draft written by an AI service, for a person to check. |
| **Template — not AI** | A fixed reply template used when AI is switched off. |
| **Synthetic demo data** | Made-up data used only for demonstration. |

Each important result also answers three questions: **What it means**, **Why**, and **What to
do next**.

---

## 1. Home

- Click **Analyse a sample ticket now** to see a full analysis in one click.
- The **Getting started** checklist ticks itself off as you analyse a message, load the demo
  data and add a ticket of your own.

## 2. Load the demo data (optional)

In the sidebar, choose **Demo data (synthetic)**, then click **Load demo data**. The count
changes to 3,000. To start again later, use **Remove demo data** and load it again.

## 3. Submit Ticket

**One ticket:** fill in the message (required) and anything else you know — customer ID,
subject, channel, department, date — then click **Save ticket**. If you click Save twice by
accident, the second copy is not saved.

**Many tickets from a CSV file:**

1. Open the **Upload CSV** tab. *What should the CSV look like?* explains the columns and lets
   you download a template. Only `ticket_id` and `message` are required.
2. Choose your file. SupportIQ checks it first and shows:
   - **Preview** — the rows that will be imported;
   - **Rejected rows** — rows that can't be imported, each with the reason (download them,
     fix them, upload again);
   - **Warnings** — rows that will be imported, with a note about anything adjusted (for
     example a date it couldn't read).
3. Click **Import … valid ticket(s)**.

Dates must look like `2026-11-28` or `2026-11-28 14:30`. Files saved by Excel with semicolons
instead of commas are recognised automatically.

To practise, download **the practice file with mistakes** from the same section and upload it.

## 4. Analyse Ticket

1. Pick an example or paste any customer message.
2. Click **Analyse**.
3. Read the **At a glance** box: priority, category (with how confident the model is), tone of
   wording, and a suggested next step.
4. Open the tabs for details:
   - **Priority** — every point that counted, with the exact words found in the message.
   - **Category** — the words that pointed to it, the next most likely category, and how
     reliable the model is.
   - **Tone of wording** — whether the *wording* sounds positive, neutral or negative. This is
     a hint about mood only; a calm message can still describe a serious problem.
   - **Suggested reply** — click the button for a draft. Fill in anything in [square
     brackets], check every fact, then copy it into your email or helpdesk tool yourself.
     **Nothing is ever sent automatically.**
   - **How the text was read** — the original message next to the cleaned-up version the model
     reads, with every step explained.

Messages analysed here are **not saved**. Use Submit Ticket to save one.

## 5. Ticket Management

1. Use **Search** (ticket ID, customer, subject or message text) and the **Status**, **Channel**
   and date filters.
2. Choose a ticket under **Open a ticket**.
3. The summary row shows priority, category and tone. The tabs hold the details, the full
   analysis, a suggested reply (which you can save as an internal note) and how the text was
   read.
4. On the right: **change the status** (with an optional reason — every change is kept in the
   history) and **add internal notes** (visible to your team only).

Marking a ticket *Resolved* or *Closed* records the date; re-opening it clears that date, so
resolution times stay accurate.

## 6. Analytics Dashboard

1. Set the **filters** above the charts (date range, category, priority, status, channel). The
   page always says how many tickets are shown.
2. The top row shows totals, open and resolved tickets, High or Critical tickets, and the median
   resolution time (only from resolved tickets that have both dates).
3. Each chart answers a question — *Which problems come up most? How urgent are the tickets? How
   is ticket volume changing?* — with a plain-English sentence underneath. **Show data table**
   gives the exact numbers.
4. In the volume chart, **hollow points** are incomplete weeks at the start or end of the data,
   so a short week isn't mistaken for a drop.

## 7. Reports

- **Analysed tickets (CSV)** — one row per ticket with the analysis results. It is checked
  before download (every ticket present once, messages matching their IDs, results re-checked
  for a sample of tickets).
- **Summary report** — HTML (opens in any browser) or Markdown.
- **Charts** — one interactive HTML file that works offline.

The same filters as the dashboard decide which tickets are included.

## 8. About SupportIQ

The **Overview** tab explains the labels and the project. The other tabs are for readers who
want technical details: how the category model was tested, how tone and priority were checked
against hand labels, and how AI replies are kept safe.

---

## Troubleshooting

| You see | What to do |
|---|---|
| "No trained category model was found" | Run `python scripts/train_model.py`, then refresh the page. |
| "Sentiment analysis needs the 'vaderSentiment' package" | Run `pip install -r requirements.txt`. |
| "AI drafting is off" | Normal without an API key — templates are used. See the README to switch AI on. |
| A CSV is rejected for missing columns | Check it has `ticket_id` and `message` columns; save from Excel as *CSV UTF-8 (Comma delimited)*. |
| The dashboard is slow the first time | It analyses every ticket once, then remembers the results until tickets change. |
