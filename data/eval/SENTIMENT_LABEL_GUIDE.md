# Sentiment labelling guide — hand-written evaluation set

Labels in `sentiment_labels.csv` were assigned by the developer (one annotator, no second
opinion) **before** running the sentiment tool, using these rules:

| Label | Use when |
|---|---|
| **negative** | The customer reports something that went wrong for them, or expresses dissatisfaction or frustration — even if the wording is polite. |
| **neutral** | A question, request or instruction with no reported failure and no clear emotion. |
| **positive** | Praise or thanks is the main content of the message. |

Four tickets were hard to call and are marked `borderline = yes` with a note.

**Limits:** 48 tickets, one annotator, and only one positive example. Agreement figures from
this set are a rough indication, not a benchmark. Sentiment here describes the customer's
experience, which is not the same as urgency: priority is assessed separately (Phase 7).
