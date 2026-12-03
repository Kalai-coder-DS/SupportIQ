# Priority labelling guide — hand-written evaluation set

Labels in `priority_labels.csv` were assigned by the developer (one annotator) **before** the
priority rules were written, using these rules. Tone of voice was deliberately ignored:
a polite message can be critical, and an angry one can be low priority.

| Label | Use when |
|---|---|
| **Critical** | Possible security breach or money taken without permission — harm may continue until someone acts. |
| **High** | The customer has lost money or is owed money, cannot use a core part of the service (log in, pay, use the app), has a hard deadline at risk, or has been let down repeatedly. |
| **Medium** | Something went wrong, but the impact is limited (wrong or damaged item, a delay, a minor bug), or a request with a time limit. |
| **Low** | Questions, requests and feedback where nothing has gone wrong. |

**Limits:** one annotator and 48 tickets. Because the same person wrote these labels and
later the rules, agreement measures consistency with that person's judgement — it is a sanity
check, not proof that the rules are right for a real support team.
