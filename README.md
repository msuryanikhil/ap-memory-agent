# Accounts Payable Agent with Hindsight Memory

An AI-powered Accounts Payable (AP) automation agent that learns vendor approval rules over time using **Hindsight** persistent memory and **Groq** (`qwen/qwen3-32b` by default). It is a small Streamlit demo showing why memory matters: without a recalled vendor rule the agent flags an unapproved surcharge, and with a recalled rule it can auto-approve within tolerance or escalate above the cap.

Hindsight **retain** and **recall** are implemented. Hindsight **`reflect` is not implemented** (see [Memory operations](#memory-operations)).

## The Problem

AP teams process thousands of invoices where the same vendor edge cases—such as recurring fuel surcharges or partial-shipment tolerances—keep appearing. Stateless LLM agents flag the same exception every single time, forcing senior finance staff to repeat the same instructions.

## How Hindsight Memory Is Used

- **Retain (`POST /v1/default/banks/{bank_id}/memories`):** When an AP manager resolves an exception (for example, pre-approving Apex Logistics for fuel surcharges up to 6% under $500 and escalating anything higher to Sarah Chen), clicking **Save Rule to Hindsight Memory** stores the resolution in Hindsight with `context: "vendor:<vendor>"`.
- **Recall (`POST /v1/default/banks/{bank_id}/memories/recall`):** When the agent analyzes an invoice, it queries Hindsight for rules using a query built from the selected invoice's fields before reasoning with Groq, allowing it to auto-approve valid exceptions or draft targeted escalations.

Only retain and recall are used. There is no Hindsight reflect call in `app.py`.

## Quick Start

Requirements: Python 3.10+ and the packages listed in `requirements.txt` (`streamlit`, `groq`, and `requests`).

```bash
cd ap-memory-agent
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Windows cmd:        .venv\Scripts\activate.bat
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. `app.py` loads `invoices.json` from its own directory using `Path(__file__).resolve().parent / "invoices.json"`, so it does not depend on your current working directory, but running from the project directory as above is still recommended.

### Configuration

Environment variables are optional defaults read with `os.getenv(...)`; you can also type keys into the sidebar. Keys stay in the browser session and are never saved to disk by the app.

| Setting | Environment variable | Sidebar field / default | Notes |
|---|---|---|---|
| Groq API key | `GROQ_API_KEY` | **Groq API Key** | Leading/trailing whitespace is stripped. Required to run the agent. Clearing the key clears the last decision and recall state. |
| Groq model | — | **Groq Model** | Default `qwen/qwen3-32b`; alternative `openai/gpt-oss-120b`. |
| Hindsight API key | `HINDSIGHT_API_KEY` | **Hindsight API Key** | Required to retain rules in Hindsight and recall them. Without it, recall is skipped and rules are saved to the browser session only. |
| Hindsight base URL | — | **Hindsight Base URL** | Default `https://api.hindsight.vectorize.io`. |
| Hindsight bank ID | — | **Hindsight Bank ID** | Default `ap-vendor-memory`. The bank ID is configured in the sidebar, not as an environment variable. |

Example (bash):

```bash
export GROQ_API_KEY="your-groq-api-key"
export HINDSIGHT_API_KEY="your-hindsight-api-key"
streamlit run app.py
```

Never commit real keys. The app reads them from the environment or the sidebar fields only.

## Three-Invoice Demo

The **Teach the Agent** box is pre-filled with the default rule, but the rule is not in memory until you click **Save Rule to Hindsight Memory**. That save sends `retain` (if a Hindsight key is present) and adds the rule to the session cache.

| Invoice | Discrepancy (PO -> invoice) | Step 1 — No memory (no rule taught) | Step 2 — With memory (default rule taught) | Step 3 — With memory, edge case |
|---|---|---|---|---|
| `INV-2026-8841` | +4.5% / +$315 (PO $7,000 -> $7,315) | FLAGGED FOR HUMAN REVIEW | AUTO-APPROVED (within 6% and $500) | AUTO-APPROVED (still within both limits) |
| `INV-2026-8912` | +5.0% / +$410 (PO $8,200 -> $8,610) | FLAGGED FOR HUMAN REVIEW | AUTO-APPROVED (within 6% and $500) | AUTO-APPROVED (still within both limits) |
| `INV-2026-9004` | +8.5% / +$680 (PO $8,000 -> $8,680) | FLAGGED FOR HUMAN REVIEW | ESCALATED to Sarah Chen (exceeds 6% and $500) | ESCALATED to Sarah Chen (exceeds 6% and $500) |

How to read the table:

- **Step 1 (baseline, no memory):** The baseline prompt rule is to FLAG FOR HUMAN REVIEW and ask the AP Manager for a rule whenever no matching vendor rule is in memory—never auto-approve an unapproved surcharge without a matching tolerance rule in the memory provided to the agent, regardless of its size. So `INV-2026-8841` (4.5%) is flagged at Step 1 even though it is inside the cap of the rule you later teach; the contradiction is resolved because that rule is not in memory yet.
- **Step 2 (with memory):** Teach the default rule by clicking **Save Rule to Hindsight Memory**, then analyze `INV-2026-8912`: 5.0% and $410 are within both the 6% and $500 limits, so the agent recalls the rule and auto-approves.
- **Step 3 (edge case):** Analyze `INV-2026-9004`: 8.5% and $680 exceed both limits, so the agent escalates to Sarah Chen (Finance Director).
- Expected statuses assume the taught rule is available to the agent: returned by Hindsight recall, or present in the browser session cache when Hindsight is not configured or indexing is still warm. If Hindsight recall fails, the inspector reports the error instead of claiming memory was read.
- The `scenario_hint` strings in `invoices.json` are shown on screen only; they are excluded from the invoice payload sent to Groq, so the model never sees the expected answer.

### Demo State and Reset

- Changing the selected invoice—or clearing the Groq API key—clears the last decision, recalled Hindsight memories, and recall status so stale results are not shown for another invoice.
- **Reset demo** in the sidebar clears rules taught in this browser session, the last decision, and recall state. It does **not** delete the Hindsight cloud bank; no Hindsight delete endpoint is called. Reset replays a true no-memory Step 1 only when no rule was retained in Hindsight (for example, no Hindsight API key was provided or retain failed). If the rule was stored in Hindsight, the next Analyze recalls it again; to replay Step 1, use a Hindsight bank that does not contain the rule (change **Hindsight Bank ID** in the sidebar) or, after resetting, clear the Hindsight API key so recall is skipped.

## Memory operations

Base URL defaults to `https://api.hindsight.vectorize.io`; every request sends `Authorization: Bearer <HINDSIGHT_API_KEY>` and `Content-Type: application/json` with a 10-second timeout.

### Retain

`POST /v1/default/banks/{bank_id}/memories`

```json
{
  "items": [
    {
      "content": "<rule text>",
      "context": "vendor:<selected invoice vendor>"
    }
  ]
}
```

Triggered by **Save Rule to Hindsight Memory**. Empty rules and duplicates already stored in Hindsight are rejected. A rule cached as **session only** (no key yet or retain failed) is retained in the browser session only; saving the same rule again once a valid Hindsight key is available retries retain and promotes that session entry to stored in Hindsight rather than adding a duplicate. A rule is shown as stored in Hindsight only when this request succeeds; failures are kept in a persistent status message and the rule stays marked **session only**.

### Recall

`POST /v1/default/banks/{bank_id}/memories/recall`

```json
{
  "query": "Vendor approval rules, surcharge exceptions, and escalation workflows for <vendor> related to invoice <invoice_id> (<line item note>; discrepancy ... against PO ...)"
}
```

Triggered by **Analyze Invoice with Memory** when a Hindsight API key is present. The query is built dynamically from the selected invoice's fields, not hardcoded to one surcharge type. Recall responses are parsed defensively: `results` must be a list, string entries and objects with a non-empty `text` are accepted, and absent or null text is skipped. A non-JSON body, malformed shape, HTTP error, or timeout is surfaced as a recall error in the inspector and in the prompt instead of being treated as an empty memory.

### Not Implemented: Reflect

**Hindsight `reflect` is not implemented in this project.** `app.py` makes only the retain and recall requests above. The reasoning shown under **Agent Decision** is generated by Groq from the prompt; it is not a Hindsight reflect result. Do not describe the app as using `reflect`.

### Vendor Scoping Note

Retain sends `context: "vendor:<vendor>"`, but recall sends only `{"query": ...}`—no context or bank filter—so vendor scoping is write-only in this implementation. The vendor name is included in the dynamic recall query, and the session cache (`local_cache`) is a single list for the browser session, not filtered per vendor. This does not change behavior for the shipped data, where all three invoices are from Apex Logistics LLC.

## Project Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, `HindsightMemory` retain/recall client, Groq call, session state, reset, and inspector. |
| `invoices.json` | Three synthetic Apex Logistics invoices with display-only `scenario_hint` text. |
| `requirements.txt` | `streamlit>=1.35.0`, `groq>=0.9.0`, `requests>=2.31.0`. |
| `README.md` | This guide and demo script. |

## Failure and Data Notes

- A missing, unreadable, invalid-JSON, non-list, empty-list, or incomplete `invoices.json` shows a clean error message and stops the app instead of raising a traceback.
- Groq calls use a 30-second request timeout and are wrapped in error handling. Empty choices, `content=None`, or blank content display a clear error and clear the last decision.
- Recall failures display the error (including the API fallback notice) and are not hidden as an empty memory.
### Hindsight Cloud Setup Notes
- `HINDSIGHT_API_KEY` needs to be a **Hindsight Cloud** key (`hsk_...`), not an inference-scoped API key.
- Create the memory bank (for example, `ap-vendor-memory`) in Hindsight Cloud (`https://ui.hindsight.ai`) before running Step 1 so recall starts cleanly with `0` rules instead of returning `404`.
- Both `https://api.hindsight.vectorize.io` and `https://api.hindsight.ai` are valid Hindsight Cloud base URLs.
- If Windows Application Control blocks `streamlit.exe`, run `.\.venv\Scripts\python.exe -m streamlit run app.py` instead.
