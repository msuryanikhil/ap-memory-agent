import json
import os
from pathlib import Path

import requests
import streamlit as st
from groq import Groq

st.set_page_config(page_title="AP Memory Agent", page_icon="🧾", layout="wide")

GROQ_TIMEOUT_SECONDS = 30.0
HINDSIGHT_TIMEOUT_SECONDS = 10
REQUIRED_INVOICE_KEYS = (
    "invoice_id",
    "vendor",
    "po_number",
    "po_amount",
    "invoice_amount",
    "discrepancy_amount",
    "discrepancy_percent",
    "line_item_note",
    "payment_terms",
    "scenario_hint",
)
NUMERIC_INVOICE_KEYS = ("po_amount", "invoice_amount", "discrepancy_amount", "discrepancy_percent")


class InvoiceDataError(Exception):
    """Raised when invoices.json cannot be loaded or fails validation."""


# --- Hindsight Memory Client ---
class HindsightMemory:
    def __init__(self, api_key: str, base_url: str, bank_id: str):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.bank_id = bank_id.strip()
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def retain(self, content: str, context: str = "ap_policy"):
        url = f"{self.base_url}/v1/default/banks/{self.bank_id}/memories"
        payload = {"items": [{"content": content, "context": context}]}
        try:
            resp = requests.post(url, json=payload, headers=self.headers, timeout=HINDSIGHT_TIMEOUT_SECONDS)
            resp.raise_for_status()
            return True, resp.json()
        except Exception as e:
            return False, str(e)

    def recall(self, query: str):
        # Only {"query": ...} is sent here; vendor context from retain is write-only.
        url = f"{self.base_url}/v1/default/banks/{self.bank_id}/memories/recall"
        payload = {"query": query}
        try:
            resp = requests.post(url, json=payload, headers=self.headers, timeout=HINDSIGHT_TIMEOUT_SECONDS)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("recall response must be a JSON object")
            results = data.get("results", [])
            if not isinstance(results, list):
                raise ValueError("recall response 'results' must be a list")
            recalled = []
            for item in results:
                if isinstance(item, str):
                    text = item
                elif isinstance(item, dict):
                    text = item.get("text")
                else:
                    text = None
                if isinstance(text, str) and text.strip():
                    recalled.append(text.strip())
            return True, recalled
        except Exception as e:
            return False, f"API fallback notice: {e}"


@st.cache_data
def load_invoices():
    path = Path(__file__).resolve().parent / "invoices.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise InvoiceDataError(f"file not found: {path}")
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise InvoiceDataError(f"invalid JSON in {path}: {e}")
    except OSError as e:
        raise InvoiceDataError(f"could not read {path}: {e}")

    if not isinstance(data, list):
        raise InvoiceDataError(f"{path} must contain a JSON list of invoices.")
    if not data:
        raise InvoiceDataError(f"{path} contains an empty invoice list.")

    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise InvoiceDataError(f"invoice #{idx} in {path} must be a JSON object.")
        missing = [key for key in REQUIRED_INVOICE_KEYS if key not in item]
        if missing:
            raise InvoiceDataError(f"invoice #{idx} in {path} is missing required key(s): {', '.join(missing)}.")
        for key in NUMERIC_INVOICE_KEYS:
            value = item[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvoiceDataError(f"invoice #{idx} in {path} has non-numeric '{key}': {value!r}.")
    return data


# --- Session State for Demo Transparency ---
if "local_cache" not in st.session_state:
    st.session_state.local_cache = []  # rules taught this session: {"text", "vendor", "stored_in_hindsight"}
if "last_decision" not in st.session_state:
    st.session_state.last_decision = None
if "recalled_memories" not in st.session_state:
    st.session_state.recalled_memories = []  # Hindsight recall results only
if "recall_status" not in st.session_state:
    st.session_state.recall_status = None  # None | "ok" | "error" | "skipped"
if "recall_error" not in st.session_state:
    st.session_state.recall_error = None
if "retain_status" not in st.session_state:
    st.session_state.retain_status = None  # (level, message), kept across reruns
if "groq_error" not in st.session_state:
    st.session_state.groq_error = None
if "active_invoice_id" not in st.session_state:
    st.session_state.active_invoice_id = None

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key_input = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    groq_model = st.selectbox("Groq Model", ["qwen/qwen3-32b", "openai/gpt-oss-120b"])
    st.divider()
    hindsight_api_key_input = st.text_input("Hindsight API Key", type="password", value=os.getenv("HINDSIGHT_API_KEY", ""))
    hindsight_url = st.text_input("Hindsight Base URL", value="https://api.hindsight.vectorize.io")
    bank_id = st.text_input("Hindsight Bank ID", value="ap-vendor-memory")
    st.caption("Keys stay in your browser session and are never saved to disk.")
    st.divider()
    reset_demo_btn = st.button("🔄 Reset demo", use_container_width=True)
    st.caption(
        "Reset demo clears rules taught in this browser session, the last decision, and recall state. "
        "It does not delete the Hindsight cloud bank."
    )

groq_api_key = groq_api_key_input.strip()
hindsight_api_key = hindsight_api_key_input.strip()

# Clearing the Groq key invalidates any decision or recall tied to it.
if not groq_api_key:
    st.session_state.last_decision = None
    st.session_state.groq_error = None
    st.session_state.recalled_memories = []
    st.session_state.recall_status = None
    st.session_state.recall_error = None

if reset_demo_btn:
    st.session_state.local_cache = []
    st.session_state.last_decision = None
    st.session_state.recalled_memories = []
    st.session_state.recall_status = None
    st.session_state.recall_error = None
    st.session_state.retain_status = None
    st.session_state.groq_error = None
    st.session_state.active_invoice_id = None

# --- Load Synthetic Invoices ---
try:
    invoices = load_invoices()
except InvoiceDataError as e:
    st.error(f"Could not load invoices: {e}")
    st.stop()

st.title("🧾 Accounts Payable Agent with Hindsight Memory")
st.markdown("Processes vendor invoice discrepancies by recalling past approvals, vendor patterns, and escalation rules.")

col_left, col_mid, col_right = st.columns([1.1, 1.3, 1.0])

# --- LEFT COLUMN: Invoice Selector ---
with col_left:
    st.subheader("1. Incoming Invoice")
    invoice_labels = [f"{inv['invoice_id']} — {inv['vendor']} (+{inv['discrepancy_percent']}%)" for inv in invoices]
    selected_idx = st.selectbox("Select an invoice to process:", range(len(invoices)), format_func=lambda i: invoice_labels[i])
    inv = invoices[selected_idx]

    if st.session_state.active_invoice_id != inv["invoice_id"]:
        st.session_state.active_invoice_id = inv["invoice_id"]
        st.session_state.last_decision = None
        st.session_state.recalled_memories = []
        st.session_state.recall_status = None
        st.session_state.recall_error = None
        st.session_state.groq_error = None

    st.info(inv["scenario_hint"])
    st.json({
        "Invoice ID": inv["invoice_id"],
        "Vendor": inv["vendor"],
        "PO Number": inv["po_number"],
        "PO Amount": f"${inv['po_amount']:,.2f}",
        "Invoice Amount": f"${inv['invoice_amount']:,.2f}",
        "Discrepancy": f"+${inv['discrepancy_amount']:,.2f} ({inv['discrepancy_percent']}%)",
        "Note": inv["line_item_note"],
        "Terms": inv["payment_terms"],
    })

    analyze_btn = st.button("🔍 Analyze Invoice with Memory", type="primary", use_container_width=True)
    demo_state_slot = st.empty()

# --- MIDDLE COLUMN: Agent Decision & Teaching ---
with col_mid:
    st.subheader("2. Agent Decision")

    if analyze_btn:
        if not groq_api_key:
            st.session_state.last_decision = None
            st.session_state.groq_error = "Please enter your Groq API Key in the sidebar."
        else:
            st.session_state.groq_error = None
            query = (
                f"Vendor approval rules, surcharge exceptions, and escalation workflows for {inv['vendor']} "
                f"related to invoice {inv['invoice_id']} ({inv['line_item_note']}; "
                f"discrepancy {inv['discrepancy_percent']}% / ${inv['discrepancy_amount']:,.2f} "
                f"against PO {inv['po_number']} of ${inv['po_amount']:,.2f})"
            )
            if hindsight_api_key:
                mem_client = HindsightMemory(hindsight_api_key, hindsight_url, bank_id)
                ok, res = mem_client.recall(query)
                if ok:
                    st.session_state.recalled_memories = list(dict.fromkeys(res))
                    st.session_state.recall_status = "ok"
                    st.session_state.recall_error = None
                else:
                    st.session_state.recalled_memories = []
                    st.session_state.recall_status = "error"
                    st.session_state.recall_error = str(res)
            else:
                st.session_state.recalled_memories = []
                st.session_state.recall_status = "skipped"
                st.session_state.recall_error = None

            hindsight_memories = list(dict.fromkeys(st.session_state.recalled_memories))
            session_rules = list(dict.fromkeys(entry["text"] for entry in st.session_state.local_cache))

            if st.session_state.recall_status == "ok":
                hindsight_block = (
                    "\n".join(f"- {m}" for m in hindsight_memories)
                    or "No vendor rules were returned by Hindsight recall."
                )
            elif st.session_state.recall_status == "error":
                hindsight_block = (
                    f"Recall failed ({st.session_state.recall_error}); no Hindsight memory was read. "
                    "Do not assume any rule was recalled."
                )
            else:
                hindsight_block = "Hindsight recall was not run (no Hindsight API key). No Hindsight memory was read."
            session_block = "\n".join(f"- {r}" for r in session_rules) or "No rules were taught in this browser session."

            prompt_invoice = {k: v for k, v in inv.items() if k != "scenario_hint"}
            prompt = f"""You are a senior Accounts Payable automation agent.
Analyze this invoice discrepancy using ONLY the memory provided below. Do not invent or assume vendor rules that are not in memory.

INVOICE:
{json.dumps(prompt_invoice, indent=2)}

RECALLED HINDSIGHT MEMORY:
{hindsight_block}

SESSION-CACHED RULES (taught in this browser session, not confirmed recalled from Hindsight):
{session_block}

Respond clearly with:
1. **Status:** [AUTO-APPROVED | FLAGGED FOR HUMAN REVIEW | ESCALATED]. Baseline rule: if no matching vendor rule is present in the memory above, FLAG FOR HUMAN REVIEW and ask the AP Manager for a rule; never auto-approve an unapproved surcharge without a matching vendor rule in memory, regardless of its size.
2. **Reasoning:** Cite the exact matching rule from memory if one exists, and say whether it came from Hindsight recall or the session cache. If no rule exists, state that you have no prior memory for this vendor's surcharge policy and ask the AP Manager for a rule.
3. **Action / Draft:** If escalated, draft a 3-line escalation email to the named approver. If auto-approved, output the ledger booking summary. If flagged for human review, state what guidance is needed from the AP Manager.
"""

            try:
                with st.spinner("Recalling memory & reasoning with Groq..."):
                    client = Groq(api_key=groq_api_key, timeout=GROQ_TIMEOUT_SECONDS)
                    completion = client.chat.completions.create(
                        model=groq_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                    )
                choices = getattr(completion, "choices", None) or []
                if not choices:
                    raise ValueError("Groq returned no choices.")
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None) if message is not None else None
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Groq returned an empty decision.")
                st.session_state.last_decision = content.strip()
                st.session_state.groq_error = None
            except Exception as e:
                st.session_state.last_decision = None
                st.session_state.groq_error = f"Groq request failed: {e}"

    if st.session_state.groq_error:
        st.error(st.session_state.groq_error)
    if st.session_state.last_decision:
        st.markdown(st.session_state.last_decision)
    elif not st.session_state.groq_error:
        st.caption("Click **Analyze Invoice with Memory** to run the agent.")

    st.divider()
    st.subheader("3. Teach the Agent (Retain to Hindsight)")
    default_rule = (
        "Apex Logistics LLC is pre-approved for diesel fuel surcharges up to 6% "
        "as long as the surcharge is under $500. Any surcharge above 6% or $500 "
        "must be escalated to Sarah Chen (Finance Director) for manual sign-off."
    )
    new_rule = st.text_area("Resolution / Vendor Exception Rule:", value=default_rule, height=100)

    if st.button("🧠 Save Rule to Hindsight Memory", use_container_width=True):
        rule_text = new_rule.strip()
        existing_entry = next(
            (
                entry
                for entry in st.session_state.local_cache
                if entry["text"].strip().lower() == rule_text.lower()
            ),
            None,
        )
        if not rule_text:
            st.session_state.retain_status = ("error", "Rule is empty — nothing was saved.")
        elif existing_entry is not None and existing_entry["stored_in_hindsight"]:
            st.session_state.retain_status = (
                "warning",
                "That rule is already stored in Hindsight — duplicate not added.",
            )
        elif hindsight_api_key:
            mem_client = HindsightMemory(hindsight_api_key, hindsight_url, bank_id)
            ok, res = mem_client.retain(rule_text, context=f"vendor:{inv['vendor']}")
            if ok:
                if existing_entry is not None:
                    existing_entry["text"] = rule_text
                    existing_entry["vendor"] = inv["vendor"]
                    existing_entry["stored_in_hindsight"] = True
                else:
                    st.session_state.local_cache.append({
                        "text": rule_text,
                        "vendor": inv["vendor"],
                        "stored_in_hindsight": True,
                    })
                st.session_state.retain_status = (
                    "success",
                    f"Saved to Hindsight memory (bank `{bank_id.strip()}`) and cached for this session. "
                    "Run Analyze on another invoice to use the stored rule.",
                )
            else:
                if existing_entry is None:
                    st.session_state.local_cache.append({
                        "text": rule_text,
                        "vendor": inv["vendor"],
                        "stored_in_hindsight": False,
                    })
                st.session_state.retain_status = (
                    "warning",
                    f"Not stored in Hindsight — retained in this session only (Hindsight API note: {res}).",
                )
        else:
            if existing_entry is None:
                st.session_state.local_cache.append({
                    "text": rule_text,
                    "vendor": inv["vendor"],
                    "stored_in_hindsight": False,
                })
            st.session_state.retain_status = (
                "info",
                "This rule is in this session only. Add your Hindsight API key in the sidebar to persist it to Hindsight Cloud."
                if existing_entry is not None
                else "Saved to this session only. Add your Hindsight API key in the sidebar to persist rules to Hindsight Cloud.",
            )

    if st.session_state.retain_status:
        status_level, status_message = st.session_state.retain_status
        {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[status_level](status_message)

    recall_summary = {
        None: "not run",
        "ok": f"returned {len(st.session_state.recalled_memories)} rule(s)",
        "error": "failed",
        "skipped": "skipped (no Hindsight key)",
    }[st.session_state.recall_status]
    demo_state_slot.caption(
        f"Demo state — Step {selected_idx + 1}/{len(invoices)} · "
        f"{len(st.session_state.local_cache)} session rule(s) · Hindsight recall: {recall_summary} · "
        f"decision: {'ready' if st.session_state.last_decision else 'none'}"
    )

# --- RIGHT COLUMN: Live Hindsight Memory Inspector ---
with col_right:
    st.subheader("🧠 Hindsight Memory Inspector")
    st.caption(f"Bank ID: `{bank_id.strip() or '(not set)'}`")

    recall_status = st.session_state.recall_status
    recalled_memories = st.session_state.recalled_memories
    if recall_status is None:
        st.caption("Recall has not run for this invoice yet.")
    elif recall_status == "skipped":
        st.warning(
            "Hindsight recall was skipped: no Hindsight API key. No rules were read from Hindsight; "
            "only rules taught in this session can be used."
        )
    elif recall_status == "error":
        st.error(f"Recall failed: {st.session_state.recall_error}")
    elif recalled_memories:
        st.success(f"Recall succeeded: {len(recalled_memories)} rule(s) returned from Hindsight.")
    else:
        st.warning("Recall succeeded: 0 rules returned from Hindsight.")

    if recalled_memories:
        st.markdown("**Recalled from Hindsight:**")
        for idx, memory in enumerate(recalled_memories, 1):
            st.markdown(f"{idx}. **Hindsight** — {memory}")

    if st.session_state.local_cache:
        st.markdown("**Taught in this browser session:**")
        for idx, entry in enumerate(st.session_state.local_cache, 1):
            if entry["stored_in_hindsight"]:
                st.success(
                    f"{idx}. **Hindsight** (retained and cached for this session) — {entry['text']}"
                )
            else:
                st.warning(f"{idx}. **session only** — {entry['text']}")
