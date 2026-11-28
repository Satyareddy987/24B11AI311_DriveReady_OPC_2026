# Fresh Mart AI — Day 4

A supermarket sales and operations assistant built with LangChain, Groq and Google Sheets, following the Day 4 tool-calling learning task.

## Files
- `task.py`: agent, three tools, Google Sheets authentication and chat loop.
- `test.csv`: eight manual behavioral tests (question, expected_behavior).
- `README.md`: setup and usage.

## Run in Google Colab

1. Open a new notebook at https://colab.research.google.com/.
2. Run:
   ```python
   %pip install -U langchain langchain-groq gspread google-auth pydantic
   ```
3. In Colab Secrets (key icon), add `GROQ_API_KEY` and enable notebook access. Do not share the key in chat or source code.
4. Upload `task.py` and optionally `test.csv` into `/content`.
5. Run:
   ```python
   %run /content/task.py
   ```
6. Authorise Google access when prompted. The program opens or creates **Fresh Mart AI - Supermarket CRM** and prints its URL. If Google access fails, verify your account permissions and authentication.
7. Open the spreadsheet and add authorised inventory rows under the existing headers. Do not change header names. Type questions in the Colab input prompt. Use `reset` to clear memory and `exit` to stop.

The default model is `openai/gpt-oss-20b`, matching the reference. Change `MODEL_ID` if your Groq account requires a different tool-capable model.

## Google Sheets structure

### Inventory

| product_id | product_name | category | brand | unit | unit_price_inr | stock_quantity | location | status | last_verified_at |
|---|---|---|---|---|---:|---:|---|---|---|
| P001 | Rice | Groceries | Demo Brand | 1 kg | 65 | 40 | Anaparthy | AVAILABLE | 2026-11-28 |
| P002 | Tomato | Fresh vegetables | Demo Brand | 1 kg | 40 | 20 | Anaparthy | AVAILABLE | 2026-11-28 |
| P003 | Milk | Dairy | Demo Brand | 1 L | 60 | 0 | Anaparthy | OUT_OF_STOCK | 2026-11-28 |

These rows are **fictional test data**, not verified supermarket stock. Use them only in a test workbook; update the verification date when checking actual stock. Stock quantity counts the listed selling units. Prices are per listed unit. The program does not seed any inventory automatically.

### Leads

`lead_id`, `created_at_utc`, `customer_name`, `contact`, `preferred_product`, `quantity`, `budget_max_inr`, `location`, `purchase_timeline`, `notes`, `consent_confirmed`.

The agent appends records only after explicit consent. Contact is optional. Use a test workbook and fictional customer details for exercises; restrict access to actual customer records.

## Tools

- `search_inventory`: reads the current sheet and filters by keywords, unit price, category, brand, location and minimum stock. Only AVAILABLE rows with sufficient stock are returned.
- `calculate_shopping_bill`: calculates subtotal, discount and estimated total using Python. Example: 5 units at ₹80 with 10% discount = ₹360. No checkout or payment occurs.
- `save_qualified_lead`: validates a customer enquiry with Pydantic and appends it to Leads. The exact confirmation command is `Yes, I agree. Save my enquiry with the details I provided.` The user must review the proposed details first. One write attempt is permitted per confirmation; a failed or ambiguous write must be inspected before retrying.

## Testing

Open `test.csv` and manually ask each question, checking the expected behavior and tool effects. Cases 4 and 5 must run consecutively in the same session: provide any missing details and review the proposed record before confirming. Verify that Leads remains unchanged before consent and that one row is appended after a successful save. This is a live write test: use fictional details and a test spreadsheet. Reset between unrelated cases. For inventory tests, results depend on the rows you enter. Confirm the nonexistent product is absent before case 8. The CSV is a manual test specification, not an automated evaluator.

## Limitations

- Eight recent user/assistant turns are stored in session memory; reset does not delete saved Google Sheet rows.
- The agent relies on the sheet and its verification dates; there is no automatic freshness threshold or independent stock verification.
- No checkout, order, delivery, WhatsApp, email or payment integration is connected.
- No guaranteed allergen or expiry verification; check product labels and staff records.
- API and Google Sheets access, model availability and tool behavior require live testing with your account. Python syntax was checked locally only.
