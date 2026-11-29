# Fresh Mart AI — Day 6

A supermarket assistant demonstrating LangGraph routing and specialist nodes, adapted from the AutoMate Day 6 reference.

## Files
- `task.py`: graph, structured intent classifier, inventory filters, FAQ and general nodes, interactive chat.
- `inventory_template.csv`: header-only authorised inventory template.
- `test.csv`: ten manual behavioral tests.

## Google Colab setup

1. Install packages in a notebook cell:

```python
%pip install -U langchain-groq langgraph pydantic
```

2. Add `GROQ_API_KEY` in Colab Secrets and enable notebook access. Never paste your key into shared code.
3. Upload `task.py` and `inventory_template.csv` to the same folder (normally `/content`). Upload `test.csv` if you want to inspect the test cases.
4. Run:

```python
%run /content/task.py
```

Default model: `openai/gpt-oss-20b`. If unavailable, set `FRESHMART_MODEL` to an accessible Groq model supporting structured output before running.

## Graph workflow

START → classify → inventory_agent / faq_agent / general_agent → END.

The shared state contains message, intent, reply, sources and matches. Pydantic restricts the classifier to three routes. Inventory filters are extracted using structured output; Python checks CSV rows and formats results directly. FAQ responses use only the reference facts in the script. General responses handle greetings and shopping advice.

## Inventory template

The CSV is intentionally empty. Add authorised records with the existing columns: product_id, product_name, brand, category, unit, price_inr, stock_quantity, location, status, last_verified_at. Price is in INR per listed unit; stock is the number of those units. Only AVAILABLE rows with positive stock and valid nonnegative prices qualify. Up to five records are displayed. Example fictional test row (not included in template):

```csv
P001,Rice,Demo Brand,Groceries,1 kg,65,40,Visakhapatnam,AVAILABLE,2026-11-29
```

Replace fictional data with current store records. Filters use case-insensitive substring matching; synonyms or ambiguous requests can require rephrasing. The last verified date is displayed, not independently checked.

## Testing

Read `test.csv` and submit each message in chat. Compare the printed route and response with expected_intent and expected_behavior. An empty inventory should produce no-match, not fabricated stock. To test matching, add authorised or clearly fictional test records and include an OUT_OF_STOCK row to verify exclusion. Tests are manual, not automated semantic evaluation.

## Limitations

This standalone Day 6 exercise does not connect Google Sheets, PDF RAG, messaging, payments or persistent memory. FAQ facts are conservative example guidance, not an approved commercial policy. Replace them only with verified store policies. Model-based classification and extraction can be imperfect. Python syntax and CSV structure are checked; live Groq execution is not tested.
