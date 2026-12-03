# Fresh Mart AI — Day 7

Human-in-the-loop approval. Continuation of Day 6 CSV inventory and Groq/LangGraph routing.

## Setup
Run `pip install -r requirements.txt`. Set GROQ_API_KEY in the environment or Colab Secrets. Run `python task.py`. Add authorised inventory records to the header-only template. Use product name and quantity in selling units. Staff must approve before recording. No payment or stock reservation occurs.

## Testing and limitations
Use test.csv for manual tests. Inventory is empty by design. Use fictional test data or authorised records. Python syntax checked; live Groq, LangGraph execution, PDF retrieval and external APIs not tested. Single-process educational prototype; not a production checkout. Do not commit secrets or customer data.


## Corrected workflow
Day 7 adds checkpointed interruption and resumption; only approved orders are recorded. Stock is not reserved.
