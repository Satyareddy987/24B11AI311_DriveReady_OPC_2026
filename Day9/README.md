# Fresh Mart AI — Day 9

External integrations. Continuation of Day 6 CSV inventory and Groq/LangGraph routing.

## Setup
Run `pip install -r requirements.txt`. Set GROQ_API_KEY in the environment or Colab Secrets. Run `python task.py`. Add authorised inventory records to the header-only template. Use product name and quantity in selling units. Staff must approve before recording. No payment or stock reservation occurs.

Place approved text-based PDFs beside task.py for optional Day 5-style retrieval. Without PDFs, the Day 6 FAQ is used. Supervisor routes to inventory, FAQ, general or order agents; operations records approved orders. Checkpoints are in-memory, not durable or full conversational memory.

Set TELEGRAM_BOT_TOKEN and OWNER_ID (numeric Telegram user ID), then run `python bot.py`. Owner must start the bot first. Use /approve ORDER_ID or /decline ORDER_ID. Pending requests disappear on restart. For manual Sheets sync, create an Orders worksheet, share it with your service account, set GOOGLE_APPLICATION_CREDENTIALS and SHEET_ID, then run `python sheet_sync.py`. For optional Gmail confirmation, set GMAIL_ADDRESS and GMAIL_APP_PASSWORD and run `python email_service.py ORDER_ID RECIPIENT` using a consenting test recipient. These integrations are separate manual steps, not automatic.

## Testing and limitations
Use test.csv for manual tests. Inventory is empty by design. Use fictional test data or authorised records. Python syntax checked; live Groq, LangGraph execution, PDF retrieval and external APIs not tested. Single-process educational prototype; not a production checkout. Do not commit secrets or customer data.


## Corrected collaborative workflow
The supervisor repeatedly delegates sales extraction, inventory verification, billing, approval and operations. Each worker returns shared state and the next stage to the supervisor. The agent trace records completed stages. Non-order requests go to lookup, support or general agents. Day 9 reuses this engine for Telegram; Sheets and email are separate manual scripts.
