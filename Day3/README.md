# Fresh Mart AI — Day 3: Basic Agent

A Drive Ready OPC Day 3 learning project adapted from AutoMate AI for a fictional supermarket. Fresh Mart helps staff understand grocery enquiries, draft customer responses and plan inventory workflows. It has no live inventory, billing or delivery integration.

## Files

- `task.py` — provider configuration, system prompt, basic LangChain agent, conversation memory, CSV evaluation and interactive chatbot.
- `test.csv` — ten independent supermarket test cases with expected keyword groups.
- `README.md` — setup and project documentation.

## Run in Google Colab

1. Open a new notebook at https://colab.research.google.com/.
2. Install dependencies in a code cell:

   ```python
   %pip install -U langchain langchain-google-genai langchain-openai langchain-groq pandas
   ```
3. Add your chosen provider API key in Colab Secrets (key icon). Enable notebook access. Never paste your key into the source code.

   | Provider | Secret | Model default |
   | --- | --- | --- |
   | Google (default) | GOOGLE_API_KEY | gemini-2.5-flash |
   | OpenAI | OPENAI_API_KEY | gpt-4.1-mini |
   | Groq | GROQ_API_KEY | openai/gpt-oss-120b |

   Edit `MODEL_PROVIDER` in `task.py` to choose a provider. Model IDs are configurable examples; check that your account supports the selected model. Groq is available for continuity with Day 2.
4. Upload `task.py` and `test.csv` to the Colab Files panel under `/content`.
5. Run:

   ```python
   %run /content/task.py
   ```

   The script demonstrates the agent, tests its memory, runs ten CSV cases, and starts an interactive chat. If the CSV is missing, it prompts for upload. API calls require quota and may incur charges.
6. Enter `reset` to clear memory or `exit`, `quit`, or `bye` to stop chatting.

## Day 3 concepts

- `create_agent(model=model, tools=[], system_prompt=...)`: basic agent without external tools.
- System prompting: role, goal, limitations, rules and English-only format.
- Conversation history: stores the most recent eight question/answer turns in memory; demo history is cleared before interactive use.
- Pandas: loads CSV cases and displays evaluation results.
- Exception handling: reports errors without printing API credentials.

## CSV evaluation

Each row has `question` and `expected_groups`. A semicolon separates required keyword groups; a pipe separates alternatives within a group. For example, `stock|inventory;verify|check` requires one stock-related word and one verification-related word. Matching is case-insensitive. Each test is run without conversation history.

- PASS: every keyword group matched.
- REVIEW: one or more groups did not match; inspect the answer manually.
- ERROR: the agent call failed.

Keyword checks are approximate, not proof of factual accuracy, safety, or instruction compliance. A valid paraphrase may be flagged REVIEW, and an incorrect response may pass. No pass rate is guaranteed.

## Example questions

- What groceries should I buy for breakfast within ₹500?
- Can you confirm whether fresh tomatoes are available?
- Draft a reply about grocery delivery.
- Can you update the inventory Google Sheet?

## Limitations

The agent does not access live prices, inventory, customer records, orders, payment systems or Google Sheets. It cannot send messages or change records. Staff must verify store-specific facts. Model access and live API execution need to be checked with your own key.
