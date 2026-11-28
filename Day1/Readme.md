Fresh Mart Supermarket – AI Assistant
Objective
Build a simple supermarket customer-service assistant using LangChain and Groq,
following the Day 1 Sweet Crumbs Home Bakery reference notebook.
Features
- Answers supermarket-related customer questions using a system prompt.
- Provides polite, concise responses in under 60 words (prompt instruction).
- Avoids inventing prices, discounts, stock availability or delivery promises.
- Demonstrates prompt-injection detection using Groq Prompt Guard.
- Supports interactive customer questions.
Technologies
- Python
- LangChain Groq (langchain-groq)
- Groq Python SDK (groq)
- Google Colab
- Models: openai/gpt-oss-120b and meta-llama/llama-prompt-guard-2-22m
Run in Google Colab
1. Create a notebook at https://colab.research.google.com/.
2. Install dependencies in a code cell:
   !pip install -q langchain-groq groq
3. Obtain your Groq API key from https://console.groq.com/keys.
4. Open the Secrets (key icon) tab in Colab. Add a secret named
   GROQ_API_KEY, paste your key as its value and enable notebook access.
   Alternatively, the script prompts privately for the key if no secret is available.
   Never publish your API key.
5. Upload task.py using Colab's Files sidebar.
6. Run the following in a new cell:
   %run /content/task.py
7. Enter customer questions when prompted. Type exit to stop.
Example questions
- Do you sell fresh vegetables?
- Do you have milk and bread?
- What is the price of one kilogram of rice?
- Are there any discounts today?
- Can you deliver my groceries tomorrow?
Example expected response
Customer: Do you sell fresh vegetables?

Assistant: Yes! Fresh Mart Supermarket sells fruits and vegetables.
Availability may vary, so please check with the store for specific items.

Actual model output may vary.
How it works
1. Load the API key securely.
2. Initialize ChatGroq with temperature 0.
3. Define supermarket facts, response rules and format in the system prompt.
4. Send the system prompt and customer question using llm.invoke().
5. Display the response.
6. Run a separate Prompt Guard demonstration.
Limitations
Fresh Mart is a fictional supermarket. There is no real inventory, price,
billing or delivery database. Prompt Guard is a standalone demonstration,
not an enforced filter on customer questions. Prompt instructions do not
guarantee compliance. Model availability depends on Groq API access; the
model IDs are retained from the reference notebook. The script has been
syntax-checked but live API calls have not been tested.
Files
- task.py — supermarket AI assistant.
- README.md — setup and usage instructions.
