# Fresh Mart AI — Day 2

A supermarket information assistant built using Python, LangChain and Groq, based on the Day 2 AutoMate AI learning task. It extends the Day 1 Fresh Mart assistant with few-shot prompting, structured extraction, Python tools and conversation memory.

## Features and learning objectives

| Concept | Implementation |
| --- | --- |
| System prompting | English-only supermarket assistant with factuality rules |
| Few-shot prompting | Classifies requests into recommendation, price, availability, delivery or other |
| JSON extraction | Extracts intent, product name, category, quantity, budget in INR and missing information |
| Dictionary lookup | Provides category descriptions with fallback values |
| Functions and docstrings | Calculates totals from supplied prices and quantities |
| Decorators | `@log_call` logs function calls and preserves return values |
| LangChain tools | `@tool` exposes a product category guide |
| Conversation memory | Stores the last eight user/assistant exchanges |
| Exception handling | Provides user-friendly errors |
| Interactive chatbot | Supports ordinary questions, reset and exit commands |

## Files

- `task.py`: Complete Day 2 source code.
- `README.md`: Setup instructions and project documentation.

## Run on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and create a notebook.
2. Install dependencies in a code cell:

   ```python
   %pip install -U langchain langchain-groq
   ```

3. Obtain your own API key from [Groq Console](https://console.groq.com/keys).
4. Open the Secrets panel (key icon) in Colab. Add a secret named `GROQ_API_KEY`, paste your key into its value, and enable notebook access. Do not put your key in the source code or commit it to GitHub.
5. Upload `task.py` using the Files panel.
6. Run the following in a new cell:

   ```python
   %run /content/task.py
   ```

The program runs sample demonstrations and then starts the interactive chatbot. Type `reset` to clear conversation history or `exit`, `quit`, or `bye` to stop.

## Example inputs

- Suggest groceries for a family breakfast.
- What is the price of 1 kg of rice?
- Do you have fresh tomatoes today?
- Can you deliver groceries to my home?
- I have ₹500 for weekly groceries. (Follow up: Can you suggest a shopping list within that budget?)

## Example JSON structure

For “I need 2 kg of rice and have a budget of ₹200,” an illustrative extraction is:

```json
{
  "intent": "availability",
  "product_name": "rice",
  "category": "groceries",
  "quantity": "2 kg",
  "budget_inr": 200,
  "missing_information": []
}
```

Actual intent labels and missing fields depend on the model's interpretation.

## Model and limitations

- Model: `openai/gpt-oss-120b` through Groq, temperature 0, matching the reference task.
- Fresh Mart is fictional. No live inventory, prices, discounts, delivery or checkout integration is provided.
- Classification, JSON extraction and the LangChain tool are demonstrated separately; they are not automatically routed through the conversational chain.
- Memory exists only in the current process and is cleared when the process restarts. The last eight completed exchanges are retained locally.
- API calls require a working key, internet access, model availability and sufficient API quota.
- Python syntax is checked; live API calls have not been tested.
