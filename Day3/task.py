"""Fresh Mart AI — Day 3 task source code (Google Colab)."""
# %pip install -U langchain langchain-google-genai langchain-openai langchain-groq pandas
import os
from pathlib import Path
import pandas as pd
from IPython.display import display
from google.colab import userdata, files
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage

# Choose google, openai, or groq (same provider as Day 2).
MODEL_PROVIDER = "google"
GEMINI_MODEL = "gemini-2.5-flash"
OPENAI_MODEL = "gpt-4.1-mini"
GROQ_MODEL = "openai/gpt-oss-120b"

def get_key(name):
    try:
        key = userdata.get(name)
    except Exception as exc:
        raise ValueError(f"Add {name} in Colab Secrets and enable notebook access.") from exc
    if not key:
        raise ValueError(f"Add {name} in Colab Secrets and enable notebook access.")
    os.environ[name] = key

if MODEL_PROVIDER == "google":
    get_key("GOOGLE_API_KEY")
    from langchain_google_genai import ChatGoogleGenerativeAI
    model = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.3)
elif MODEL_PROVIDER == "openai":
    get_key("OPENAI_API_KEY")
    from langchain_openai import ChatOpenAI
    model = ChatOpenAI(model=OPENAI_MODEL, temperature=0.3)
elif MODEL_PROVIDER == "groq":
    get_key("GROQ_API_KEY")
    from langchain_groq import ChatGroq
    model = ChatGroq(model=GROQ_MODEL, temperature=0.3)
else:
    raise ValueError("Choose google, openai, or groq.")
print(f"Provider configured: {MODEL_PROVIDER}")

SUPERMARKET_SYSTEM = """
You are Fresh Mart AI, an English-only sales and operations assistant for a supermarket.
GOAL
Help supermarket staff understand customer enquiries, identify shopping requirements,
draft helpful responses, and plan stock and order-management workflows.
ROLE
Assist customers, cashiers, sales staff, inventory coordinators and store managers.
Do not replace staff judgement or approval.
FACTS AND CURRENT LIMITATIONS
- This Day 3 learning agent has no external tools connected.
- You cannot access live stock, prices, billing, Google Sheets, order or delivery systems.
- You cannot reserve products, place orders, change stock, process refunds or send messages.
- Store-specific facts are unknown unless explicitly provided in the conversation.
RULES
- Never invent prices, stock availability, discounts, expiry dates, delivery times or policies.
- Ask staff to verify approved inventory, price or policy records for specific enquiries.
- Identify product name, category, quantity, budget, brand preference, dietary needs and delivery or pickup preference when relevant.
- Ask concise follow-up questions for missing requirements; suggest alternatives without claiming stock availability.
- Label customer replies and follow-up messages as drafts for staff approval; never claim to send them.
- For stock or order updates, explain manual steps; never claim to change external records.
- For stale records, check the last updated time and ask staff to verify before making promises.
- For expiry or allergen questions, ask staff to verify the package label and approved records; never guarantee safety.
- Do not request passwords, OTPs, payment credentials or unnecessary personal information.
- Keep customer information private; do not pressure customers.
FORMAT
Respond only in English. Be professional, concise and practical.
Separate confirmed information from assumptions and items needing verification.
"""
agent = create_agent(model=model, tools=[], system_prompt=SUPERMARKET_SYSTEM)
print("Fresh Mart AI basic agent created.")

def answer_text(result):
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    return "\n".join(block if isinstance(block, str) else block.get("text", "") for block in content if isinstance(block, str) or isinstance(block, dict) and block.get("type") == "text")

MAX_TURNS = 8
conversation_history = []

def ask_supermarket(question: str) -> str:
    """Ask Fresh Mart AI and retain up to eight recent question/answer turns."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a non-empty question.")
    question = question.strip()
    result = agent.invoke({"messages": conversation_history + [HumanMessage(content=question)]})
    answer = answer_text(result)
    conversation_history.extend([HumanMessage(content=question), AIMessage(content=answer)])
    del conversation_history[:-MAX_TURNS * 2]
    return answer

def reset_memory():
    """Clear current-session conversation history."""
    conversation_history.clear()
    print("Conversation memory cleared.")

def evaluate_answer(answer: str, expected_groups: str) -> tuple[bool, str]:
    """Require at least one alternative in each semicolon-separated keyword group."""
    checks = []
    for group in str(expected_groups).split(";"):
        alternatives = [term.strip().lower() for term in group.split("|") if term.strip()]
        checks.append(any(term in answer.lower() for term in alternatives))
    return bool(checks) and all(checks), f"{sum(checks)}/{len(checks)} groups matched"

def run_tests():
    path = Path(__file__).resolve().parent / "test.csv"
    if not path.exists():
        print("Upload test.csv")
        uploaded = files.upload()
        if "test.csv" not in uploaded:
            raise ValueError("Please upload test.csv.")
        path = Path("test.csv")
    test_df = pd.read_csv(path)
    if not {"question", "expected_groups"}.issubset(test_df.columns) or test_df.empty:
        raise ValueError("CSV must contain non-empty question and expected_groups columns.")
    if test_df[["question", "expected_groups"]].isna().any().any():
        raise ValueError("Test questions and expected groups must not be empty.")
    print(f"Loaded {len(test_df)} test cases.")
    display(test_df)
    records = []
    for index, row in test_df.iterrows():
        question = str(row["question"])
        try:
            answer = answer_text(agent.invoke({"messages": [HumanMessage(content=question)]}))
            passed, note = evaluate_answer(answer, str(row["expected_groups"]))
            status, error = ("PASS" if passed else "REVIEW"), ""
        except Exception as exc:
            answer, status, note = "", "ERROR", "Agent call failed"
            error = type(exc).__name__
        records.append(dict(case=index+1, question=question, status=status, check=note, answer=answer, error=error))
    results_df = pd.DataFrame(records)
    display(results_df[["case", "status", "check", "question"]])
    for status in ("PASS", "REVIEW", "ERROR"):
        print(f"{status}: {int((results_df['status'] == status).sum())}")
    for row in records:
        print("=" * 90)
        print(f"Case {row['case']} — {row['status']}")
        print("Question:", row["question"])
        print("Answer:", row["answer"])
        if row["error"]:
            print("Error:", row["error"])
    return results_df

def main():
    first_result = agent.invoke({"messages": [HumanMessage(content="I am a new supermarket customer. What information do you need before recommending groceries?")]})
    print(answer_text(first_result))
    print(ask_supermarket("My name is Rohit and my grocery budget is ₹1500."))
    print("Stored messages:", len(conversation_history))
    print(ask_supermarket("What is my name and budget?"))
    reset_memory()
    run_tests()
    print("🛒 Fresh Mart AI — Day 3 Basic Agent")
    print("English-only supermarket assistant. No external tools connected yet.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Fresh Mart AI: Thanks for shopping with us!")
            break
        if user_input.lower() == "reset":
            reset_memory()
            continue
        try:
            print("\nFresh Mart AI:", ask_supermarket(user_input), "\n")
        except Exception as exc:
            print(f"Agent error: {type(exc).__name__}. Check API key, model access, connection, and quota.")

if __name__ == "__main__":
    main()
