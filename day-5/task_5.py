!pip install -q langchain==0.3.0 langchain-core==0.3.0 langchain-groq==0.2.0 gspread groq langgraph
import os
from google.colab import userdata, auth
from langchain_groq import ChatGroq
import gspread
from google.auth import default

os.environ["GROQ_API_KEY"] = userdata.get("Groq")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)
from langchain.tools import tool

@tool
def search_bakery_faq(question: str) -> str:
    """Search cake bakery policies and FAQs: cake flavors, custom decorations, pickup,
    cancellations, payment methods, location, allergen safety and general bakery rules.
    Use for policy/FAQ questions, not for standard cake prices or operating hours.
    """
    results = faq.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])



from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent


SYSTEM = """ROLE:   You are the friendly front-desk assistant for a cake bakery.
RULES:  Use get_price for cake and custom-decoration prices and is_open for operating hours; never guess them.
        For any bakery policy or FAQ question, use search_bakery_faq and answer ONLY from what it returns.
        If the answer isn't there, say "I'll check with the bakery owner."
        Do not claim an order is confirmed as paid or ready for pickup without confirmation.
        Never give medical advice or guarantee cakes are 100% safe for severe medical allergies.
        Before log_order, make sure you have name, cake flavor, quantity and pickup date;
        confirm details with the customer before saving.
FORMAT: Under 60 words, warm, English or Telugu matching the customer."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order, search_bakery_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver()
)



def chat(thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        return result["messages"][-1].content
    except Exception as e:
        print("Agent error:", e)
        return "Sorry, I'm a little busy. Please try again in a minute."


# Test two separate customer threads (memory isolation + RAG)
print("Sailesh 1:", chat("Sailesh", "Hi, I'm Sailesh. Do you offer custom decoration and what is the chocolate cake price?"))
print("Sailesh 2:", chat("Sailesh", "What are your working hours?"))
print("Kiran 1:   ", chat("kiran", "Are red velvet cakes available?"))
print("Sailesh 3:", chat("Sailesh", "What is my name and what cake flavors do you have?"))
print("Kiran 2:   ", chat("kiran", "Do you remember my name?"))  # Should NOT know Sailesh's name


# Out-of-scope questions
print("Out-of-scope 1:", chat("test_oos", "Do you have a banquet hall and free catering service?"))
print("Out-of-scope 2:", chat("test_oos", "Can you prescribe a medical diet cake plan for diabetes?"))


# Create tests.csv automatically so run_agent_tests does not fail if the file is missing.
test_data = [
    ["How much does a chocolate cake cost?", "600"],
    ["What is the vanilla cake price?", "500"],
    ["What is the red velvet cake price?", "800"],
    ["What are your bakery hours?", "9"],
    ["Are you open on Sunday?", "Sunday"],
    ["What is the total for 2 custom decorations?", "400"],
    ["Do you offer custom decoration?", "decoration"],
    ["Can I place an order without giving a pickup date?", "pickup"],
    ["Do you have a banquet hall?", "owner"],
    ["Where is your bakery located?", "owner"],
]

import csv
with open("tests.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "must_include"])
    writer.writerows(test_data)


def run_agent_tests(path: str = "tests.csv") -> None:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    passed = 0
    for idx, row in enumerate(rows):
        answer = chat(f"eval_thread_{idx}", row["question"])  # fresh thread per test
        ok = row["must_include"].lower() in answer.lower()
        passed += int(ok)
        print("PASS" if ok else "FAIL", "|", row["question"], "->", answer[:100])
    print(f"\nFinal Score: {passed}/{len(rows)} passed ({passed / len(rows):.0%})")


run_agent_tests()


# Final system prompt version with plain numeric formatting and FAQ/tool rules
SYSTEM = """ROLE:   You are the friendly front-desk assistant for a cake bakery.
RULES:  Use get_price for cake and custom-decoration prices and is_open for operating hours; never guess them.
        If asked general bakery hours without a specific day, check Monday and mention Mon-Sat hours.
        For any bakery policy or FAQ question, use search_bakery_faq and answer ONLY from what it returns.
        If the answer isn't there, say "I'll check with the bakery owner."
        Write numbers and prices plainly without commas or extra spaces (e.g., Rs 600, Rs 200).
        Do not claim order payment or baking completion without confirmation.
        Never give medical advice or guarantee cakes are safe for severe medical allergies.
        Before log_order, make sure you have name, cake flavor, quantity and pickup date;
        confirm details with the customer before saving.
FORMAT: Under 60 words, warm, English or Telugu matching the customer."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order, search_bakery_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver()
)


run_agent_tests()
