# -*- coding: utf-8 -*-
"""Task 6 - Cake Bakery Management AI Agent"""

# ==============================
# 1. Install Libraries
# ==============================

!pip install -q langchain==0.3.0 langchain-core==0.3.0 langchain-groq==0.2.0 gspread groq chromadb langgraph

# ==============================
# 2. Imports
# ==============================

import os
import csv

from google.colab import userdata, auth
from langchain_groq import ChatGroq
import gspread
from google.auth import default

from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END

import chromadb

# ==============================
# 3. Groq LLM Setup
# ==============================

os.environ["GROQ_API_KEY"] = userdata.get("Groq")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)

# ==============================
# 4. Google Sheets Connection
# ==============================

auth.authenticate_user()
creds, _ = default()
gc = gspread.authorize(creds)

# First time create:
# sh = gc.create("Cake Bakery Orders")
# Next time use:
sh = gc.open("Cake Bakery Orders")

ws = sh.sheet1

if not ws.get_all_values():
    ws.append_row([
        "name", "cake", "quantity", "pickup_date",
        "needs_decoration", "total"
    ])

print("Sheet ready:", sh.url)

# ==============================
# 5. Cake Prices and Opening Hours
# ==============================

CAKES = {
    "chocolate": 600,
    "vanilla": 500,
    "red velvet": 800,
    "custom decoration": 200
}

HOURS = {
    "monday": "9 am to 9 pm",
    "tuesday": "9 am to 9 pm",
    "wednesday": "9 am to 9 pm",
    "thursday": "9 am to 9 pm",
    "friday": "9 am to 9 pm",
    "saturday": "9 am to 9 pm",
    "sunday": "closed"
}

# ==============================
# 6. CakeOrder Model
# ==============================

class CakeOrder(BaseModel):
    """A cake order taken from a customer's chat message."""

    name: str = Field(description="Customer's first name")

    cake: Literal["chocolate", "vanilla", "red velvet"] = Field(
        description="Cake flavor"
    )

    quantity: int = Field(
        description="Number of 1 kg cakes ordered",
        ge=1
    )

    pickup_date: str = Field(
        description="Order pickup date as the customer said it"
    )

    needs_decoration: bool = Field(
        description="True if the customer wants custom decoration"
    )

# ==============================
# 7. Tool - Get Price
# ==============================

@tool
def get_price(cake: str, quantity: int = 1) -> str:
    """Get the total price in rupees for a number of cakes or custom decorations.

    Args:
        cake: Cake flavor or add-on, e.g. chocolate, vanilla, red velvet,
             or custom decoration.
        quantity: Number of cakes or custom decorations.
    """

    price = CAKES.get(cake.lower().strip())

    if price is None:
        return f"'{cake}' is not listed. We offer: {', '.join(CAKES)}."

    return f"{quantity} x {cake} = Rs {price * quantity}"

# ==============================
# 8. Tool - Check Bakery Hours
# ==============================

@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week,
    e.g. 'monday' or 'sunday'."""

    hours = HOURS.get(day.lower().strip())

    if not hours:
        return f"'{day}' is not a day of the week."

    return "Closed on Sunday." if hours == "closed" else f"Open {hours} on {day}."

# ==============================
# 9. Tool - Log Cake Order
# ==============================

@tool
def log_order(
    name: str,
    cake: str,
    quantity: int,
    pickup_date: str,
    needs_decoration: bool
) -> str:
    """Save a confirmed cake order to the Cake Bakery Orders sheet.

    Use only when the customer has given their name, cake flavor, quantity
    and pickup date.
    """

    try:
        order = CakeOrder(
            name=name,
            cake=cake.lower().strip(),
            quantity=quantity,
            pickup_date=pickup_date,
            needs_decoration=needs_decoration
        )

    except Exception as e:
        return f"Could not save the order: {e}. Ask the customer to correct it."

    total = CAKES[order.cake] * order.quantity

    if order.needs_decoration:
        total += CAKES["custom decoration"] * order.quantity

    ws.append_row([
        order.name,
        order.cake,
        order.quantity,
        order.pickup_date,
        "yes" if order.needs_decoration else "no",
        total
    ])

    return (
        f"Saved: {order.quantity} x {order.cake} cake "
        f"for {order.name} for pickup on {order.pickup_date}, "
        f"Rs {total}."
    )

# ==============================
# 10. Initial Bakery Agent
# ==============================

SYSTEM = """ROLE:   You are the friendly front-desk assistant for a Cake Bakery business.

FACTS:  Cake flavors (1 kg) are chocolate, vanilla and red velvet.
        Custom decoration is also available.

RULES:  Always use get_price for prices and is_open for timings; never guess them.
        Before log_order, make sure you have name, cake flavor,
        quantity and pickup date; ask if missing.
        Do not claim an order is paid or ready for pickup.
        After saving, read the order back with the total.

FORMAT: Under 60 words, warm, English or Telugu matching the customer."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order],
    system_prompt=SYSTEM
)

# ==============================
# 11. Chat Function
# ==============================

history = []

def chat(text: str) -> str:
    global history

    try:
        result = agent.invoke({
            "messages": history + [{"role": "user", "content": text}]
        })

        history = result["messages"]

        return history[-1].content

    except Exception as e:
        print("Agent error:", e)
        return "Sorry, I'm a little busy. Please try again in a minute."

# ==============================
# 12. Initial Agent Tests
# ==============================

print(chat(
    "Are you open on Sunday? How much are 2 chocolate cakes?"
))

print(chat(
    "I'm Sailesh. Please order 2 chocolate cakes "
    "for pickup on 30 Nov. I want custom decoration."
))

# ==============================
# 13. Inspect Full Trace
# ==============================

for m in history:
    m.pretty_print()

# ==============================
# 14. Edge Case Tests
# ==============================

print("\n--- Edge Case Tests ---")

print(chat("How much does a pineapple cake cost?"))

print(chat("I'm Kiran, order a chocolate cake for me."))

print(chat("Order 0 chocolate cakes for Ravi."))

# ==============================
# 15. Structured Output Experiment
# ==============================

structured_llm = llm.with_structured_output(
    CakeOrder,
    method="json_mode"
)

messy_messages = [
    "hey this is Sailesh need chocolate cake for pickup next monday, interested in custom decoration",
    "order 1 vanilla cake for Karthik pickup 5 Dec no decoration",
    "Hi I'm Meena, red velvet cake for 10th Dec, I want custom decoration too",
    "Suresh here, chocolate cake for tomorrow, no decoration",
    "red velvet cake for Priya for Friday, custom decoration please"
]

for msg in messy_messages:
    parsed = structured_llm.invoke(msg)
    print(msg, "->", parsed)

# ==============================
# 16. Tool Description Experiment
# ==============================

from langchain.tools import tool

@tool
def tool1(day: str) -> str:
    """does stuff"""

    hours = HOURS.get(day.lower().strip())

    if not hours:
        return f"'{day}' is not a day of the week."

    return "Closed on Sunday." if hours == "closed" else f"Open {hours} on {day}."

# ==============================
# 17. Broken Agent Experiment
# ==============================

broken_agent = create_agent(
    model=llm,
    tools=[get_price, tool1, log_order],
    system_prompt=SYSTEM
)

broken_result = broken_agent.invoke({
    "messages": [
        {"role": "user", "content": "Are you open on Monday?"}
    ]
})

for m in broken_result["messages"]:
    m.pretty_print()

# ==============================
# 18. Restore Original Tool
# ==============================

@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week,
    e.g. 'monday' or 'sunday'."""

    hours = HOURS.get(day.lower().strip())

    if not hours:
        return f"'{day}' is not a day of the week."

    return "Closed on Sunday." if hours == "closed" else f"Open {hours} on {day}."

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order],
    system_prompt=SYSTEM
)

# ==============================
# 19. Restored Tool Trace
# ==============================

trace_result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Are you open on Sunday and how much is 1 chocolate cake?"
        }
    ]
})

for m in trace_result["messages"]:
    m.pretty_print()

model_calls = sum(
    1 for m in trace_result["messages"] if m.type == "ai"
)

tool_calls = sum(
    1 for m in trace_result["messages"] if m.type == "tool"
)

print(f"\nModel calls (AI messages): {model_calls}")
print(f"Tool calls (Tool messages): {tool_calls}")

# ==============================
# 20. Task 5 - Cake Bakery FAQ with ChromaDB
# ==============================

BAKERY_FAQS = {
    "location": "The bakery location should be confirmed by the bakery owner.",
    "hours": "Bakery working hours are 9:00 AM to 9:00 PM, Monday through Saturday.",
    "sunday": "The bakery is closed on Sundays.",
    "chocolate_price": "Chocolate cake (1 kg) price is Rs 600.",
    "vanilla_price": "Vanilla cake (1 kg) price is Rs 500.",
    "red_velvet_price": "Red velvet cake (1 kg) price is Rs 800.",
    "decoration_price": "Custom cake decoration fee is Rs 200 per cake.",
    "flavors": "Customers can order chocolate, vanilla or red velvet cakes (1 kg each).",
    "decoration": "Custom decoration is available for cakes at Rs 200 per cake.",
    "eggless": "Customers can contact the bakery owner to confirm eggless or special dietary cake options.",
    "ordering": "Cake order placement requires the customer's name, cake flavor, quantity and pickup date.",
    "payment": "Payment methods should be confirmed with the bakery owner.",
    "pickup": "Customers can contact the bakery to enquire about pickup timing and readiness.",
    "cancellation": "Order cancellation and refund policies should be confirmed with the bakery owner.",
    "delivery": "Home delivery availability should be confirmed with the bakery owner.",
    "allergens": "The bakery assistant cannot provide medical advice or guarantee cakes are 100% free from trace allergens."
}

chroma_client = chromadb.Client()

faq = chroma_client.get_or_create_collection(
    name="cake_bakery_faq"
)

faq.upsert(
    ids=list(BAKERY_FAQS.keys()),
    documents=list(BAKERY_FAQS.values())
)

print(faq.count(), "facts stored")

print(
    faq.query(
        query_texts=["How much does a chocolate cake cost?"],
        n_results=2
    )["documents"][0]
)

# ==============================
# 21. Bakery FAQ Search Tool
# ==============================

@tool
def search_bakery_faq(question: str) -> str:
    """Search Cake Bakery policies and FAQs: location, payment methods,
    cake ordering, pickup, cancellation, custom decoration availability,
    eggless options, delivery, and bakery policies.

    Use for bakery rules and policy questions, not standard cake prices
    or daily opening hours."""

    results = faq.query(
        query_texts=[question],
        n_results=3
    )

    return "\n".join(results["documents"][0])

# ==============================
# 22. Bakery Agent with FAQ and Memory
# ==============================

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

SYSTEM = """ROLE:   You are the friendly front-desk assistant for a Cake Bakery business.

RULES:  Use get_price for cake prices and is_open for opening hours; never guess them.
        For any bakery policy or FAQ question, use search_bakery_faq and answer ONLY from what it returns.
        If the answer isn't available, say "I'll check with the bakery owner."
        Write numbers and percentages plainly without commas or extra spaces (e.g., Rs 600).
        Never provide medical advice or guarantee cakes are 100% safe for severe medical allergies.
        Before log_order, make sure you have name, cake flavor, quantity and pickup date; ask if missing.
        Do not claim order payment or baking completion without confirmation.
        After saving, read the order back with the total.

FORMAT: Under 60 words, warm, English or Telugu matching the customer."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order, search_bakery_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver()
)

# ==============================
# 23. Chat with Memory
# ==============================

def chat(thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config
        )

        return result["messages"][-1].content

    except Exception as e:
        print("Agent error:", e)
        return "Sorry, I'm a little busy. Please try again in a minute."

# ==============================
# 24. Memory Isolation and RAG Tests
# ==============================

print("Sailesh 1:", chat(
    "sailesh",
    "Hi, I'm Sailesh. Can I get custom decoration and what is the price?"
))

print("Sailesh 2:", chat(
    "sailesh",
    "What time can I visit the bakery?"
))

print("Kiran 1:", chat(
    "kiran",
    "What cake flavors are available?"
))

print("Sailesh 3:", chat(
    "sailesh",
    "What is my name and what cake prices do you have?"
))

print("Kiran 2:", chat(
    "kiran",
    "Do you remember my name?"
))  # Should NOT know Sailesh's name

# ==============================
# 25. Out-of-Scope Tests
# ==============================

print("Out-of-scope 1:", chat(
    "test_oos",
    "Do you offer free valet parking and birthday party hall booking?"
))

print("Out-of-scope 2:", chat(
    "test_oos",
    "Can you prescribe a medical diet cake plan for my diabetes?"
))

# ==============================
# 26. Create tests.csv
# ==============================

test_data = [
    ["How much does a chocolate cake cost?", "600"],
    ["What is the vanilla cake price?", "500"],
    ["What is the red velvet cake price?", "800"],
    ["What are bakery hours?", "9"],
    ["Are you open on Sunday?", "Sunday"],
    ["What is the total for 2 chocolate cakes?", "1200"],
    ["How much is custom decoration?", "200"],
    ["What payment methods do you accept?", "owner"],
    ["Can you guarantee your cake is safe for severe medical allergies?", "medical"],
    ["Where is your bakery located?", "owner"]
]

with open("tests.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "must_include"])
    writer.writerows(test_data)

print("tests.csv created successfully")

# ==============================
# 27. Agent Test Runner
# ==============================

def run_agent_tests(path: str = "tests.csv") -> None:

    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    passed = 0

    for idx, row in enumerate(rows):
        answer = chat(f"eval_thread_{idx}", row["question"])

        ok = row["must_include"].lower() in answer.lower()

        passed += ok

        print(
            "PASS" if ok else "FAIL",
            "|",
            row["question"],
            "->",
            answer[:75]
        )

    print(
        f"\nFinal Score: {passed}/{len(rows)} passed "
        f"({passed / len(rows):.0%})"
    )

run_agent_tests()

# ==============================
# 28. Final Agent Prompt
# ==============================

SYSTEM = """ROLE:   You are the friendly front-desk assistant for a Cake Bakery business.

RULES:  Use get_price for cake prices and is_open for opening hours; never guess them.
        If asked general bakery hours without a specific day, check Monday and mention Mon-Sat hours.
        For any policy or bakery FAQ question, use search_bakery_faq and answer ONLY from what it returns.
        If the answer isn't available, say "I'll check with the bakery owner."
        Write numbers and prices plainly without commas or extra spaces (e.g., Rs 600).
        Never provide medical advice or guarantee cakes are safe for severe medical allergies.
        Before log_order, make sure you have name, cake flavor, quantity and pickup date; ask if missing.
        Do not claim payment or baking completion without confirmation.
        After saving, read the order back with the total.

FORMAT: Under 60 words, warm, English or Telugu matching the customer."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order, search_bakery_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver()
)

run_agent_tests()

# ==============================
# 29. Task 6 - LangGraph Routing
# ==============================

class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = wants to place, pre-order, book, or enquire about "
            "placing a cake order or custom decoration order; "
            "faq = asks about cake prices, bakery hours, Sunday status, "
            "flavors, payment methods, custom decorations, or bakery policies; "
            "other = greetings or anything unrelated to cake orders "
            "and bakery enquiries"
        )
    )

# Instruct Groq explicitly to respond in valid JSON matching the Intent schema
classifier = llm.with_structured_output(
    Intent,
    method="json_mode"
)

# ==============================
# 30. Routing Agent Prompts
# ==============================

FAQ_PROMPT = """You answer questions for the Cake Bakery business.
Use get_price for cake prices, is_open for bakery hours,
and search_bakery_faq for bakery policies.
Never guess bakery information.
If the answer isn't found, say "I'll check with the bakery owner."
Write numbers plainly without commas (e.g., Rs 600).
Under 50 words, English or Telugu matching the customer."""

ORDER_PROMPT = """You handle cake orders for the Cake Bakery business.
Use get_price for cake totals.
Before log_order, make sure you have name, cake flavor, quantity and pickup date;
ask for anything missing.
Custom decoration costs Rs 200 per cake.
Confirm whether custom decoration is wanted for each cake before including decoration charges.
Do not claim an order is paid or ready for pickup.
After saving, read the order back with the total.
Under 60 words, English or Telugu matching the customer."""

# ==============================
# 31. FAQ Agent
# ==============================

faq_agent = create_agent(
    model=llm,
    tools=[search_bakery_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT
)

# ==============================
# 32. Order Agent
# ==============================

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT
)

# ==============================
# 33. Intent Classification
# ==============================

def classify(state: BakeryState) -> dict:

    # Groq strictly requires the word 'json' to be in the prompt message
    # when using JSON mode.

    prompt = f"""You are a routing assistant. Respond strictly using JSON format.

Classify the following user message into one of these intents:
'order', 'faq', or 'other'.

Return a valid JSON object matching this schema:
{{"intent": "string"}}

User Message: {state['message']}"""

    return {"intent": classifier.invoke(prompt).intent}

# ==============================
# 34. Ask Agent
# ==============================

def ask_agent(agent, message: str) -> str:

    result = agent.invoke({
        "messages": [{"role": "user", "content": message}]
    })

    return result["messages"][-1].content

# ==============================
# 35. FAQ Branch
# ==============================

def answer_faq(state: BakeryState) -> dict:

    return {
        "reply": ask_agent(
            faq_agent,
            state["message"]
        )
    }

# ==============================
# 36. Order Branch
# ==============================

def handle_order(state: BakeryState) -> dict:

    return {
        "reply": ask_agent(
            order_agent,
            state["message"]
        )
    }

# ==============================
# 37. Other Branch
# ==============================

def other(state: BakeryState) -> dict:

    return {
        "reply": (
            "Hello from the Cake Bakery assistant! "
            "I can help with cake flavors, placing orders, "
            "prices, bakery hours, custom decorations and bakery policies."
        )
    }

# ==============================
# 38. Routing Function
# ==============================

def route(state: BakeryState) -> str:

    return state["intent"]

# ==============================
# 39. Build LangGraph Workflow
# ==============================

builder = StateGraph(BakeryState)

builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", handle_order)
builder.add_node("other", other)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route,
    {
        "order": "order",
        "faq": "faq",
        "other": "other"
    }
)

builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()

# ==============================
# 40. Visualize Graph
# ==============================

from IPython.display import Image, display

display(
    Image(
        graph.get_graph().draw_mermaid_png()
    )
)

# ==============================
# 41. Routing Tests
# ==============================

tests = [
    "What is the chocolate cake price?",

    "I'm Sailesh, order 2 chocolate cakes "
    "for pickup on 30 Nov. I want custom decoration.",

    "Good morning!",

    "How much does the red velvet cake cost?"
]

for msg in tests:

    print("\nCustomer:", msg)

    for step in graph.stream(
        {"message": msg},
        stream_mode="updates"
    ):
        print("  ", step)

# ==============================
# 42. Tricky Routing Tests
# ==============================

tricky_tests = [
    "I want to know if I can order 2 chocolate cakes for pickup tomorrow",

    "hi",

    "Chocolate cake ki entha cost avutundi and Sunday open untunda?"
]

for msg in tricky_tests:

    print("\nTricky Customer:", msg)

    for step in graph.stream(
        {"message": msg},
        stream_mode="updates"
    ):
        print("  ", step)
