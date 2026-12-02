# Task 3: LangChain Assistant, Evaluation Suite & Agent Preview

## 1. What the Task Is & System Chosen
- **Goal:** Build a stateful conversational assistant in LangChain (`ChatPromptTemplate`, `MessagesPlaceholder`, `StrOutputParser`) using Groq (`openai/gpt-oss-20b`), test it against a custom CSV benchmark, run prompt and temperature experiments, and preview a LangChain agent (`create_agent`).
- **Selected Business System:** **SweetCrumb Cake Bakery** cake menu, schedule, and owner-help assistant.
- **Environment:** Google Colab (Python 3) with the existing Groq secret loaded from Colab Secrets.


## 2. Core Implementation & Outputs (Cells 1–4)
1. **Setup (`Cell 1`):** Installed `langchain` and `langchain-groq`, configured the Groq secret, and initialized `ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)`.
2. **Conversational Chain with Memory (`Cell 2`):** Built the LCEL pipeline `prompt | llm | StrOutputParser()` using `MessagesPlaceholder("history")` and `ask(question)`.
   - The assistant is instructed to retain the customer's name and conversational context and answer using the bakery's known policies, prices, and opening hours.
3. **Automated Test Runner (`Cell 3`):** Implemented `run_tests("tests.csv")` to check whether each model reply contains the expected `must_include` keyword.
4. **LangChain Agent Sneak Peek (`Cell 4`):** Initialized `create_agent(model=llm, tools=[], system_prompt=SYSTEM)` and verified the empty-tool agent preview.


## 3. Hands-On Work & Test Design
1. **Custom Business Adaptation:** Rewrote `SYSTEM` for SweetCrumb Cake Bakery with cake prices (chocolate Rs 600, vanilla Rs 500, red velvet Rs 800, custom decoration Rs 200), hours, rules, and a fallback response.
2. **10-Question Test Suite:** Embedded tests cover cake prices, hours, Sunday closure, custom ordering rules, multi-decoration arithmetic, unknown flavors, medical/allergy guarantees, and Telugu queries.
3. **Prompt Refinement:** The prompt explicitly instructs the model to state exact prices and timings from facts; this helps reduce omissions.
4. **Temperature Experiment:** Higher temperature can cause varied wording and may reduce exact-keyword test passes across runs.
5. **Architecture Classification:**
   - Cake price multiplication: **Plain code** (deterministic arithmetic).
   - One question about bakery hours or cake prices: **One LLM call**.
   - Checking bakery inventory, confirming custom decoration availability, logging a cake order, and notifying a customer: **Agent workflow** when connected to the required tools.

## 4. How to Run
1. Add the existing Groq secret in Colab Secrets as `Groq` and enable Notebook access.
2. Run the Task 3 script/notebook cells in order. If using the CSV test runner, create `tests.csv` before running `run_tests()`.
