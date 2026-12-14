# Task 4: Tool-Using LangChain Agent, Pydantic Validation & Google Sheets Integration

## 1. What the Task Is & System Chosen
- **Goal:** Upgrade the conversational assistant into a LangChain Agent (`create_agent`) equipped with custom `@tool` functions, Pydantic input validation (`BaseModel` & `PydanticOutputParser`), Google Sheets persistence via `gspread`, execution trace inspection (`pretty_print()`), and tool-routing experiments.
- **Selected Business System:** **SweetCrumb Cake Bakery** cake menu, schedule, cake-order logging, and price-lookup assistant for an owner/front-desk workflow.
- **Environment & Setup:** Google Colab using `langchain`, `langchain-groq` (`ChatGroq`, `openai/gpt-oss-20b`, `temperature=0.2`), `pydantic`, `gspread`, the existing Groq secret in Colab Secrets, and Google Colab OAuth.

## 2. Core Implementation & Outputs (Cells 1–4)
1. **Setup & Google Sheet Initialization (`Cell 1`):** Installs dependencies, initializes `ChatGroq`, authenticates Google, and creates the **`SweetCrumb Cake Orders`** sheet with columns `name`, `cake`, `quantity`, `pickup_date`, `needs_decoration`, `total`.
2. **Pydantic Model & Custom Tools (`Cell 2`):** Defines `CakeOrder` schema with allowed flavors (`chocolate`, `vanilla`, `red velvet`), positive quantity, pickup date, and custom-decoration flag. Includes tools:
   - `get_price(cake, quantity)`: calculates cake/decoration prices or reports unlisted items.
   - `is_open(day)`: bakery hours (9 AM–9 PM Mon–Sat; Sunday closed).
   - `log_order(...)`: validates details, calculates total, and appends confirmed cake order rows to Google Sheets.
3. **Stateful Agent Execution (`Cell 3`):** Creates `agent = create_agent(model=llm, tools=[get_price, is_open, log_order], system_prompt=SYSTEM)` with message history retention.
4. **Trace Inspection & Edge-Case Testing (`Cell 4`):** Inspects `HumanMessage` -> `AIMessage` tool calls -> `ToolMessage` -> final answer and tests missing pickup dates, unknown cake flavors, and zero quantities.

## 3. Hands-On Work & Observations
1. **Custom `@tool` Functions:** Implements typed, documented tools for price lookup, bakery opening hours, and order logging.
2. **Structured Extraction (`PydanticOutputParser`):** Tests extracting cake order details from natural-language messages into validated `CakeOrder` objects.
3. **Google Sheets Persistence:** Logs orders only after required customer details are provided and validated.
4. **Tool Docstring Sensitivity:** Includes a temporary poorly-described tool example to demonstrate how metadata affects tool selection; the normal agent is restored afterward.
5. **Execution Trace Count (`pretty_print()`):** Counts model/tool message steps for a sample query.
6. **Owner-Assistant Use Cases:** This starter handles cake orders, prices, opening hours, and custom decoration requests. More bakery-owner operational capabilities (inventory tracking, order reminders, payment follow-up) can be added as separate tools when real data sources are available.

## 4. How to Run
1. Use your existing Groq secret in Colab Secrets as `GROQ_API_KEY` and enable Notebook access.
2. Run Cell 1 and complete Google OAuth. On later runs, replace the sheet creation line with `gc.open("SweetCrumb Cake Orders")` if you want to use the existing sheet.
3. Run remaining cells in sequence and check the Google Sheet URL for logged rows.
