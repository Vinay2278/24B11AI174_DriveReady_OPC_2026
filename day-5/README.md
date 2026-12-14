# Day 5 – Cake Bakery Management AI Agent: FAQ, RAG, Memory & Testing

## Overview
Day 5 extends the Cake Bakery Management AI Agent with a bakery FAQ knowledge base, retrieval-augmented generation (RAG), conversation memory, and a simple test suite. The agent can answer questions about cake flavors, prices, opening hours, custom decorations, pickup policies, and common ordering policies using stored FAQ information.

## Objectives
- Store cake bakery FAQ information in a vector database.
- Retrieve relevant FAQ entries for a customer's question.
- Use the retrieved information to help the LLM answer questions.
- Maintain conversation context using thread-based memory.
- Check memory isolation between separate conversation threads.
- Run test cases to evaluate agent responses.

## Technologies Used
- Python
- LangChain
- Groq LLM
- ChromaDB
- LangGraph checkpointer / `InMemorySaver`
- Google Colab

## Main Features
### 1. Cake Bakery FAQ Knowledge Base
A collection of sample bakery FAQs is created for topics such as cake flavors, prices, operating hours, custom decoration, eggless options, ordering, payments, pickup, cancellations, and general policies.

### 2. RAG with ChromaDB
FAQ documents are stored in a ChromaDB collection. When a user asks a question, the FAQ search tool retrieves relevant entries and provides them as context to the agent.

### 3. FAQ Search Tool
The `search_bakery_faq` tool searches the FAQ collection and returns relevant results for the agent to use when answering.

### 4. Conversation Memory
The agent uses a checkpointer and thread IDs to retain conversation context within a conversation. Separate thread IDs are used to test whether information from one customer conversation is kept separate from another.

### 5. Test Cases
The notebook runs test questions covering cake prices, opening hours, custom decoration fees, ordering, and questions that require the agent to avoid guessing unsupported bakery details.

## Example Questions
- What is the chocolate cake price?
- How much does the vanilla cake cost?
- Is the bakery open on Sunday?
- How much does custom decoration cost?
- What cake flavors are available?
- What did I tell you my name was?

## Sample Configuration
These values are examples used in the project and should be changed to match an actual cake bakery:
- Chocolate cake (1 kg): ₹600
- Vanilla cake (1 kg): ₹500
- Red velvet cake (1 kg): ₹800
- Custom decoration: ₹200 per cake
- Monday–Saturday: 9 AM–9 PM
- Sunday: Closed

## How to Run
1. Open the Day 5 notebook in Google Colab.
2. Run the installation and import cells.
3. Add your Groq API key to Colab Secrets under the name `Groq` and enable notebook access.
4. Run the setup cells to initialize the LLM and FAQ database.
5. Run the FAQ/RAG, memory, and test cells in order.
6. Review the printed answers and test results.

> Do not place API keys directly in the notebook or commit them to GitHub.


## Notes
The FAQ content and cake prices are sample data. The test output depends on the LLM response and has not been guaranteed to pass in every run.
