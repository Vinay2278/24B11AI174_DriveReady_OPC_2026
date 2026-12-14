# Day 6 – Cake Bakery Management AI Agent: Intent Classification & LangGraph Workflow

## Overview
Day 6 builds on the Cake Bakery Management AI Agent by organizing its behavior into a workflow using LangGraph. The agent classifies the customer's message and routes it to the appropriate handler: cake-order requests, bakery FAQ questions, or other/general messages.

## Objectives
- Define a shared state for the workflow.
- Classify user messages into intents.
- Create separate handlers for cake order requests, FAQ questions, and general messages.
- Route requests through a LangGraph state graph.
- Visualize the workflow and test normal and tricky user messages.

## Technologies Used
- Python
- LangChain
- LangGraph
- Groq LLM
- Pydantic structured output
- ChromaDB FAQ retrieval (from the previous task)
- Google Colab

## Workflow
1. **User Input** – receives a message from the customer.
2. **Intent Classification** – classifies the message as `order`, `faq`, or `other`.
3. **Routing** – sends the message to the corresponding node.
4. **Order Handler** – responds to cake order placement and custom decoration requests, using available tools where needed.
5. **FAQ Handler** – retrieves bakery FAQ information and answers questions about cake prices, hours, flavors, and policies.
6. **Other Handler** – handles greetings and requests outside the supported bakery-agent tasks.
7. **Output** – returns the response to the customer.

## Intent Categories
- **order:** placing a cake order, pre-ordering cakes, custom cake decoration orders, or order-related actions.
- **faq:** questions about bakery hours, cake prices, flavors, custom decoration rates, payment methods, or bakery policies.
- **other:** greetings or requests that do not fit the supported categories.

## Main Components
### BakeryState
A typed state structure stores the customer's message, detected intent, and reply as the workflow moves through nodes.

### Intent Schema
A Pydantic model defines the allowed intent values and helps the classifier return structured information.

### Classifier
The classifier uses the LLM with structured output to determine the user's intent.

### Agent Nodes
Separate nodes handle FAQ questions, cake order requests, and other messages. The FAQ handler uses FAQ retrieval and bakery information tools. The order handler uses the cake-order tools available in the notebook.

### Conditional Routing
LangGraph conditional edges route the state based on the classified intent.

### Graph Visualization
The notebook renders the workflow graph so the routing structure can be inspected visually.

## Example Inputs
- What is the chocolate cake price?
- I'm Sailesh. Order 2 chocolate cakes for pickup on 30 November. I want custom decoration.
- Good morning!
- How much does the red velvet cake cost?
- Can I order 2 chocolate cakes for pickup tomorrow?
- Chocolate cake ki entha cost avutundi and Sunday open untunda?

## How to Run
1. Open the Day 6 notebook in Google Colab.
2. Run the installation and import cells.
3. Add your Groq API key to Colab Secrets under the name `Groq` and enable notebook access.
4. Run the LLM setup and bakery configuration cells.
5. Run the classifier, handler, and graph-building cells in sequence.
6. Display the graph visualization.
7. Run the normal and tricky test messages and inspect the responses.

> Never share your API key or commit it to the repository.


## Notes
This is a learning/demo agent using sample cake bakery information. It does not confirm real payments, order preparation, or actual custom decoration availability unless connected to and verified by a real bakery system. The code has not been independently executed in this environment, so runtime success and test results are not guaranteed.
