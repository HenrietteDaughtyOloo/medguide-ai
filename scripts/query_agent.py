from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage
from retrieve_from_chroma import retrieve_chunks  # function to wrap your retrieval

query = "What are the side effects of ibuprofen?"

# Step 1: get relevant chunks
chunks = retrieve_chunks(query)  # returns top 3 chunks

# Step 2: prepare prompt for LLM
context_text = "\n\n".join([c['text'] for c in chunks])
prompt = f"You are a medical assistant. Answer the user's question using the following context:\n\n{context_text}\n\nQuestion: {query}"

# Step 3: call LLM
llm = ChatOpenAI(model_name="gpt-4", temperature=0)
response = llm([HumanMessage(content=prompt)])

print("Answer:\n", response.content)
