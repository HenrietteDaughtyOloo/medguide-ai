from google import genai
import os
from backend.app.services.retrieve_from_chroma import retrieve_chunks

# Use a valid model from your list
GEMINI_MODEL = "models/gemini-pro-latest"

def query_gemini(prompt_text):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    # Use generate_content for text generation
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt_text,
        # optional config:
        # config=genai.types.GenerateContentConfig(temperature=0, max_output_tokens=500)
    )

    return response.text

def main():
    query = input("Enter your medical question: ")
    chunks = retrieve_chunks(query)
    context_text = "\n\n".join([c['text'] for c in chunks])
    prompt = (
        f"You are a medical assistant. Answer the user's question using the following context:\n\n"
        f"{context_text}\n\nQuestion: {query}"
    )

    answer = query_gemini(prompt)

    print("Answer:\n", answer)

if __name__ == "__main__":
    main()
