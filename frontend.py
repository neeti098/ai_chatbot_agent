from dotenv import load_dotenv
load_dotenv()


#Step1: Setup UI with streamlit (model provider, model, system prompt, web_search, query)
import streamlit as st

st.set_page_config(page_title="LangGraph Agent UI", layout="centered")
st.title("AI Chatbot Agents")
st.write("Create and Interact with the AI Agents!")

system_prompt=st.text_area("Define your AI Agent: ", height=70, placeholder="Type your system prompt here...")

MODEL_NAMES_GROQ = ["mixtral-8x7b-32768", "llama-3.1-70b-versatile"]
MODEL_NAMES_OPENAI = ["gpt-4o-mini"]
MODEL_NAMES_OLLAMA = ["llama3.2:3b", "phi3:mini", "mistral:7b"]

provider=st.radio("Select Provider:", ("Groq", "OpenAI", "Ollama"))

if provider == "Groq":
    selected_model = st.selectbox("Select Groq Model:", MODEL_NAMES_GROQ)
elif provider == "OpenAI":
    selected_model = st.selectbox("Select OpenAI Model:", MODEL_NAMES_OPENAI)
elif provider == "Ollama":
    selected_model = st.selectbox("Select Ollama Model:", MODEL_NAMES_OLLAMA)

allow_web_search=st.checkbox("Allow Web Search")

user_query=st.text_area("Enter your query: ", height=150, placeholder="Ask Anything!")

API_URL="http://127.0.0.1:9999/chat"

if st.button("Ask Agent!"):
    if user_query.strip():
        #Step2: Connect with backend via URL
        import requests

        payload={
            "model_name": selected_model,
            "model_provider": provider,
            "system_prompt": system_prompt,
            "messages": [user_query],
            "allow_search": allow_web_search
        }

        response=requests.post(API_URL, json=payload)
        try:
            response_data = response.json()
        except Exception:
            st.error(f"Backend returned non-JSON response (status {response.status_code}).")
            st.text(response.text)
        else:
            if response.status_code != 200:
                st.error(response_data.get("error", f"Request failed with status {response.status_code}"))
            else:
                st.subheader("Agent Response")
                if isinstance(response_data, dict) and "answer" in response_data:
                    st.markdown(f"**Final Response:** {response_data['answer']}")
                elif isinstance(response_data, dict) and "error" in response_data:
                    st.error(response_data["error"])
                else:
                    st.markdown(f"**Final Response:** {response_data}")