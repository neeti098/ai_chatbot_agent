from dotenv import load_dotenv
load_dotenv()

#Step1: Setup API Keys for Groq, OpenAI and Tavily
import os

GROQ_API_KEY=os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY=os.environ.get("TAVILY_API_KEY")
OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY")

#Step2: Setup LLM & Tools
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
import logging

#Step3: Setup AI Agent with Search tool functionality
from langgraph.prebuilt import create_react_agent
from langchain_core.messages.ai import AIMessage
from langchain_core.messages import HumanMessage, SystemMessage

system_prompt="Act as an AI chatbot who is smart and friendly"

def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    # Initialize logger once
    logging.basicConfig(level=logging.INFO)

    # Lazily instantiate the LLM only when needed to avoid import-time key checks
    try:
        if provider=="Groq":
            llm=ChatGroq(model=llm_id)
        elif provider=="OpenAI":
            llm=ChatOpenAI(model=llm_id)
        elif provider=="Ollama":
            # Assumes Ollama is running locally (http://localhost:11434)
            llm=ChatOllama(model=llm_id)
        else:
            return "Error: Invalid provider. Choose 'Groq', 'OpenAI', or 'Ollama'."
    except Exception as e:
        logging.exception("Failed to initialize LLM")
        return f"LLM initialization failed: {str(e)}"

    # Only include Tavily tool if explicitly allowed and API key is present
    tavily_key = os.environ.get("TAVILY_API_KEY")
    tools = [TavilySearchResults(max_results=2)] if allow_search and tavily_key else []

    try:
        agent = create_react_agent(
            model=llm,
            tools=tools,
        )
    except Exception as e:
        logging.exception("Failed to create agent")
        return f"Agent creation failed: {str(e)}"

    # LangGraph expects a list of BaseMessage; prepend SystemMessage for system prompt
    if isinstance(query, str):
        user_messages = [HumanMessage(content=query)]
    else:
        user_messages = [HumanMessage(content=q) for q in query if isinstance(q, str) and q.strip()]
    messages_state = [SystemMessage(content=system_prompt)] + user_messages if system_prompt else user_messages

    try:
        response = agent.invoke({"messages": messages_state})
    except Exception as e:
        logging.exception("Agent invocation failed")
        return f"Agent invocation failed: {str(e)}"

    # Extract final AI response from agent state
    messages = response.get("messages", []) if isinstance(response, dict) else []
    ai_messages = []
    for message in messages:
        try:
            if isinstance(message, AIMessage):
                ai_messages.append(getattr(message, "content", ""))
        except Exception:
            # Be tolerant to unexpected message shapes
            continue
    if not ai_messages:
        # Fallback: return last message content if available
        if messages:
            return getattr(messages[-1], "content", "No response produced.")
        return "No response produced."
    return ai_messages[-1]










 

