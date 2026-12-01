
"""
app.py
------
Streamlit chat interface for the Himachal Pradesh Travel RAG assistant.

Local documents are checked first; falls back to live Tavily web search
when local docs don't cover the question.
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_chain import ask

load_dotenv()


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="HimSafar",
    page_icon="🏔️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>

    /* Full-screen mountain background */

    .stApp {
        background-image:
            linear-gradient(
                rgba(20, 40, 60, 0.35),
                rgba(20, 40, 60, 0.45)
            ),
            url("https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=1600&q=80");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }


    /* Centered content width */

    .stAppViewContainer .main .block-container {
        max-width: 760px !important;
        width: calc(100% - 2rem) !important;
        padding-top: 5rem !important;
        padding-bottom: 5rem !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }


    /* Main heading */

    h1 {
        color: #FFFFFF !important;
        font-weight: 800;
        text-shadow: 0 2px 14px rgba(0,0,0,0.5);
    }


    /* Caption */

    .stCaption, p {
        color: #F0F4F8 !important;
        text-shadow: 0 1px 6px rgba(0,0,0,0.4);
    }


    /* Chat messages */

    .stChatMessage {
        background-color: rgba(255, 255, 255, 0.92) !important;
        color: #1a1a1a !important;
        border-radius: 16px;
        padding: 8px 12px;
        border: 1px solid rgba(255,255,255,0.5);
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }

    .stChatMessage p,
    .stChatMessage li,
    .stChatMessage strong,
    .stChatMessage span,
    .stChatMessage div {
        color: #1a1a1a !important;
        text-shadow: none !important;
    }


    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.95);
    }

    [data-testid="stSidebar"] * {
        color: #1a1a1a !important;
    }


    /* Chat input */

    [data-testid="stChatInput"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
        width: 100% !important;
    }

    [data-testid="stChatInputTextArea"] {
        background-color: #FFFFFF !important;
        color: #1a1a1a !important;
        -webkit-text-fill-color: #1a1a1a !important;
        caret-color: #1a1a1a !important;
        border-radius: 14px !important;
        border: 2px solid #F4A950 !important;
        padding: 12px 16px !important;
        min-height: 48px !important;
        font-size: 16px !important;
        box-sizing: border-box !important;
    }

    [data-testid="stChatInputTextArea"]::placeholder {
        color: #6b6b6b !important;
        -webkit-text-fill-color: #6b6b6b !important;
    }


    /* Orange submit button */

    .stButton button,
    [data-testid="stChatInputSubmitButton"] {
        background-color: #F4A950 !important;
        color: white !important;
    }


    /* Bottom area */

    [data-testid="stBottom"] {
        background: linear-gradient(
            180deg,
            rgba(20,40,60,0) 0%,
            rgba(10,20,30,0.92) 80%
        ) !important;
    }

    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: transparent !important;
    }


    /* Transparent Streamlit header */

    [data-testid="stHeader"] {
        background: transparent !important;
    }

</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# HIMSAFAR HEADER
# -----------------------------------------

st.html("""
<div style="
    display:flex;
    align-items:center;
    justify-content:flex-start;
    gap:14px;
    margin-bottom:6px;
">

    <svg width="52" height="52" viewBox="0 0 24 24" fill="none">
        <path d="M3 20L9 8L12 13L15 9L21 20H3Z"
              fill="#7FD6C6"
              stroke="#FFFFFF"
              stroke-width="0.5"/>

        <path d="M9 8L11 11.5L12 10L9 8Z"
              fill="#FFFFFF"
              opacity="0.9"/>
    </svg>

    <h1 style="margin:0;">🏔️ HimSafar</h1>

</div>
""")


st.caption(
    "Your AI companion for the Land of the Gods — permits, trekking rules, "
    "road conditions, and travel planning across Himachal Pradesh, "
    "grounded in real sources."
)


# -----------------------------------------
# API KEY MANAGEMENT
# -----------------------------------------

def get_secret(key_name):
    """Safely read a key from Streamlit secrets."""

    try:
        return st.secrets.get(key_name, "")
    except Exception:
        return ""


groq_key = (
    os.environ.get("GROQ_API_KEY")
    or get_secret("GROQ_API_KEY")
    or st.sidebar.text_input(
        "Groq API Key",
        type="password",
        help="Get a free key at console.groq.com"
    )
)


tavily_key = (
    os.environ.get("TAVILY_API_KEY")
    or get_secret("TAVILY_API_KEY")
    or st.sidebar.text_input(
        "Tavily API Key (Optional)",
        type="password",
        help="Get a free key at tavily.com"
    )
)


st.sidebar.markdown("---")
st.sidebar.caption("HimSafar AI Travel Assistant")


# -----------------------------------------
# CHAT HISTORY
# -----------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -----------------------------------------
# CHAT INPUT
# -----------------------------------------

question = st.chat_input(
    "e.g. Do I need a permit to cross Rohtang Pass to Spiti?"
)


if question:

    if not groq_key:

        st.warning(
            "Please enter your Groq API key in the sidebar first."
        )

    else:

        # Save user message

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)


        # -----------------------------------------
        # GENERATE AI RESPONSE
        # -----------------------------------------

        with st.chat_message("assistant"):

            try:

                with st.spinner("Checking sources..."):

                    answer, source_type, sources = ask(
                        question,
                        groq_key,
                        tavily_key or None
                    )

                st.markdown(answer)


                # -----------------------------------------
                # SOURCE BADGE
                # -----------------------------------------

                badge = {
                    "local": "📚 Local knowledge base",
                    "web": "🌐 Live web search",
                    "general_knowledge": "⚠️ No verified source found",
                    "off_topic": "🚫 Off-topic — declined"
                }.get(source_type, source_type)

                st.caption(f"Source: {badge}")


                # -----------------------------------------
                # DISPLAY SOURCES
                # -----------------------------------------

                with st.expander("View sources used"):

                    if source_type == "local":

                        for doc in sources:

                            source_name = os.path.basename(
                                doc.metadata.get("source", "unknown")
                            )

                            st.markdown(f"**{source_name}**")
                            st.text(doc.page_content)
                            st.divider()


                    elif source_type == "web":

                        for result in sources:

                            title = result.get("title", "Untitled")
                            url = result.get("url", "")
                            content = result.get("content", "")

                            if url.startswith(("https://", "http://")):
                                st.markdown(f"**[{title}]({url})**")
                            else:
                                st.markdown(f"**{title}**")

                            st.text(content[:300])
                            st.divider()


                    else:

                        st.info(
                            "No specific verified sources were found."
                        )


                # Save assistant response

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })


            except Exception as e:

                error_message = (
                    "Something went wrong while generating your answer. "
                    "Please check your API key, internet connection "
                    "and knowledge base."
                )

                st.error(error_message)

                with st.expander("Technical error details"):
                    st.code(str(e))


                # Preserve chat history after failure

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })
