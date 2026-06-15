import streamlit as st
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from operator import itemgetter

# --- 1. GLOBAL BASELINE BRAIN SETUP ---
# Defining these globally at the top fixes the "not defined" warnings permanently
llm = ChatOllama(model="llama3.1", temperature=0)
parser = StrOutputParser()

# --- 2. INITIALIZE STREAMLIT PAGE UTILITIES ---
st.set_page_config(page_title="E-Commerce Ops Assistant", page_icon="🤖", layout="centered")
st.title("🤖 E-Commerce Operations Assistant")
st.caption("Ask me anything about live inventory metrics or company shipping policies!")

# --- 3. BACKEND PIPELINE SETUP ---
@st.cache_resource
def initialize_backend():
    db = SQLDatabase.from_uri("sqlite:///inventory.db")
    execute_query = QuerySQLDataBaseTool(db=db)

    # Router Brain
    router_template = """You are an operations routing supervisor. Analyze the user question and return ONLY 'SQL' or 'RAG'.
    SQL: stock, inventory counts, product prices, math calculations, totals.
    RAG: company policy, shipping delivery times, SLAs, refunds, rules.
    Question: {question}\nEngine:"""
    router_chain = PromptTemplate.from_template(router_template) | llm | parser

    # Conversational SQL Chain
    sql_gen_template = """You are a strict SQLite expert. Create a syntactically correct SQLite query to run.
    1. Look at Chat History to resolve pronouns like 'it' or 'that stock'.
    2. If asking for 'how many' or 'stock', include `stock_quantity`. If asking for 'price', include `price_inr`.
    3. Return ONLY raw SQL query code. Do not include markdown or backticks.
    Table details:\n{table_info}\nChat History:\n{chat_history}\nQuestion: {question}\nSQL Query:"""
    
    sql_generation_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", sql_gen_template)
    ])
    write_query = RunnablePassthrough.assign(table_info=lambda x: db.get_table_info()) | sql_generation_prompt | llm | parser

    answer_template = """Given the following conversational flow, database query, and raw results, format a final professional response.\nChat History:\n{chat_history}\nUser Question: {question}\nSQL Query: {query}\nSQL Result: {result}\nAnswer:"""
    answer_prompt = ChatPromptTemplate.from_messages([MessagesPlaceholder(variable_name="chat_history"), ("human", answer_template)])

    conversational_sql_chain = RunnablePassthrough.assign(query=write_query).assign(result=itemgetter("query") | execute_query) | answer_prompt | llm | parser

    # Fallback RAG execution string
    rag_chain = llm | parser

    return router_chain, conversational_sql_chain, rag_chain

# Load the backend engines smoothly
router_chain, conversational_sql_chain, rag_chain = initialize_backend()

# --- 4. SESSION STATE LOGISTICS ---
if "messages" not in st.session_state:
    st.session_state.messages = [] 
if "history_ledger" not in st.session_state:
    st.session_state.history_ledger = [] 

# --- 5. RENDER CHAT INTERFACE ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 6. USER INPUT INTERACTION CONTROLLER ---
if user_query := st.chat_input("Ask a question (e.g., 'Do we have any headphones left?')"):
    
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        status_placeholder.markdown("*System Routing...*")
        
        decision = router_chain.invoke({"question": user_query}).strip()
        status_placeholder.markdown(f"*Executing lookup via **{decision} Engine**...*")
        
        if "SQL" in decision:
            response = conversational_sql_chain.invoke({
                "question": user_query,
                "chat_history": st.session_state.history_ledger
            })
        else:
            response = rag_chain.invoke(user_query)
            
        status_placeholder.markdown(response)
        
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.history_ledger.append(HumanMessage(content=user_query))
    st.session_state.history_ledger.append(AIMessage(content=response))