import os
import streamlit as st
from dotenv import load_dotenv


load_dotenv()


if "MISTRAL_API_KEY" in st.secrets:
    os.environ["MISTRAL_API_KEY"] = st.secrets["MISTRAL_API_KEY"]

from rag import rag_chain

st.title("🎓 AI Student Learning Assistant")

st.write("Ask questions about Machine Learning and Deep Learning.")

question = st.text_input("Ask your question")

if st.button("Ask"):

    if question:

        response = rag_chain.invoke(question)

        st.subheader("Answer")
        st.write(response.content)

    else:

        st.warning("Please enter your question.")