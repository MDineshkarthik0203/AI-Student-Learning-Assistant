import streamlit as st

from rag import rag_chain


st.title("🎓 AI Student Learning Assistant")

st.write(
    "Ask questions about Machine Learning and Deep Learning."
)


question = st.text_input("Ask your question")


if st.button("Ask"):

    if question:

        with st.spinner("Thinking..."):

            response = rag_chain.invoke(question)

        st.subheader("Answer")

        st.write(response.content)

    else:

        st.warning("Please enter your question.")