import streamlit as st
from rag import load_pdf, chunk_pages, build_index, answer

st.title("Policy & Contract Q&A")

file = st.file_uploader("Upload a PDF", type="pdf")
if file and st.session_state.get("name") != file.name:
    with open("temp.pdf", "wb") as f:
        f.write(file.read())
    with st.spinner("Reading and indexing..."):
        chunks = chunk_pages(load_pdf("temp.pdf"))
        st.session_state.update(name=file.name, chunks=chunks,
                                vectors=build_index(chunks))
    st.success(f"{file.name} indexed and ready ({len(chunks)} chunks)")

if "chunks" in st.session_state:
    q = st.chat_input("Ask about this document")
    if q:
        st.chat_message("user").write(q)
        res = answer(q, st.session_state.chunks, st.session_state.vectors)
        with st.chat_message("assistant"):
            if res["page"] is None:
                st.warning("Not found in document.")
                st.caption("No passage matched closely enough, so the app declines instead of guessing.")
            else:
                st.write(res["answer"])
                with st.expander(f"Source: page {res['page']}"):
                    st.info(f'"{res["quote"]}"')
                    st.caption("Retrieved passages:")
                    for s in res["sources"]:
                        st.text(f"Page {s['page']}: {s['text'][:300]}...")