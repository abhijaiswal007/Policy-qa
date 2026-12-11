Live Demo:https://policy-app-questions.streamlit.app/

The app reads a PDF page by page with PyMuPDF, so every chunk keeps its page number. Chunks are about 300 words with 50 words of overlap. Each chunk is turned into a vector by a local embedding model, bge-small-en. When a user asks a question, I embed it, find the 4 most similar chunks by cosine similarity, and refuse if the best score is under 0.5. Otherwise I send only those chunks to Gemini with a strict prompt that says to answer from the context only. Gemini returns JSON with the answer, an exact quote and a page. I then check in code that the quote really exists in the retrieved text. If not, I return 'Not found in document.'"

3. Likely questions and answers (Engineering decisions)
Why Python? It has the best libraries for PDFs, embeddings and LLMs, and it is quick to build with.
Why local embeddings? They are free, private (the document text isn't sent out for embedding), and need no API quota. The brief also asked for them.
Why bge-small-en? It is small, fast on CPU, and gives good retrieval quality for its size.
Why Streamlit? It has built-in upload and chat widgets, so the frontend took minutes. React would have taken far longer without improving the result.
Why Gemini? Free tier, and it supports JSON output mode.
Why no vector database? The documents are small, so a NumPy dot product is exact and fast. FAISS or Chroma would only matter for thousands of chunks.
Why chunk by words, not tokens? It is simpler and approximates the 500-token target (300 words is about 400 tokens). Be honest that tiktoken would be more precise.
4. Logical thinking: how you prevent hallucination
Threshold gate: irrelevant questions never reach the LLM.
Strict prompt: answer only from context, otherwise "Not found".
Temperature 0: removes randomness.
Quote verification in code: the quote must appear in the retrieved text, so the model can't invent a source.
Safe parsing: any malformed output defaults to "Not found" instead of guessing.

Also be ready to define the hallucination rate: answers given to unanswerable questions, divided by the 15 questions. Explain how you picked the threshold: you ran the 5 unanswerable questions and checked that they were refused.

5. "Explain the AI-generated code" (the 15 to 24 band needs this)

Be able to point at each function in rag.py and say what it does: load_pdf, chunk_pages, build_index, retrieve, norm, answer. Also mention fixes you made, which show you didn't blindly copy:

Changed the model name after Google retired gemini-2.5-flash
Fixed a crash when Gemini returned a list instead of an object
Changed the prompt to get paragraph answers
Moved the API key into .env and Streamlit Secrets
Caught a real key in .env.example before it went public
6. Security talking points
The API key is in .env (git-ignored) and Streamlit Secrets, never in code.
.env.example is a safe template, and .gitignore excludes .env, venv and temp.pdf.
requirements.txt makes the setup reproducible.
GitHub secret scanning caught a key, and you rotated it.
Honest limits: no login, no rate limiting, and uploaded PDFs are written to temp.pdf on the server.
7. Improvements you can suggest
Count tokens with tiktoken
Add hybrid search (BM25 + embeddings) and a re-ranker
OCR for scanned PDFs
Support several documents at once
Per-user temp files instead of a shared temp.pdf
Rate limiting and basic auth
A Dockerfile for deployment
A larger evaluation set (more than 15 questions)
