import json
from rag import load_pdf, chunk_pages, build_index, answer

chunks = chunk_pages(load_pdf("docs/Employee_Handbook___Security_Policy__Sample_Test_Document_.pdf"))   # change to your PDF name
vectors = build_index(chunks)
tests = json.load(open("eval_questions.json"))

correct_ans = correct_page = refused_ok = hallucinated = 0
n_ans = sum(t["answerable"] for t in tests)
n_un = len(tests) - n_ans

for t in tests:
    r = answer(t["q"], chunks, vectors)
    declined = r["page"] is None
    if t["answerable"]:
        if not declined:
            correct_ans += 1
            correct_page += (r["page"] == t["page"])
    else:
        if declined: refused_ok += 1
        else: hallucinated += 1

print(f"Answered {correct_ans}/{n_ans} answerable questions")
print(f"Correct page citation: {correct_page}/{n_ans}")
print(f"Correctly declined {refused_ok}/{n_un} out-of-scope questions")
print(f"Hallucination rate: {hallucinated}/{len(tests)} = {hallucinated/len(tests):.0%}")