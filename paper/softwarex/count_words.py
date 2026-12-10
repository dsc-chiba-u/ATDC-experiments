"""Words that count towards the journal's limit of 4000: abstract, running text of sections 1-5,
captions and footnotes; not the title, authors, metadata table, tables, references.

usage: python count_words.py atdc_softwarex.tex
"""
import re
import sys

t = open(sys.argv[1], encoding="utf-8").read()
t = re.sub(r"(?m)^%.*$", "", t)
t = re.sub(r"(?<!\\)%.*", "", t)
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S).group(1)
main_end = t.index(r"\section*{", t.index(r"\section{Conclusions}"))        # first unnumbered section after the conclusions
body = t[t.index(r"\section{Motivation and significance}"):main_end]
captions = " ".join(re.findall(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", body))
body = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)


def words(s):
    s = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", s, flags=re.S)           # code listings: counted separately
    s = re.sub(r"\\(cite|ref|label|url)\{[^}]*\}", " ", s)
    s = re.sub(r"\$[^$]*\$", " x ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~]", " ", s)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'./-]*", s))


code = sum(len(c.split()) for c in re.findall(r"\\begin\{verbatim\}\n(.*?)\\end\{verbatim\}", body, re.S))
parts = {"abstract": words(abstract), "sections 1-5": words(body), "captions": words(captions), "code listings": code}
for k, v in parts.items():
    print(f"{k:14s} {v}")
print("total without code listings:", parts["abstract"] + parts["sections 1-5"] + parts["captions"])
print("total with code listings:   ", sum(parts.values()))
for sec in re.split(r"\\section\{", body)[1:]:
    print(f"  {sec[:sec.index('}')]:32s} {words(sec)}")
