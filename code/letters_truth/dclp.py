"""Parse the DCLP EpiDoc edition of P.Herc. Paris. 4 (data/dclp_989336/989336.xml, CC BY 3.0) into plain capital letters per column and line.
Each letter carries a status: 'r' read, 'u' unclear (dotted in the edition), 's' supplied by the editors (not on the papyrus).
lines() -> list of dict(col, line, text, status) with text in ΑΒΓ...Ϲ...Ω capitals (lunate sigma), status a same-length string."""
import re, unicodedata, xml.etree.ElementTree as ET
P = "/home/lucaswiman/personal/scrollprize/data/dclp_989336/989336.xml"; NS = "{http://www.tei-c.org/ns/1.0}"; OK = set("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")
def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).upper().replace("Σ", "Ϲ"); return "".join(c for c in s if c in OK)
def lines():
    """Editors' main text only: alternative readings (rdg), regularisations (reg), notes and above-line additions (add) are skipped."""
    root = ET.parse(P).getroot(); out = []; cur = [None]
    def put(t, st):
        if cur[0] is not None and t: cur[0]["text"] += t; cur[0]["status"] += st * len(t)
    def walk(e, st, col):
        tag = e.tag.replace(NS, "")
        if tag == "div" and e.get("type") == "textpart": col = e.get("n")
        if tag == "lb": cur[0] = dict(col=col, line=e.get("n"), text="", status=""); out.append(cur[0])
        elif tag == "gap": put("_" * (int(e.get("quantity")) if (e.get("quantity") or "").isdigit() and e.get("unit") == "character" else 1), "g")
        elif tag not in ("rdg", "reg", "note", "add", "head", "ex"):
            st2 = "s" if tag == "supplied" else ("u" if tag == "unclear" else st); put(norm(e.text or ""), st2)
            for ch in e: walk(ch, st2, col); put(norm(ch.tail or ""), st2)
    for d in root.iter(NS + "div"):
        if d.get("type") == "edition": walk(d, "r", None); break
    return [l for l in out if l["text"]]
if __name__ == "__main__":
    L = lines(); import collections
    cols = collections.Counter(l["col"] for l in L); print(len(L), "lines;", dict(cols))
    al = "".join(l["status"] for l in L); print({k: al.count(k) for k in "rusg"})
    for l in L[:14]: print(l["col"], l["line"], l["text"], l["status"])
    full = "".join(l["text"] for l in L)
    for q in ["ΕΧΟΝΤΩΝ", "ΡΙΤΗΡΙ", "ΤΗϹΠΕΡΙ", "ΠΕΡΙΤΗϹ", "ΟΝΗϹ", "ΠΟΡΦΥΡΑϹ"]: print(q, [m.start() for m in re.finditer(q, full)])
