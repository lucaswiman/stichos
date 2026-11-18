"""Character n-gram LM over Greek majuscule (24 letters, lunate sigma, no spaces/diacritics),
trained on Perseus canonical-greekLit TEI (CC BY-SA 4.0). Interpolated Witten-Bell smoothing."""
import re, glob, unicodedata, math, pickle, sys, collections
LETTERS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"
def normalize(t):
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if not unicodedata.combining(c)).upper().replace("Σ", "Ϲ")
    return "".join(c for c in t if c in LETTERS)
class LM:
    def __init__(self, n=5): self.n = n; self.c = [collections.Counter() for _ in range(n + 1)]; self.ctx = [collections.Counter() for _ in range(n + 1)]; self.types = [collections.defaultdict(set) for _ in range(n + 1)]
    def fit(self, text):
        for k in range(1, self.n + 1):
            for i in range(len(text) - k + 1):
                g = text[i:i + k]; self.c[k][g] += 1; self.ctx[k][g[:-1]] += 1; self.types[k][g[:-1]].add(g[-1])
        self.types = [{h: len(v) for h, v in t.items()} for t in self.types]
        return self
    def prob(self, h, ch):
        p = 1.0 / len(LETTERS)
        for k in range(1, self.n + 1):
            hh = h[-(k - 1):] if k > 1 else ""
            if k > 1 and len(hh) < k - 1: break
            N = self.ctx[k].get(hh, 0); T = self.types[k].get(hh, 0)
            if N == 0: continue
            lam = N / (N + T); p = lam * self.c[k].get(hh + ch, 0) / N + (1 - lam) * p
        return p
if __name__ == "__main__":
    txt = []
    for f in sorted(glob.glob(sys.argv[1] + "/*.xml")):
        s = open(f, encoding="utf-8").read(); s = s[s.find("<body"):]
        s = re.sub(r"<note.*?</note>", " ", s, flags=re.S); s = re.sub(r"<[^>]+>", " ", s)
        txt.append(normalize(s))
    text = "".join(txt); print("chars", len(text), text[:200])
    held = text[-20000:]; lm = LM(5).fit(text[:-20000])
    ll = sum(math.log2(lm.prob(held[max(0, i - 4):i], held[i])) for i in range(4, len(held))) / (len(held) - 4)
    print("held-out bits/char", -ll)
    pickle.dump(lm, open(sys.argv[2], "wb"))
