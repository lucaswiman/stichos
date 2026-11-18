import sys,urllib.request,urllib.parse,re,collections
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def ls(prefix):
    tok=None
    while True:
        u=B+"?list-type=2&prefix="+urllib.parse.quote(prefix)+(("&continuation-token="+urllib.parse.quote(tok)) if tok else "")
        x=urllib.request.urlopen(u).read().decode()
        for k,s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>",x): yield k,int(s)
        m=re.search(r"<NextContinuationToken>([^<]*)<",x)
        if not m: break
        tok=m.group(1)
if __name__=="__main__":
    p=sys.argv[1]; depth=int(sys.argv[2])
    agg=collections.defaultdict(lambda:[0,0])
    for k,s in ls(p):
        g="/".join(k[len(p):].split("/")[:depth]); agg[g][0]+=1; agg[g][1]+=s
    for g,(n,s) in sorted(agg.items()): print(f"{s/1e9:9.3f} GB {n:7d}  {g}")
