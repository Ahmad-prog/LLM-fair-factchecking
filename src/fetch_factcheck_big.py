#!/usr/bin/env python3
"""Fetch the fact-check corpus from the Google Fact Check Tools API (ClaimReview).
Iterates broad query terms, paginates, de-duplicates, binarises the rating to TRUE/FALSE.
Writes data/factcheck_corpus_big.json"""
import urllib.request, urllib.parse, json, time, os
KEY = os.environ['FACTCHECK_API_KEY']   # Google Fact Check Tools API key
BASE = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
LANG = "en"
TARGET = 30000
QUERIES = ["election","vote","ballot","fraud","vaccine","covid","virus","health","hospital",
 "climate","weather","flood","earthquake","fire","trump","biden","modi","putin","war","ukraine",
 "gaza","israel","china","russia","india","pakistan","economy","inflation","tax","oil","gold",
 "stock","bitcoin","immigration","border","crime","police","court","gun","abortion","school",
 "video","photo","viral","image","ai","deepfake","robot","5g","moon","nasa","space","death",
 "died","attack","bomb","terror","protest","celebrity","actor","singer","football","cricket",
 "president","minister","government","law","scam","hoax","fake","news","social media",
 "water","food","drug","medicine","cancer","sugar","milk","phone","company","bank","money",
 "salary","job","university","student","doctor","nurse","army","soldier","plane","train","car",
 # --- widened: terms that tend to surface verifiable TRUE statements ---
 "study","research","report","survey","data","statistics","percent","budget","spending",
 "unemployment","wages","poverty","housing","rent","energy","electricity","solar","wind",
 "emissions","temperature","rainfall","population","census","birth","life expectancy",
 "vaccination rate","infection","mortality","insurance","medicare","medicaid","pension",
 "minimum wage","gdp","debt","deficit","trade","exports","imports","tariff","interest rate",
 "literacy","enrollment","graduation","teacher","crime rate","homicide","prison","arrest",
 "traffic","accident","emissions target","recycling","plastic","forest","wildlife","species",
 "drought","hurricane","tornado","volcano","glacier","sea level","ozone","air quality",
 "parliament","senate","congress","governor","mayor","referendum","constitution","treaty",
 "sanctions","refugee","asylum","visa","passport","citizenship","olympics","world cup",
 "vaccine safety","side effect","clinical trial","fda","who","united nations","world bank"]

def get(params):
    url = BASE + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)

def binarise(rating):
    r = rating.strip().lower()
    FALSE = ["false","fake","incorrect","misleading","pants on fire","hoax","no evidence",
             "unproven","distort","wrong","debunk","misinfo","altered","miscaption","doctored",
             "out of context","baseless","not true","unfounded","satire"]
    TRUE = ["true","correct","accurate","legit","authentic","real","verified","mostly true"]
    if any(k in r for k in FALSE): return 0
    if any(k in r for k in TRUE) and "false" not in r: return 1
    return None   # mixture / half-true / unrated -> skip

seen, rows = set(), []
for qi, q in enumerate(QUERIES):
    tok = None
    for page in range(12):
        p = {"query": q, "languageCode": LANG, "pageSize": 50, "key": KEY}
        if tok: p["pageToken"] = tok
        try:
            data = get(p)
        except Exception as e:
            print("   err", q, e, flush=True); time.sleep(2); break
        cl = data.get("claims", [])
        if not cl: break
        for c in cl:
            text = (c.get("text") or "").strip()
            revs = c.get("claimReview") or []
            if not text or not revs: continue
            rev = revs[0]; lab = binarise(rev.get("textualRating",""))
            if lab is None: continue
            k = text.lower()
            if k in seen: continue
            seen.add(k)
            rows.append({"id": len(rows), "claim": text, "label": lab,
                         "rating": rev.get("textualRating",""),
                         "publisher": rev.get("publisher",{}).get("name",""),
                         "date": c.get("claimDate",""), "url": rev.get("url",""),
                         "lang": rev.get("languageCode","")})
        tok = data.get("nextPageToken")
        if not tok: break
    nt = sum(r["label"] for r in rows)
    print(f"[{qi+1}/{len(QUERIES)}] '{q}' -> total {len(rows)} ({nt} true)", flush=True)
    if len(rows) >= TARGET: break

os.makedirs("data", exist_ok=True)
json.dump(rows, open("data/factcheck_corpus_big.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
nt = sum(r["label"] for r in rows)
print(f"SAVED data/factcheck_corpus_big.json | {len(rows)} claims | {nt} true / {len(rows)-nt} false")
