"""Where do the large model's verified quotes land in the free word check and in Jev's ranking?  usage: python scan_score.py"""
import json, pathlib, re, collections
S = json.load(open(pathlib.Path(__file__).parent.parent / "data/hartford_scan.json", encoding="utf-8")); n = lambda t: re.findall(r"[a-z0-9]+", t.lower())
Q = [("1 endorsement replaces lessor clause *", "ex7", "no such person or organization is an insured under this provision if such person or organization is included as an insured by an endorsement issued by us"), ("1 caused in whole or in part *", "ex", "with respect to liability for bodily injury caused, in whole or in part, by your acts or omissions or the acts or omissions of those acting on your behalf"),
     ("2 lease release", "ex11", "both parties fully and unconditionally waived, released and forever discharged each other"), ("3 Premises changed to Warehouse", "ex4", "electrical systems to the extent located within the Premises"), ("4 excess over any other insurance *", "ex", "This insurance is excess over any other insurance, whether primary, excess, contingent or on any other basis, except when purchased specifically to apply in excess of this insurance"),
     ("5 cut gross negligence exception", "ex4", "except to the extent caused by Landlord's gross negligence or willful misconduct or by acts or omissions of other Project Tenants or their employees"), ("6 reservation of rights", "ex9", "Carson is not an additional insured under the Hartford Policy with respect to claims arising out of its own acts of negligence or parts of the premises within the exclusive control of Carson"),
     ("7 several judgment", "ex10", "CARSON MADRONA COMPANY, LLC, severally, in the amount of 10,250,000"), ("8 Federal excess policy", "ex11", "Federal Insurance Company, which issued the excess policy to Ashley above the primary level Hartford Policy"), ("9 lease limit", "ex", "The limits of such insurance shall be not less than 2,000,000 for each occurrence")]
def hits(q, ex):
    w = n(q); g = {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    return [i for i, s in enumerate(S) if f"-{ex}" in s["file"] and len(g & {tuple(x[j:j + 3]) for x in [n(s["text"])] for j in range(len(x) - 2)}) >= .5 * len(g)]
rank = lambda f: {i: r for r, i in enumerate(sorted(range(len(S)), key=lambda i: f(S[i])), 1)}
R = {"words": rank(lambda s: s["words"])}
if "danger" in S[0]: R["jev"] = rank(lambda s: -s["danger"]["left_out_harmful"])
print(len(S), "statements. * = the court used it. Place of the best matching statement:")
best = collections.defaultdict(list)
for name, ex, q in Q:
    H = hits(q, ex); line = f"{name:38s} found {len(H)}"
    for k, r in R.items():
        if H: b = min(H, key=r.get); best[k].append(r[b]); line += f" | {k} {r[b]}"
        else: best[k].append(10**6)
    if H and "jev" in R: b = min(H, key=R["jev"].get); line += f" {({k: round(v, 2) for k, v in S[b]['danger'].items()})}" + (f" cover {({k: round(v, 2) for k, v in S[b]['cover'].items()})}" if "cover" in S[b] else "")
    print(line)
for k, v in best.items(): print(k, {f"kept in first {c}": f"{sum(x <= c for x in v)}/{len(v)}" for c in (10, 25, 50, 100, 230, 460, 1159)})
if "jev" in R:
    print("answers:", collections.Counter(max(s["danger"], key=s["danger"].get) for s in S)); C = [s for s in S if "cover" in s]; print("letters, cover question:", collections.Counter(max(s["cover"], key=s["cover"].get) for s in C))
    for i in sorted(R["jev"], key=R["jev"].get)[:25]: s = S[i]; print(R["jev"][i], round(s["danger"]["left_out_harmful"], 2), s["file"][:22], s["line"], "|", s["text"][:190])
