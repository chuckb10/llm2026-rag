# [hop2w.18 jem-template-data]（検証用ノートブックだけのセル。[step2.3]・[hop2w.0]・[step5.1]・[tmp variants 2]・[step7.1] の後に実行する）
# 回答のモデルの学習データ（sft06 用、2026-11-27）。公開 Q&A #63: JEMHopQA（許可データ）の導出（主体・関係・値）を、コードで固定した型に
# 機械的に当てはめて新しい質問と答えを作る。根拠の資料は配布チャンクだけ（導出の値が主体の記事のチャンクに書かれているものだけを使う）。
# 型と選び方はコードと乱数の種で固定し、個々の質問や答えを人が見て直したり選んだりしない。型の文面はコードの中の固定の文字列。
#   比較（日付）: 同じ関係の2つの導出で、値の年月日が同じ細かさで違うもの →「AとBでは、<関係>が早い（遅い）のはどちらですか？」答え = 主体の名前
#   比較（同じか）: 同じ関係の2つの導出で、値が日付でないもの →「AとBの<関係>は同じですか？」答え = YES / NO（値が一致するか）
#   合成（2段）: (A, 関係1, B) と (B, 関係2, C) →「Aの<関係1>の<関係2>は何ですか？」答え = C
#   1段: (A, 関係, B) →「Aの<関係>は何ですか？」答え = B（導出の書き方のまま。答えの細かさをそろえる）
# 2026-11-27 の診断（[hop2w.17]、sft02）: 根拠だけを渡しても合成型の答えの正答は 56.9%（比較型 83.3%）→ 答えの細かさ・形が最大の失点。
# 資料: その質問で検索した配布チャンク（1段目だけ・候補 T_RERANK_CANDIDATES 件）に、入っていない根拠を下位のはずれと入れ替えて入れる（w14 と同じ）。
# 正解の chunk_id: [step2.3] と同じ規則（答えを含む根拠、なければ最後の導出の根拠。はい/いいえはどの根拠でもよい）のうち資料の中で最初のもの。
import os, re, json, time, random, urllib.request
from collections import Counter, defaultdict

T_FILE = "sft_train_v5_template.jsonl"
T_SEED = 7
T_MAX = {"cmp_date": 400, "cmp_same": 200, "chain": 400, "single": 300}
T_RERANK_CANDIDATES = 40
T_SELECT = {"CONTEXT_TOP_K": 8, "MAX_PER_TITLE": 3, "MAX_CONTEXT_CHARS": 6000, "COVER_MIN_SCORE": 0.0}   # 推論時の選び方に合わせて変える
T_SENT_CHARS = None      # 本番で文の抜き出しを使うなら、その字数（[step5.3] の SENT_MAX_CHARS）
T_REAL_REPEAT = 1        # 検証の190問（sft04 と同じ例）を何回入れるか
T_MIX_V1 = 400
T_V3 = ("sft_train_v3_jem.jsonl", "6f9ff69f69f845e973e775008cddfebc1ef9444b")
T_V1 = ("sft_train_v1.jsonl", "b80fbb85c3f8f7f18b9b847072b9b9dcb6aec145")
T_REPO = HF_USER + "/llm2026-rag-sft-data"
_rt = random.Random(T_SEED)

def _t_load(split):
    p = os.path.join(LOCAL_DATA, "jemhopqa_%s_ver1.2.json" % split)
    if not os.path.exists(p):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/%s_ver1.2.json" % split, p)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return next(v for v in d.values() if isinstance(v, list)) if isinstance(d, dict) else d

def _t_match(ans, text):
    na = norm_text(ans).strip()
    if na and na in norm_text(text):
        return True
    cv = canon_variants(ans)
    return bool(cv) and any(v in b for b in canon_variants(text) for v in cv)

_DATE_RE = re.compile(r"(\d{3,4})年(?:(\d{1,2})月)?(?:(\d{1,2})日)?")

def _t_date(vals):
    for v in vals:
        m = _DATE_RE.search(v)
        if m:
            return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)), (m.group(2) is not None, m.group(3) is not None)
    return None

_T_SENT_RE = re.compile(r"(?<=[。！？!?])|\n+")
_t_sent_cache = {}

def _t_extract(question, contexts, max_chars):
    # [step5.3] の extract_sentences と同じ（本番で文の抜き出しを使うときに、学習の資料も同じ形にする）
    out = []
    for c in contexts:
        sents = [s for s in _T_SENT_RE.split(c["text"]) if s and s.strip()]
        if len(c["text"]) <= max_chars or len(sents) <= 1:
            out.append(c)
            continue
        key = (question, c["chunk_id"])
        if key not in _t_sent_cache:
            _t_sent_cache[key] = [float(x) for x in reranker.score(question, sents)]
        sc = _t_sent_cache[key]
        keep, total = {0}, len(sents[0])
        for i in sorted(range(len(sents)), key=lambda i: -sc[i]):
            if i not in keep and total + len(sents[i]) <= max_chars:
                keep.add(i)
                total += len(sents[i])
        out.append(dict(c, text="".join(sents[i] for i in sorted(keep))))
    return out

# ---- 根拠が配布チャンクで確かめられる導出（JEMHopQA の train だけ。dev は公開 Q&A #27 の趣旨で学習に使わない）----
_TRI = {}
for _sp in ("train",):
    for ex in _t_load(_sp):
        if ex.get("time_dependent"):
            continue
        for d in ex.get("derivations") or []:
            if not isinstance(d, (list, tuple)) or len(d) < 3 or not isinstance(d[0], str) or not isinstance(d[1], str):
                continue
            s, r = d[0].strip(), d[1].strip()
            vals = [str(v).strip() for v in (d[2] if isinstance(d[2], list) else [d[2]]) if v is not None and str(v).strip()]
            if not s or not r or not vals or (norm_text(s).strip(), r) in _TRI:
                continue
            ev = evidence_chunks(s, vals, loose=True)
            if ev:
                _TRI[(norm_text(s).strip(), r)] = {"s": s, "r": r, "vals": vals, "ev": list(ev)}
TRIPLES = list(_TRI.values())
_by_rel = defaultdict(list)
for t in TRIPLES:
    _by_rel[t["r"]].append(t)
print("[template] 根拠が配布チャンクにある導出 %d・関係 %d 種" % (len(TRIPLES), len(_by_rel)))

# ---- 質問を作る ----
_items = []
for r, ts in _by_rel.items():
    dated = [(t, _t_date(t["vals"])) for t in ts]
    dated = [(t, k) for t, k in dated if k]
    for i in range(len(dated)):
        for j in range(i + 1, len(dated)):
            (a, (ka, pa)), (b, (kb, pb)) = dated[i], dated[j]
            if pa != pb or ka == kb or norm_text(a["s"]) == norm_text(b["s"]):
                continue
            x, y = (a, b) if _rt.random() < 0.5 else (b, a)
            early = a if ka < kb else b
            if _rt.random() < 0.5:
                q, ans = "%sと%sでは、%sが早いのはどちらですか？" % (x["s"], y["s"], r), early["s"]
            else:
                q, ans = "%sと%sでは、%sが遅いのはどちらですか？" % (x["s"], y["s"], r), (b if early is a else a)["s"]
            _items.append({"kind": "cmp_date", "question": q, "answer": ans, "hops": [x["ev"], y["ev"]], "yn": False})
    plain = [t for t in ts if not _t_date(t["vals"])]
    for i in range(len(plain)):
        for j in range(i + 1, len(plain)):
            a, b = plain[i], plain[j]
            if norm_text(a["s"]) == norm_text(b["s"]):
                continue
            same = bool({norm_text(v).strip() for v in a["vals"]} & {norm_text(v).strip() for v in b["vals"]})
            x, y = (a, b) if _rt.random() < 0.5 else (b, a)
            _items.append({"kind": "cmp_same", "question": "%sと%sの%sは同じですか？" % (x["s"], y["s"], r),
                           "answer": "YES" if same else "NO", "hops": [x["ev"], y["ev"]], "yn": True})
_subj = defaultdict(list)
for t in TRIPLES:
    _subj[norm_text(t["s"]).strip()].append(t)
for t1 in TRIPLES:
    for v in t1["vals"]:
        for t2 in _subj.get(norm_text(v).strip(), []):
            if t2 is t1 or norm_text(t2["s"]) == norm_text(t1["s"]):
                continue
            _items.append({"kind": "chain", "question": "%sの%sの%sは何ですか？" % (t1["s"], t1["r"], t2["r"]),
                           "answer": t2["vals"][0], "hops": [t1["ev"], t2["ev"]], "yn": False})
# 1段: 「AのXは何ですか？」答え = 導出の値（書き方のまま）。答えの細かさ（年月日・県と市など）を導出の書き方にそろえる練習
for t in TRIPLES:
    _items.append({"kind": "single", "question": "%sの%sは何ですか？" % (t["s"], t["r"]), "answer": t["vals"][0], "hops": [t["ev"]], "yn": False})
print("[template] 作れた質問: %s" % dict(Counter(x["kind"] for x in _items)))

# 型ごとに上限まで。はい/いいえは半々にそろえる
_rt.shuffle(_items)
_sel = []
for kind, cap in T_MAX.items():
    xs = [x for x in _items if x["kind"] == kind]
    if kind == "cmp_same":
        ys, ns = [x for x in xs if x["answer"] == "YES"], [x for x in xs if x["answer"] == "NO"]
        m = min(len(ys), len(ns), cap // 2)
        xs = ys[:m] + ns[:m]
    _sel += xs[:cap]
_dev_q = {norm_text(q["question"]).strip() for q in TARGET_QUESTIONS}
_sel = [x for x in _sel if norm_text(x["question"]).strip() not in _dev_q]
print("[template] 使う質問: %s / はい・いいえ %s" % (dict(Counter(x["kind"] for x in _sel)), dict(Counter(x["answer"] for x in _sel if x["yn"]))))

# ---- 検索（記事名の役なし・1段目だけ・候補を減らす）→ 根拠を入れる ----
_qs = list(dict.fromkeys(x["question"] for x in _sel))
add_dense_queries(_qs)
_keyst = ("CONTEXT_TOP_K", "MAX_PER_TITLE", "MAX_CONTEXT_CHARS", "COVER_LEAD", "COVER_MAX_ENTITIES", "COVER_MIN_SCORE", "RERANK_CANDIDATES", "USE_HOP2")
_savedt = {k: globals()[k] for k in _keyst if k in globals()}
if "_FIND_BRIDGES_BASE" in globals():
    find_bridges = _FIND_BRIDGES_BASE
if "_SELECT_BASE" in globals():
    select_contexts = _SELECT_BASE
try:
    globals().update(T_SELECT)
    RERANK_CANDIDATES, USE_HOP2 = T_RERANK_CANDIDATES, False
    _t0 = time.time()
    _cx_of = dict(zip(_qs, run_retrieval(_qs)))
    print("[template] 検索 %d 問（%.1f 分）" % (len(_qs), (time.time() - _t0) / 60))
finally:
    globals().update(_savedt)

def _t_target(answer, cid):
    a = str(answer).strip()
    if a.upper() in ("YES", "NO"):
        a = YES_NO[0] if a.upper() == "YES" else YES_NO[1]
    return '{\n"answer": %s,\n"chunk_id": %d\n}' % (json.dumps(a, ensure_ascii=False), int(cid))

_rows, _inj = [], 0
for x in _sel:
    cx = _cx_of[x["question"]]
    ids = [c["chunk_id"] for c in cx]
    ev = set(c for h in x["hops"] for c in h)
    missing = []
    for h in x["hops"]:
        if not set(ids) & set(h):
            m = next((c for c in h if x["yn"] or _t_match(x["answer"], chunk_of(c)["title"] + "\n" + chunk_of(c)["text"])), h[0])
            if m not in missing:
                missing.append(m)
    if missing:
        _inj += 1
        keep = [c for c in cx if c["chunk_id"] in ev]
        others = [c for c in cx if c["chunk_id"] not in ev]
        n_other = max(0, len(cx) - len(keep) - len(missing))
        cx = keep + others[:n_other] + [_context(c) for c in missing]
        _rt.shuffle(cx)
    if T_SENT_CHARS:
        cx = _t_extract(x["question"], cx, T_SENT_CHARS)
    cids = [c["chunk_id"] for c in cx]
    if x["yn"]:
        ans_set = ev
    else:
        ans_set = {c["chunk_id"] for c in cx if c["chunk_id"] in ev and _t_match(x["answer"], c["title"] + "\n" + c["text"])} or set(x["hops"][-1])
    ans_cid = next((c for c in cids if c in ans_set), None)
    if ans_cid is None:
        continue
    _rows.append({"q_id": "tmpl_%05d" % len(_rows), "kind": "tmpl_" + x["kind"], "prompt": answer_prompt_fixed(x["question"], cx),
                  "target": _t_target(x["answer"], ans_cid)})
print("[template] 例 %d（根拠を差し込んだ例 %d）/ 型 %s" % (len(_rows), _inj, dict(Counter(r["kind"] for r in _rows))))
for r in _rows[:3]:
    print("  例（%s）: %s → %s" % (r["kind"], r["prompt"][:r["prompt"].find("\n")], r["target"].replace("\n", "")))

# ---- 検証の190問（sft04 と同じ例）と v1 を混ぜて置く ----
def _t_read(fname, rev):
    p = hf_hub_download(T_REPO, fname, repo_type="dataset", revision=rev, token=HF_WRITE_TOKEN)
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
_v3 = _t_read(*T_V3)
_real = list({r["q_id"]: r for r in _v3 if str(r.get("kind", "")).startswith("jem_")}.values())
_v3p = {r["prompt"] for r in _v3}
_v1 = [r for r in _t_read(*T_V1) if r["prompt"] not in _v3p]
_rt.shuffle(_v1)
_mix = _rows + _real * T_REAL_REPEAT + _v1[:T_MIX_V1]
_rt.shuffle(_mix)
_pt = os.path.join(LOCAL_DATA, T_FILE)
with open(_pt, "w", encoding="utf-8") as f:
    for x in _mix:
        f.write(json.dumps({k: x[k] for k in ("q_id", "kind", "prompt", "target") if k in x}, ensure_ascii=False) + "\n")
T_REVISION = hf_put(_pt, T_FILE, repo=T_REPO, msg="sft06 data: %d template + %d real x%d + %d v1" % (len(_rows), len(_real), T_REAL_REPEAT, min(len(_v1), T_MIX_V1)))
print('[template] 学習 %d 件（型の問題 %d・検証の190問 %d×%d・v1 %d）。rag_sft_train の [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"'
      % (len(_mix), len(_rows), len(_real), T_REAL_REPEAT, min(len(_v1), T_MIX_V1), T_FILE, T_REVISION))
