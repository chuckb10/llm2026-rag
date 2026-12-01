# [hop2w.2 writer-eval]（検証用ノートブックだけのセル。[hop2w.0]・[step5.1] の後に実行する。回答の生成は行わない）
# 学習した記事名の役（WRITER_MODEL）に、検証の問題（TARGET_QUESTIONS）の「次に調べる記事名」を書かせ、
# その記事を2段目の橋渡しの先頭に足したときに、根拠が資料に入る割合が上がるかを、足さないときと同じ問題で比べる。
#   ctx_all / ctx_ans: 生成モデルに渡す資料（CONTEXT_TOP_K 件）に、すべての導出の根拠 / 答えを含む根拠が入った割合
#   all@20: 最終スコア順の上位20件に、すべての導出の根拠が入った割合
#   記事名の正答: 書かせた名前を記事に直したものが、導出から機械的に決めた「次に調べる記事」と一致した割合（[hop2w.1] と同じ決め方）
# 1問ごとの結果は Hugging Face の DEV_STORE_REPO に置く。モデルは transformers で動かし、終わったら解放する（vLLM は使わない）。
from transformers import AutoModelForImageTextToText, AutoTokenizer
from collections import Counter

WRITER_MODEL = {"model": HF_USER + "/qwen3.5-0.8b-rag-hop2", "revision": "22e5824218e6f161254084a2c8ed1b5f9666b450"}   # hop2w01（学習データ版3・2周、2026-11-25）
WRITER_BATCH = 8
WRITER_MAX_NEW = 32
WRITER_ADD_MAX = 2         # 書かせた名前から2段目に足す記事の最大数
WRITER_EVAL_SETTINGS = [(8, 2, 6000)]   # 比べる資料の選び方（CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS）

def writer_generate(questions, ranked_of):
    # 記事名の役に、質問ごとの名前を1つ書かせる（貪欲法）。戻り値: {質問: 書いた名前}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(WRITER_MODEL["model"], revision=WRITER_MODEL["revision"], token=HF_WRITE_TOKEN,
                                        padding_side="left")
    lm = AutoModelForImageTextToText.from_pretrained(WRITER_MODEL["model"], revision=WRITER_MODEL["revision"],
                                                     token=HF_WRITE_TOKEN, dtype=torch.float16).to("cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": writer_prompt(q, ranked_of[q][:WRITER_TOP_CHUNKS])}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in questions]
    names = {}
    try:
        with torch.inference_mode():
            for s in range(0, len(prompts), WRITER_BATCH):
                enc = tok(prompts[s:s + WRITER_BATCH], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                out = lm.generate(**enc, max_new_tokens=WRITER_MAX_NEW, do_sample=False)
                for j, seq in enumerate(out):
                    txt = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
                    names[questions[s + j]] = re.sub(r"^[「『\"'（(]+|[」』\"'）)。、．.]+$", "", txt).strip()
    finally:
        del lm
        free_gpu()
    print("[hop2w-eval] %d 問の記事名を書かせた（%.0f s）" % (len(names), time.time() - t0))
    return names

def writer_aids(name, ents):
    # 書かせた名前を記事に直す（完全一致・別名 → 名前の中に出てくる記事名の順）。質問に出てくる記事・「なし」・年や数は除く
    key = norm_text(name).strip()
    if not key or key == norm_text(WRITER_NONE).strip() or re.fullmatch(r"[0-9０-９年月日〜~\-\s]+", key):
        return []
    aids = list(TITLE_LOOKUP.get(key, []))[:2] if len(key) >= 2 else []
    if not aids:
        for k in find_titles(name):
            if not is_weak_title(k):
                aids.extend(TITLE_LOOKUP[k][:1])
    return [a for a in dict.fromkeys(aids) if a not in set(ents)][:WRITER_ADD_MAX]

if "_FIND_BRIDGES_BASE" not in globals():
    _FIND_BRIDGES_BASE = find_bridges   # [step5.1] の橋渡しの探し方（このセルを何度実行しても元に戻せるように1回だけ保存）
WRITER_AIDS = {}

def find_bridges_with_writer(st):
    base = _FIND_BRIDGES_BASE(st)
    extra = [a for a in WRITER_AIDS.get(st["question"], []) if a not in base]
    return (extra + base)[:HOP2_MAX_TITLES]

def _w_eval(label):
    # 今の find_bridges と資料の選び方で検証の問題を検索し、根拠が資料に入る割合を型ごとに出す。1問ごとの行を返す
    t0 = time.time()
    ctxs = run_retrieval([q["question"] for q in TARGET_QUESTIONS])
    rows = []
    for q, cx, dbg in zip(TARGET_QUESTIONS, ctxs, LAST_RETRIEVAL_DEBUG):
        g = DEV_GOLD[q["q_id"]]
        hops, ans = [set(h) for h in g["hops"]], set(g["answer_chunks"])
        ctx = {c["chunk_id"] for c in cx}
        rows.append({"q_id": q["q_id"], "type": g["type"], "ctx_all": all(ctx & h for h in hops), "ctx_ans": bool(ctx & ans),
                     "all@20": all(set(dbg["order"][:20]) & h for h in hops), "bridges": dbg["bridges"][:4],
                     "ctx": sorted(ctx)})
    keys = ["ctx_all", "ctx_ans", "all@20"]
    print("[hop2w-eval] %s（%.1f 分）" % (label, (time.time() - t0) / 60))
    for name, rs in [("全体", rows), ("比較", [r for r in rows if r["type"] == "comparison"]),
                     ("合成", [r for r in rows if r["type"] == "compositional"])]:
        if rs:
            print("    %-3s n=%-4d " % (name, len(rs)) + "  ".join("%s=%.1f" % (k, 100.0 * sum(r[k] for r in rs) / len(rs)) for k in keys))
    return rows

# 1) 検証の問題の1段目（保存済みのリランクのスコアを使う）→ 記事名を書かせる
_qs = [q["question"] for q in TARGET_QUESTIONS]
_H1 = hop1_ranked(_qs, "検証の問題（1段目）")
WRITER_NAMES = writer_generate(_qs, {q: _H1[q][1] for q in _qs})
WRITER_AIDS = {q: writer_aids(WRITER_NAMES[q], _H1[q][0]) for q in _qs}

# 2) 記事名の正答（導出から決めた「次に調べる記事」と比べる。JEMHopQA の正解を使う検証用の数字）
_jem_by_id = {"jem_%s" % ex["qid"]: ex for ex in _jem}
_acc = Counter()
_name_rows = []
for q in TARGET_QUESTIONS:
    ex = _jem_by_id[q["q_id"]]
    subj = [a for d in (ex.get("derivations") or []) for a in (TITLE_LOOKUP.get(norm_text(d[0]).strip(), []) if isinstance(d[0], str) else [])[:1]]
    ents = set(_H1[q["question"]][0])
    missing = [a for a in dict.fromkeys(subj) if a not in ents]
    gold = missing[0] if missing else None
    pred = WRITER_AIDS[q["question"]]
    t = DEV_GOLD[q["q_id"]]["type"]
    _acc[(t, "n")] += 1
    _acc[(t, "gold_none")] += gold is None
    _acc[(t, "hit")] += (gold is not None and gold in pred) or (gold is None and not pred)
    _name_rows.append({"q_id": q["q_id"], "type": t, "name": WRITER_NAMES[q["question"]],
                       "pred": [TI["title"][a] for a in pred], "gold": TI["title"][gold] if gold is not None else WRITER_NONE})
for t in sorted({k[0] for k in _acc}):
    print("[hop2w-eval] 記事名の正答 %s: %d / %d（正解が「なし」の問題 %d）" % (t, _acc[(t, "hit")], _acc[(t, "n")], _acc[(t, "gold_none")]))
for r in [r for r in _name_rows if r["type"] == "compositional"][:10]:
    print("  例: %s → 書いた名前 %s → 記事 %s / 正解 %s" % (r["q_id"], r["name"], r["pred"], r["gold"]))

# 3) 足さないとき・足したときの根拠の入り方を、同じ資料の選び方で比べる
_saved_sel = (CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS)
HOP2W_RESULTS = {}
try:
    for _K, _P, _C in WRITER_EVAL_SETTINGS:
        CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS = _K, _P, _C
        find_bridges = _FIND_BRIDGES_BASE
        HOP2W_RESULTS[("base", _K)] = _w_eval("記事名の役なし / 資料 %d 件・同じ記事 %d 件まで・%d 字" % (_K, _P, _C))
        find_bridges = find_bridges_with_writer
        HOP2W_RESULTS[("writer", _K)] = _w_eval("記事名の役あり / 資料 %d 件・同じ記事 %d 件まで・%d 字" % (_K, _P, _C))
        _b = {r["q_id"]: r for r in HOP2W_RESULTS[("base", _K)]}
        _w = {r["q_id"]: r for r in HOP2W_RESULTS[("writer", _K)]}
        for _k in ("ctx_all", "ctx_ans"):
            _up = sum(1 for q in _b if _w[q][_k] and not _b[q][_k])
            _dn = sum(1 for q in _b if _b[q][_k] and not _w[q][_k])
            print("    同じ問題の対: %s +%d / -%d" % (_k, _up, _dn))
finally:
    find_bridges = _FIND_BRIDGES_BASE
    CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS = _saved_sel
put_rerank_cache()

_out = os.path.join(LOCAL_DATA, "hop2w_eval.json")
write_json(_out, {"writer_model": WRITER_MODEL, "names": _name_rows,
                  "results": {"%s_k%d" % k: v for k, v in HOP2W_RESULTS.items()}})
hf_put(_out, "dev/hop2w_eval_%s_%s.json" % ((WRITER_MODEL["revision"] or "latest")[:8], time.strftime("%Y%m%d_%H%M")))
print("[hop2w-eval] 終了。find_bridges と資料の選び方を元に戻した")
