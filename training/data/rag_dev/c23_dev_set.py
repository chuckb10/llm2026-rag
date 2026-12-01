# [step2.3 dev-set]
# DEV_MODE のときだけ実行する。許可データ JEMHopQA（https://github.com/aiishii/JEMHopQA, CC BY-SA 4.0）から
# 検証用の質問と正解を作り、TARGET_QUESTIONS を差し替える。本番（DEV_MODE = False）では何もしない。
# 採否は機械的な規則だけで決める: 将来答えが変わる問題（time_dependent）を除き、導出の主体がすべて配布チャンクの記事にあり、
# 各導出の値がその記事のチャンクに書かれている問題だけを使う（運営推奨の「配布コーパスに答えがある行への絞り込み」）。
# DEV_MATCH = "loose" のときは、値と本文の書き方の違い（括弧の補足・空白・区切り記号・桁区切り）を無視して照合する。
# 文字列の完全一致で通った問題は match="exact"、書き方の違いを無視して初めて通った問題は match="loose" と記録する。
DEV_GOLD = {}
if DEV_MODE:
    import random, urllib.request
    _jem_url = "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/%s_ver1.2.json" % DEV_SPLIT
    _jem_path = os.path.join(LOCAL_DATA, "jemhopqa_%s_ver1.2.json" % DEV_SPLIT)
    if not os.path.exists(_jem_path):
        urllib.request.urlretrieve(_jem_url, _jem_path)
    with open(_jem_path, encoding="utf-8") as f:
        _jem = json.load(f)
    if isinstance(_jem, dict):  # 念のため {"data": [...]} の形にも対応する
        _jem = next(v for v in _jem.values() if isinstance(v, list))

    def canon_text(s, drop_paren=True):
        # 書き方の違いを無視する照合用: NFKC・小文字化に加え、空白・区切り記号・桁区切りを除く。
        # drop_paren=True なら括弧の補足（和暦・読みなど。入れ子の内側だけ）も除く
        s = norm_text(s)
        if drop_paren:
            s = re.sub(r"\([^()]*\)|（[^（）]*）", "", s)
        return re.sub(r"[\s・=\-‐–—－,、。「」『』\"'“”]", "", s)

    def canon_variants(s):
        # 括弧を除いた形と除かない形の両方（括弧の中に事実が書かれている場合に備える）
        return {x for x in (canon_text(s, True), canon_text(s, False)) if len(x) >= 2}

    def evidence_chunks(subject, values, loose=False):
        # subject の記事（完全一致、なければ別名の先頭）のチャンクのうち、values のいずれかを含むもの
        vals = [norm_text(v).strip() for v in values if isinstance(v, str) and v.strip()]
        lvals = set().union(*[canon_variants(v) for v in values if isinstance(v, str)]) if loose else set()
        aids = TITLE_LOOKUP.get(norm_text(subject).strip(), [])[:1]
        out = []
        for aid in aids:
            for c in get_chunks(TI["cids"][aid].tolist()):
                body = norm_text(c["title"] + "\n" + c["text"])
                if any(v in body for v in vals) or (lvals and any(v in b for b in canon_variants(body) for v in lvals)):
                    out.append(int(c["chunk_id"]))
        return out

    _order = list(range(len(_jem)))
    if DEV_SPLIT == "train":
        random.Random(DEV_SEED).shuffle(_order)
    _limit = DEV_SAMPLE if DEV_SPLIT == "train" else len(_jem)
    _tried = _time_dep = 0
    TARGET_QUESTIONS = []
    for _i in _order:
        if len(TARGET_QUESTIONS) >= _limit:
            break
        _ex = _jem[_i]
        if _ex.get("time_dependent"):
            _time_dep += 1
            continue
        _tried += 1
        _match = "exact"
        _hops = []
        for _d in _ex.get("derivations") or []:
            _vals = _d[2] if isinstance(_d[2], list) else [_d[2]]
            _hops.append(evidence_chunks(_d[0], _vals))
        if _hops and not all(_hops) and DEV_MATCH == "loose":
            _match = "loose"
            _hops = []
            for _d in _ex.get("derivations") or []:
                _vals = _d[2] if isinstance(_d[2], list) else [_d[2]]
                _hops.append(evidence_chunks(_d[0], _vals, loose=True))
        if not _hops or not all(_hops):
            continue
        _answer = str(_ex["answer"])
        _evid = sorted(set(c for h in _hops for c in h))
        if _answer.strip().upper() in ("YES", "NO"):
            _ans_chunks = _evid  # はい/いいえ型は、どの導出の根拠も正解の根拠とみなす
        else:
            _a, _la = norm_text(_answer).strip(), canon_variants(_answer)
            _ans_chunks = [c for c, x in zip(_evid, get_chunks(_evid))
                           if (_a and _a in norm_text(x["title"] + "\n" + x["text"]))
                           or any(v in b for b in canon_variants(x["title"] + "\n" + x["text"]) for v in _la)] or list(_hops[-1])
        _qid = "jem_%s" % _ex["qid"]
        TARGET_QUESTIONS.append({"q_id": _qid, "question": _ex["question"]})
        DEV_GOLD[_qid] = {"answer": _answer, "type": _ex.get("type"), "hops": _hops, "answer_chunks": _ans_chunks,
                          "match": _match}
    TARGET_QUESTIONS = TARGET_QUESTIONS[:QUESTION_LIMIT]
    DEV_GOLD = {q["q_id"]: DEV_GOLD[q["q_id"]] for q in TARGET_QUESTIONS}
    _types, _matches = {}, {}
    for _g in DEV_GOLD.values():
        _types[_g["type"]] = _types.get(_g["type"], 0) + 1
        _matches[_g["match"]] = _matches.get(_g["match"], 0) + 1
    print("[dev-set] JEMHopQA %s: time_dependent を除いて %d 問を確認し、%d 問を使う %s / 照合 %s"
          % (DEV_SPLIT, _tried, len(TARGET_QUESTIONS), _types, _matches))
else:
    print("[dev-set] 本番モード: 検証セットは使わない")
