# [hop2w.5 select-compare]（検証用ノートブックだけのセル。[hop2w.2] の後に実行する。回答の生成は行わない）
# 記事名の役を使ったとき、上位20件には根拠が全部入るのに、資料（CONTEXT_TOP_K 件）を選ぶ段階で落ちる問題が多い
# （11/25: 合成型 all@20 86.2% に対して ctx_all 63.8%）。資料の選び方を変えて、根拠が全部入る割合を比べる。
#   cover_writer: 記事名の役が書いた記事を「質問に出てくる記事」と同じ扱いにし、[step5.1] の COVER_QUESTION_ENTITIES の仕組みで
#                 その記事の最良チャンクを先に確保する（質問の記事が1つでも、書いた記事と合わせて2つになれば働く）
# リランクのスコアは保存済みのものを使う（新しい組が出たときだけ計算する）。
if "_SELECT_BASE" not in globals():
    _SELECT_BASE = select_contexts   # [step5.1] の資料の選び方（1回だけ保存）

def select_contexts_cover_writer(st):
    extra = [a for a in WRITER_AIDS.get(st["question"], []) if a not in st["entities"]]
    if not extra:
        return _SELECT_BASE(st)
    return _SELECT_BASE(dict(st, entities=list(st["entities"]) + extra))

SELECT_VARIANTS = [
    ("k8", False, (8, 2, 6000)),
    ("k8+cover", True, (8, 2, 6000)),
    ("k10+cover", True, (10, 2, 7500)),
    ("k12p3+cover", True, (12, 3, 7500)),
]
_saved_sel = (CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS)
SELECT_RESULTS = {}
try:
    find_bridges = find_bridges_with_writer
    for _name, _cover, (_K, _P, _C) in SELECT_VARIANTS:
        CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS = _K, _P, _C
        select_contexts = select_contexts_cover_writer if _cover else _SELECT_BASE
        _rows = _w_eval("記事名の役あり / %s（資料 %d 件・同じ記事 %d 件まで・%d 字）" % (_name, _K, _P, _C))
        SELECT_RESULTS[_name] = _rows
        _chars = [sum(len(chunk_of(c)["text"]) for c in r["ctx"]) for r in _rows]
        print("    資料の本文 平均 %.0f 字・最大 %d 字" % (sum(_chars) / len(_chars), max(_chars)))
    _b = {r["q_id"]: r for r in SELECT_RESULTS["k8"]}
    for _name in list(SELECT_RESULTS)[1:]:
        _w = {r["q_id"]: r for r in SELECT_RESULTS[_name]}
        print("[select] k8 → %s: ctx_all +%d/-%d・ctx_ans +%d/-%d" % (
            _name, sum(1 for q in _b if _w[q]["ctx_all"] and not _b[q]["ctx_all"]), sum(1 for q in _b if _b[q]["ctx_all"] and not _w[q]["ctx_all"]),
            sum(1 for q in _b if _w[q]["ctx_ans"] and not _b[q]["ctx_ans"]), sum(1 for q in _b if _b[q]["ctx_ans"] and not _w[q]["ctx_ans"])))
finally:
    find_bridges = _FIND_BRIDGES_BASE
    select_contexts = _SELECT_BASE
    CONTEXT_TOP_K, MAX_PER_TITLE, MAX_CONTEXT_CHARS = _saved_sel
_out = os.path.join(LOCAL_DATA, "hop2w_select.json")
write_json(_out, SELECT_RESULTS)
hf_put(_out, "dev/hop2w_select_%s.json" % time.strftime("%Y%m%d_%H%M"))
print("[select] 終了。find_bridges・select_contexts・資料の選び方を元に戻した")
