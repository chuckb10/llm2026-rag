# [hop2w.1b writer-data-synth]（検証用ノートブックだけのセル。[hop2w.1] の後に実行する。回答の生成は行わない）
# 記事名の役の学習データに、sft02 の学習データ（sft_train_v1.jsonl）のうち規則で作った2ホップの問題を足す（版3）。
#   twohop_awqa（auto-wiki-qa の2問の連結）・bridge_*（記事Aの先頭チャンクの関係から記事Bをたどる問題）は、
#   答えの根拠のチャンク（正解の chunk_id）が記事Bのチャンクなので、その記事名を「次に調べる記事」の正解にする。
#   それ以外の型（1ホップ・1段の関係・比較など）から WRITER_SYNTH_NONE 問を「なし」の例として足す（全体の WRITER_NONE_MAX まで）。
# これらの問題は、JEMHopQA（train・dev の全問）の導出に出てくる記事を除いて作られている（rag_sft_data の [sft2.4]）。
# 入力は [hop2w.1] と同じく、推論時と同じ検索の1段目の上位 WRITER_TOP_CHUNKS 件（学習データに入っている資料は使わない）。
# 正解の名前が資料に書かれていない例は使わない（WRITER_REQUIRE_IN_CTX）。
import random
from collections import Counter

WRITER_V3_FILE = "hop2_writer_v3.jsonl"
WRITER_V3_HOLD = "hop2_writer_v3_hold.jsonl"
WRITER_SYNTH_SRC = ("sft_train_v1.jsonl", "b80fbb85c3f8f7f18b9b847072b9b9dcb6aec145")
WRITER_SYNTH_MAX = 900      # 足す2ホップの問題の最大数（リランクの時間を抑える）
WRITER_SYNTH_NONE = 250     # 「なし」の候補として検索する問題の数

_p = hf_hub_download(SFT_DATA_REPO, WRITER_SYNTH_SRC[0], repo_type="dataset", revision=WRITER_SYNTH_SRC[1], token=HF_WRITE_TOKEN)
with open(_p, encoding="utf-8") as f:
    _src = [json.loads(l) for l in f if l.strip()]

def _q_of(prompt):
    head = prompt.split("\n\n資料:")[0]
    return head[len("質問: "):].strip() if head.startswith("質問: ") else None

_rs = random.Random(1)
_two = [r for r in _src if str(r.get("kind", "")).startswith(("twohop", "bridge"))]
_oth = [r for r in _src if not str(r.get("kind", "")).startswith(("twohop", "bridge"))]
_rs.shuffle(_two); _rs.shuffle(_oth)
_cand = []
for r in _two[:WRITER_SYNTH_MAX]:
    q = _q_of(r["prompt"])
    try:
        b = chunk_of(int(json.loads(r["target"])["chunk_id"]))["title"]
    except Exception:
        continue
    if q and b and norm_text(b).strip() not in norm_text(q):
        _cand.append({"qid": "synth_" + r["q_id"], "question": q, "target": b, "kind": "hop2w_synth_" + r["kind"].split("_")[0]})
for r in _oth[:WRITER_SYNTH_NONE]:
    q = _q_of(r["prompt"])
    if q:
        _cand.append({"qid": "synth_" + r["q_id"], "question": q, "target": WRITER_NONE, "kind": "hop2w_none"})
print("[hop2w-synth] sft_train_v1 %d 行 → 2ホップ %d・その他 %d → 候補 %d（%s）"
      % (len(_src), len(_two), len(_oth), len(_cand), dict(Counter(x["kind"] for x in _cand))))

_qs3 = list(dict.fromkeys(x["question"] for x in _cand))
add_dense_queries(_qs3)
_H1s = hop1_ranked(_qs3, "記事名の役の合成データ（1段目）")
put_rerank_cache()

_syn = []
for x in _cand:
    _ents, _ranked = _H1s[x["question"]]
    _top = _ranked[:WRITER_TOP_CHUNKS]
    _in = x["target"] != WRITER_NONE and any(norm_text(x["target"]).strip() in norm_text(chunk_of(c)["title"] + "\n" + chunk_of(c)["text"]) for c in _top)
    if x["target"] != WRITER_NONE and WRITER_REQUIRE_IN_CTX and not _in:
        continue
    _is_hold = int(hashlib.md5(x["qid"].encode()).hexdigest(), 16) % WRITER_HOLD_MOD == 0
    _syn.append({"prompt": writer_prompt(x["question"], _top), "target": x["target"], "kind": x["kind"],
                 "qid": x["qid"], "question": x["question"], "in_ctx": _in, "hold": _is_hold})
_n_two = sum(1 for x in _cand if x["target"] != WRITER_NONE)
_syn_some = [x for x in _syn if x["target"] != WRITER_NONE]
print("[hop2w-synth] 2ホップ %d 問のうち、正解の名前が1段目の上位 %d 件に書かれている %d 問を使う"
      % (_n_two, WRITER_TOP_CHUNKS, len(_syn_some)))

# 版2（JEMHopQA。[hop2w.1] の _train・_hold）と合わせ、「なし」を全体の WRITER_NONE_MAX までにする
if not (isinstance(_train, list) and isinstance(_hold, list)):
    raise RuntimeError("[hop2w.1] の _train・_hold（版2の例のリスト）がない。[hop2w.1] を先に実行する")
_all_some = [x for x in _train + _hold if x["target"] != WRITER_NONE] + _syn_some
_all_none = [x for x in _train + _hold if x["target"] == WRITER_NONE] + [x for x in _syn if x["target"] == WRITER_NONE]
_rs.shuffle(_all_none)
_cap3 = int(WRITER_NONE_MAX / (1 - WRITER_NONE_MAX) * len(_all_some))
_all = _all_some + _all_none[:_cap3]
_train3 = [x for x in _all if not x["hold"]]
_hold3 = [x for x in _all if x["hold"]]
print("[hop2w-synth] 版3: 例 %d（「なし」%d）/ 学習 %d・確認 %d / 型 %s"
      % (len(_all), min(len(_all_none), _cap3), len(_train3), len(_hold3), dict(Counter(x["kind"] for x in _all))))
for x in _syn_some[:6]:
    print("  例: %s → %s" % (x["question"], x["target"]))

WRITER_DATA_REVISION = None
for _name, _rows_out in ((WRITER_V3_FILE, _train3), (WRITER_V3_HOLD, _hold3)):
    _pp = os.path.join(LOCAL_DATA, _name)
    with open(_pp, "w", encoding="utf-8") as f:
        for x in _rows_out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    _oid = hf_put(_pp, _name, repo=SFT_DATA_REPO, msg="hop2 writer data %s (%d)" % (_name, len(_rows_out)))
    if _name == WRITER_V3_FILE:
        WRITER_DATA_REVISION = _oid
print('[hop2w-synth] rag_sft_train の [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"'
      % (WRITER_V3_FILE, WRITER_DATA_REVISION))
