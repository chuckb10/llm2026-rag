# [hop2w.1 writer-data]（検証用ノートブックだけのセル。[hop2w.0]・[step5.1] の後に実行する。回答の生成は行わない）
# 記事名の役の学習データを、許可データ JEMHopQA train の derivations（導出）から機械的に作る。
#   入力 = 質問 + 1段目の上位 WRITER_TOP_CHUNKS 件の資料（推論時と同じ検索・リランク）
#   正解 = 導出の主体のうち、質問文に名前が出てこない最初のもの（記事がコーパスにあればその記事名、なければ導出の書き方のまま）。
#          なければ「なし」。名前を書く練習なので、次の記事そのものがコーパスにある必要はない。
# 使わない問題: 検証の問題（[step2.3] の DEV_GOLD = train のうちコーパスで根拠を確かめられた全問）と同じ問題・同じ質問文、
#   検証の問題と JEMHopQA dev（全問）の導出に出てくる記事を1つでも含む問題、最初の導出の主体の記事がコーパスにない問題、
#   正解の名前が1段目の上位 WRITER_TOP_CHUNKS 件の資料に書かれていない問題（WRITER_REQUIRE_IN_CTX。資料から読み取る練習にする）。
# 版1（導出の主体の記事がすべてコーパスにある問題だけ）は 57問・学習23件しか残らなかったので、版2で条件をゆるめた。
# 「なし」の例は全体の WRITER_NONE_MAX まで。問題の1割（qid のハッシュで決める）は学習に使わず、記事名の役の正答率の確認に残す。
# 作ったデータは学習データのデータセット（SFT_DATA_REPO）に置く。rag_sft_train の [train1.1] の SFT_DATA_FILE に書いて学習する。
import random, urllib.request
from collections import Counter

if DEV_SPLIT != "train":
    raise ValueError("[hop2w.1] は DEV_SPLIT = \"train\" で実行する（検証の問題を除くため）")
WRITER_DATA_FILE = "hop2_writer_v2.jsonl"        # 学習用
WRITER_HOLD_FILE = "hop2_writer_v2_hold.jsonl"   # 確認用（学習に使わない）
WRITER_REQUIRE_IN_CTX = True   # 正解の名前（「なし」以外）が資料に書かれている例だけ使う
WRITER_NONE_MAX = 0.3
WRITER_HOLD_MOD = 10       # qid のハッシュを 10 で割った余りが 0 の問題を確認用にする（約1割）
SFT_DATA_REPO = HF_USER + "/llm2026-rag-sft-data"

def _load_jem(split):
    p = os.path.join(LOCAL_DATA, "jemhopqa_%s_ver1.2.json" % split)
    if not os.path.exists(p):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/%s_ver1.2.json" % split, p)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return next(v for v in d.values() if isinstance(v, list)) if isinstance(d, dict) else d

def _title_aid(name):
    return (TITLE_LOOKUP.get(norm_text(name).strip(), []) if isinstance(name, str) else [])[:1]

def _deriv_aids(ex):
    # 導出に出てくる記事（主体と、値のうち記事名になっているもの）
    out = []
    for d in ex.get("derivations") or []:
        for nm in [d[0]] + (d[2] if isinstance(d[2], list) else [d[2]]):
            out.extend(_title_aid(nm))
    return set(out)

_jem_train, _jem_dev = _load_jem("train"), _load_jem("dev")
_dev_ids = set(DEV_GOLD)
_dev_qtext = {norm_text(ex["question"]).strip() for ex in _jem_train if "jem_%s" % ex["qid"] in _dev_ids}
_dev_qtext |= {norm_text(ex["question"]).strip() for ex in _jem_dev}
EXCL_WRITER = set()
for ex in _jem_train:
    if "jem_%s" % ex["qid"] in _dev_ids:
        EXCL_WRITER |= _deriv_aids(ex)
for ex in _jem_dev:
    EXCL_WRITER |= _deriv_aids(ex)
print("[hop2w-data] JEMHopQA train %d 問・dev %d 問 / 検証の問題 %d / 除く記事 %d"
      % (len(_jem_train), len(_jem_dev), len(_dev_ids), len(EXCL_WRITER)))

_rows, _skip = [], Counter()
for ex in _jem_train:
    if "jem_%s" % ex["qid"] in _dev_ids:
        _skip["検証の問題"] += 1
        continue
    if norm_text(ex["question"]).strip() in _dev_qtext:
        _skip["検証と同じ質問文"] += 1
        continue
    _derivs = [d for d in (ex.get("derivations") or []) if isinstance(d[0], str) and d[0].strip()]
    if not _derivs or not _title_aid(_derivs[0][0]):
        _skip["最初の導出の主体の記事がコーパスにない"] += 1
        continue
    if _deriv_aids(ex) & EXCL_WRITER:
        _skip["検証の記事と重なる"] += 1
        continue
    _names = []
    for d in _derivs:
        _a = _title_aid(d[0])
        _names.append(TI["title"][_a[0]] if _a else d[0].strip())
    _rows.append({"qid": str(ex["qid"]), "question": ex["question"], "type": ex.get("type"),
                  "names": list(dict.fromkeys(_names))})
print("[hop2w-data] 使う問題 %d / 除いた問題 %s / 型 %s" % (len(_rows), dict(_skip), dict(Counter(r["type"] for r in _rows))))

# 1段目の検索（推論時と同じ）。埋め込みの検索をしていない質問は足してから
_qs = list(dict.fromkeys(r["question"] for r in _rows))
add_dense_queries(_qs)
_H1 = hop1_ranked(_qs, "記事名の役の学習データ（1段目）")
put_rerank_cache()

_items = []
for r in _rows:
    _ents, _ranked = _H1[r["question"]]
    _ent_titles = {norm_text(TI["title"][a]).strip() for a in _ents}
    _qn = norm_text(r["question"])
    _missing = [nm for nm in r["names"] if norm_text(nm).strip() not in _ent_titles and norm_text(nm).strip() not in _qn]
    _target = _missing[0] if _missing else WRITER_NONE
    _top = _ranked[:WRITER_TOP_CHUNKS]
    _key = norm_text(_target).strip()
    _in_ctx = _target != WRITER_NONE and any(_key in norm_text(chunk_of(c)["title"] + "\n" + chunk_of(c)["text"]) for c in _top)
    _hold = int(hashlib.md5(r["qid"].encode()).hexdigest(), 16) % WRITER_HOLD_MOD == 0
    _items.append({"prompt": writer_prompt(r["question"], _top), "target": _target,
                   "kind": "hop2w_none" if _target == WRITER_NONE else "hop2w_" + str(r["type"]),
                   "qid": r["qid"], "question": r["question"], "in_ctx": _in_ctx, "hold": _hold})

_some_all = [x for x in _items if x["target"] != WRITER_NONE]
_some = [x for x in _some_all if x["in_ctx"] or not WRITER_REQUIRE_IN_CTX]
_none = [x for x in _items if x["target"] == WRITER_NONE]
print("[hop2w-data] 「なし」以外 %d 問のうち、正解の名前が資料にある %d 問を使う" % (len(_some_all), len(_some)))
_cap = int(WRITER_NONE_MAX / (1 - WRITER_NONE_MAX) * len(_some))
random.Random(0).shuffle(_none)
_items = _some + _none[:_cap]
_train = [x for x in _items if not x["hold"]]
_hold = [x for x in _items if x["hold"]]
print("[hop2w-data] 例 %d（「なし」%d → %d に制限）/ 学習 %d・確認 %d / 型 %s"
      % (len(_items), len(_none), min(len(_none), _cap), len(_train), len(_hold), dict(Counter(x["kind"] for x in _items))))
print("[hop2w-data] 正解の名前が1段目の上位 %d 件の資料に書かれている割合: %.1f%%（「なし」以外 %d 問）"
      % (WRITER_TOP_CHUNKS, 100.0 * sum(x["in_ctx"] for x in _some_all) / max(1, len(_some_all)), len(_some_all)))
for x in _some[:8]:
    print("  例: %s → %s（資料にある: %s）" % (x["question"], x["target"], x["in_ctx"]))

WRITER_DATA_REVISION = None
for _name, _rows_out in ((WRITER_DATA_FILE, _train), (WRITER_HOLD_FILE, _hold)):
    _p = os.path.join(LOCAL_DATA, _name)
    with open(_p, "w", encoding="utf-8") as f:
        for x in _rows_out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    _oid = hf_put(_p, _name, repo=SFT_DATA_REPO, msg="hop2 writer data %s (%d)" % (_name, len(_rows_out)))
    if _name == WRITER_DATA_FILE:
        WRITER_DATA_REVISION = _oid
print('[hop2w-data] rag_sft_train の [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"'
      % (WRITER_DATA_FILE, WRITER_DATA_REVISION))
