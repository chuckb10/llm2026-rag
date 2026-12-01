# [sft7.3 sft-export]（学習データ作成用ノートブックだけのセル。[step7.1] の後に実行。生成モデルは起動しない）
# 学習用の問題ごとに、提出用と同じ検索（run_retrieval）で資料を作り、[step7.1] の answer_prompt で入力の文字列にする。
# 正解は {"answer": 答え, "chunk_id": 答えの根拠のチャンク} の JSON（[step7.2] の制約付き生成と同じ2項目）。
# 根拠のチャンクが資料に入らなかった問題は、資料のうち根拠でない下位のものと差し替えて入れる（根拠のない入力に答えを覚えさせない）。
# 資料の並びは SFT_SHUFFLE_RATIO の割合で混ぜる（差し込んだ例は必ず混ぜる。並び順に頼らず根拠を探すため）。
import hashlib
from huggingface_hub import HfApi
from collections import Counter

if SFT_YES_NO != YES_NO:
    raise ValueError("[sft2.3] の SFT_YES_NO %s と [step7.1] の YES_NO %s が違う" % (SFT_YES_NO, YES_NO))
_missing_q = [r["question"] for r in SFT_ITEMS + QA_ITEMS if r["question"] not in {q["question"] for q in TARGET_QUESTIONS}]
if _missing_q:
    raise RuntimeError("検索の対象（TARGET_QUESTIONS）にない学習用の問題が %d ある。[sft2.4] の後に [step3.1]〜[step5.1] を実行すること" % len(_missing_q))

def _key(r):
    # 問題・正解・根拠が同じものだけを「書き出し済み」とみなす（問題の作り方を変えたときに古い行と混ざらないように）
    return hashlib.sha1(json.dumps([r["question"], r["answer"], int(r["answer_chunk"])], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

def _target(r):
    # 正解の JSON は、未学習のモデルが [step7.2] の制約付き生成で実際に出す書き方に合わせる（検証で確認: 改行と「": "」の空白あり）
    #   {\n"answer": "ワシントン州",\n"chunk_id": 14878\n}
    return '{\n"answer": %s,\n"chunk_id": %d\n}' % (json.dumps(r["answer"], ensure_ascii=False), int(r["answer_chunk"]))

SFT_ALL = SFT_ITEMS + QA_ITEMS
_rx = random.Random(SFT_SEED + 1)
_rx.shuffle(SFT_ALL)
for _i, _r in enumerate(SFT_ALL):
    _r["q_id"] = "sft_%05d" % _i
os.makedirs(RUN_DIR, exist_ok=True)
SFT_OUT_PATH = os.path.join(RUN_DIR, SFT_DATA_FILE)
if SFT_FRESH and os.path.exists(SFT_OUT_PATH):
    os.remove(SFT_OUT_PATH)
    print("[sft-export] 前の学習データを消した（SFT_FRESH = True）")
_want = {_key(r) for r in SFT_ALL}
_done = set()
if os.path.exists(SFT_OUT_PATH):
    with open(SFT_OUT_PATH, encoding="utf-8") as f:
        _old = [json.loads(l) for l in f if l.strip()]
    _old = [r for r in _old if r.get("key") in _want]
    with open(SFT_OUT_PATH, "w", encoding="utf-8") as f:
        for r in _old:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _done = {r["key"] for r in _old}
    print("[sft-export] 書き出し済みの %d 問を再利用して続きから作る" % len(_done))
_stats = Counter()
t0 = time.time()
for _start in range(0, len(SFT_ALL), SFT_EXPORT_BATCH):
    _batch = [r for r in SFT_ALL[_start:_start + SFT_EXPORT_BATCH] if _key(r) not in _done]
    if not _batch:
        continue
    _ctxs = run_retrieval([r["question"] for r in _batch])
    _lines = []
    for _r, _cx in zip(_batch, _ctxs):
        _evid = list(dict.fromkeys(int(c) for c in _r["evidence"]))
        _have = {c["chunk_id"] for c in _cx}
        _missing = [c for c in _evid if c not in _have]
        if _missing:
            _keep = [c for c in _cx if c["chunk_id"] in set(_evid)]
            _others = [c for c in _cx if c["chunk_id"] not in set(_evid)]
            _n_other = max(0, max(len(_cx), len(_evid)) - len(_keep) - len(_missing))
            _cx = _keep + _others[:_n_other] + [_context(c) for c in _missing]
        if _missing or _rx.random() < SFT_SHUFFLE_RATIO:
            _cx = _cx[:]
            _rx.shuffle(_cx)
        if int(_r["answer_chunk"]) not in {c["chunk_id"] for c in _cx}:
            _stats["skip_no_answer_chunk"] += 1
            continue
        _stats[("injected_" if _missing else "retrieved_") + _r["qtype"]] += 1
        _lines.append({"q_id": _r["q_id"], "key": _key(_r), "kind": _r["qtype"], "injected": bool(_missing), "n_ctx": len(_cx),
                       "prompt": answer_prompt(_r["question"], _cx),
                       "target": _target(_r)})
    with open(SFT_OUT_PATH, "a", encoding="utf-8") as f:
        for _l in _lines:
            f.write(json.dumps(_l, ensure_ascii=False) + "\n")
    _done.update(_key(r) for r in _batch)
    if "save_rerank_cache" in globals() and (_start // SFT_EXPORT_BATCH) % 4 == 3:
        save_rerank_cache()   # キャッシュの保存は重いので、4バッチごと
    print("[sft-export] %d / %d 問（%.0f 分）" % (len(_done), len(SFT_ALL), (time.time() - t0) / 60))

with open(SFT_OUT_PATH, encoding="utf-8") as f:
    _rows = [json.loads(l) for l in f if l.strip()]
_kinds = Counter(r["kind"] for r in _rows)
print("[sft-export] 書き出した例 %d（根拠を差し込んだ例 %d）/ 型 %s" % (len(_rows), sum(r["injected"] for r in _rows), dict(_kinds)))
print("  内訳:", dict(_stats))
print("  正解の例:", [r["target"] for r in _rows[:5]])
print("[sft-export] ローカルに保存した:", SFT_OUT_PATH, "（%.1f MB）" % (os.path.getsize(SFT_OUT_PATH) / 1e6))
if HF_USER and HF_WRITE_TOKEN:
    try:
        _api = HfApi(token=HF_WRITE_TOKEN)
        _api.create_repo(SFT_DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
        _c = _api.upload_file(path_or_fileobj=SFT_OUT_PATH, path_in_repo=SFT_DATA_FILE, repo_id=SFT_DATA_REPO, repo_type="dataset")
        SFT_DATA_REVISION = _c.oid
        print("[sft-export] Hugging Face（非公開）に置いた: %s / %s / revision %s（学習用ノートブックの SFT_DATA_REVISION に書く）" % (SFT_DATA_REPO, SFT_DATA_FILE, SFT_DATA_REVISION))
    except Exception as _e:
        print("[sft-export] Hugging Face に置けなかった（%s: %s）。トークン %s の権限は %s。ローカルのファイルは残っているので、左のフォルダからダウンロードしておく"
              % (type(_e).__name__, str(_e)[:200], HF_TOKEN_NAME, HF_TOKEN_ROLE))
else:
    print("[sft-export] HF_USER が空なので Hugging Face には置いていない。ランタイムを削除すると消えるので、左のフォルダからダウンロードしておく")
