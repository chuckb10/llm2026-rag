# [hop2w.13 jem-sft-data]（検証用ノートブックだけのセル。資料の選び方を決めた後・[step7.2] の前に実行する）
# 回答のモデルの追加学習（sft04）のデータを作る（検証の JEMHopQA 190問も学習に入れる）。
#   JEMHopQA（許可データ）の検証の190問: 推論時と同じ検索（記事名の役＋imp007 の選び方。JEM_SELECT で上書き）で資料を作り、
#     [step7.1] と同じ固定プロンプトの入力にする。正解は JEMHopQA の答え（はい/いいえは YES_NO の表記）と、答えを含む根拠のチャンク。
#     根拠が資料に入らなかった問題は、根拠でない下位の資料と差し替えて入れ、並びを混ぜる（rag_sft_data の [sft7.3] と同じ）。
#   これを JEM_REPEAT 回重ね、sft02 の学習データ（sft_train_v1.jsonl）から JEM_MIX_V1 件を同じ乱数で選んで混ぜる（元の力を保つため）。
# 作ったデータは学習データのデータセットに sft_train_v3_jem.jsonl として置く。rag_sft_train で sft02 から追加学習する。
import random
JEM_SELECT = {"CONTEXT_TOP_K": 8, "MAX_PER_TITLE": 3, "MAX_CONTEXT_CHARS": 6000, "COVER_MIN_SCORE": 0.0}
JEM_REPEAT = 3
JEM_MIX_V1 = 900
JEM_FILE = "sft_train_v3_jem.jsonl"
JEM_SEED = 0

_keys6 = ("CONTEXT_TOP_K", "MAX_PER_TITLE", "MAX_CONTEXT_CHARS", "COVER_LEAD", "COVER_MAX_ENTITIES", "COVER_MIN_SCORE")
_saved6 = {k: globals()[k] for k in _keys6}
try:
    find_bridges = find_bridges_with_writer
    select_contexts = select_contexts_cover_writer
    globals().update(JEM_SELECT)
    _cxj = run_retrieval([q["question"] for q in TARGET_QUESTIONS])
finally:
    find_bridges = _FIND_BRIDGES_BASE
    select_contexts = _SELECT_BASE
    globals().update(_saved6)

def _jem_target(answer, cid):
    a = str(answer).strip()
    if a.upper() in ("YES", "NO"):
        a = YES_NO[0] if a.upper() == "YES" else YES_NO[1]
    return '{\n"answer": %s,\n"chunk_id": %d\n}' % (json.dumps(a, ensure_ascii=False), int(cid))

_rj = random.Random(JEM_SEED)
_jem_lines, _inj = [], 0
for q, cx in zip(TARGET_QUESTIONS, _cxj):
    g = DEV_GOLD[q["q_id"]]
    evid = list(dict.fromkeys(c for h in g["hops"] for c in h))
    have = {c["chunk_id"] for c in cx}
    # 各導出から1つずつ根拠を選ぶ（答えを含むものを優先）。資料に入っていないものは差し込む
    need = []
    for h in g["hops"]:
        pick = next((c for c in h if c in have and c in g["answer_chunks"]), None) or next((c for c in h if c in have), None) \
               or next((c for c in h if c in g["answer_chunks"]), h[0])
        if pick not in need:
            need.append(pick)
    missing = [c for c in need if c not in have]
    if missing:
        _inj += 1
        keep = [c for c in cx if c["chunk_id"] in set(evid)]
        others = [c for c in cx if c["chunk_id"] not in set(evid)]
        n_other = max(0, len(cx) - len(keep) - len(missing))
        cx = keep + others[:n_other] + [_context(c) for c in missing]
        cx = cx[:]
        _rj.shuffle(cx)
    ids = [c["chunk_id"] for c in cx]
    ans_cid = next((c for c in ids if c in g["answer_chunks"]), None) or next((c for c in ids if c in set(evid)), None)
    if ans_cid is None:
        continue
    _jem_lines.append({"q_id": q["q_id"], "kind": "jem_" + str(g["type"]), "injected": bool(missing), "n_ctx": len(cx),
                       "prompt": answer_prompt_fixed(q["question"], cx), "target": _jem_target(g["answer"], ans_cid)})
print("[jem-sft] JEMHopQA の検証の問題 %d → 学習の例 %d（根拠を差し込んだ例 %d）" % (len(TARGET_QUESTIONS), len(_jem_lines), _inj))
print("  正解の例:", [x["target"].replace("\n", "") for x in _jem_lines[:3]])

_pv1 = hf_hub_download(SFT_DATA_REPO if "SFT_DATA_REPO" in globals() else HF_USER + "/llm2026-rag-sft-data", "sft_train_v1.jsonl",
                       repo_type="dataset", revision="b80fbb85c3f8f7f18b9b847072b9b9dcb6aec145", token=HF_WRITE_TOKEN)
with open(_pv1, encoding="utf-8") as f:
    _v1 = [json.loads(l) for l in f if l.strip()]
_rj.shuffle(_v1)
_mix = _v1[:JEM_MIX_V1] + _jem_lines * JEM_REPEAT
_rj.shuffle(_mix)
_pj = os.path.join(LOCAL_DATA, JEM_FILE)
with open(_pj, "w", encoding="utf-8") as f:
    for x in _mix:
        f.write(json.dumps({k: x[k] for k in ("q_id", "kind", "prompt", "target") if k in x}, ensure_ascii=False) + "\n")
JEM_REVISION = hf_put(_pj, JEM_FILE, repo=HF_USER + "/llm2026-rag-sft-data", msg="sft04 data: %d jem x%d + %d v1" % (len(_jem_lines), JEM_REPEAT, JEM_MIX_V1))
print('[jem-sft] %d 件（JEMHopQA %d × %d・v1 %d）。rag_sft_train の [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"'
      % (len(_mix), len(_jem_lines), JEM_REPEAT, JEM_MIX_V1, JEM_FILE, JEM_REVISION))
