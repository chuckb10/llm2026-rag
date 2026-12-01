# [train1.0b sft08-merge]（学習用ノートブックの一時セル。[train1.1] の後・[train2.1] の前に実行する。GPU は使わない）
# sft08 の学習データ = rag_sft_data で作った規則の問題（sft_train_v7_rule2.jsonl。合成型の2段を多め）
#                    ＋ sft07 のデータ（sft_train_v6_comp.jsonl。#63 の型・答えの形に合わせた問い方・検証の190問×2・v1 120）。
# 重複（同じ prompt）は1つにまとめ、乱数の種で混ぜて sft_train_v8_big.jsonl として置く。中身を人が見て選ぶことはしない。
import json, random
from collections import Counter
from huggingface_hub import hf_hub_download, HfApi

M8_RULE = ("sft_train_v7_rule2.jsonl", "593e787abed08fcc572fa780264ce4926ee1dc87")    # rag_sft_data の [sft7.3] が置いたもの（2026-11-27 19:40、2,121件）
M8_COMP = ("sft_train_v6_comp.jsonl", "37d6985508441143d1b90a8ec7ebbf71684f6660")
M8_FILE = "sft_train_v8_big.jsonl"
M8_SEED = 13
_repo8 = HF_USER + "/llm2026-rag-sft-data"

def _m8_read(fname, rev):
    p = hf_hub_download(_repo8, fname, repo_type="dataset", revision=rev, token=HF_WRITE_TOKEN)
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

_rule8, _comp8 = _m8_read(*M8_RULE), _m8_read(*M8_COMP)
_keys8 = ("q_id", "kind", "prompt", "target")
_mix8 = [{x: r[x] for x in _keys8 if x in r} for r in _comp8]   # sft07 のデータは重ねも含めてそのまま（190問×2 は意図した重ね）
_seen8 = {r["prompt"] for r in _comp8}
_dup8 = 0
for r in _rule8:   # 規則の問題は、同じ prompt がすでにあれば除く
    if r["prompt"] in _seen8:
        _dup8 += 1
        continue
    _seen8.add(r["prompt"])
    _mix8.append({x: r[x] for x in _keys8 if x in r})
print("[sft08-merge] 重複で除いた規則の問題:", _dup8)
random.Random(M8_SEED).shuffle(_mix8)
_out8 = "/content/" + M8_FILE
with open(_out8, "w", encoding="utf-8") as f:
    for x in _mix8:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
_c8 = HfApi(token=HF_WRITE_TOKEN).upload_file(path_or_fileobj=_out8, path_in_repo=M8_FILE, repo_id=_repo8, repo_type="dataset",
                                               commit_message="sft08 data: %d rule2 + %d comp" % (len(_rule8), len(_comp8)))
M8_REVISION = _c8.oid
print("[sft08-merge] 規則の問題 %d・sft07 のデータ %d → %d 件" % (len(_rule8), len(_comp8), len(_mix8)))
print("  型:", dict(Counter(str(x.get("kind", ""))[:12] for x in _mix8).most_common(14)))
print('[sft08-merge] [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"' % (M8_FILE, M8_REVISION))
