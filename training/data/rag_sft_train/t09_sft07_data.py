# [train1.0 sft07-data]（学習用ノートブックの一時セル。[train1.1] の後・[train2.1] の前に実行する。GPU は使わない）
# sft07 の学習データ（2026-11-27）。診断（sft02・190問）で、根拠だけを渡しても
# 合成型の答えの正答は 56.9%（比較型 83.3%）→ 合成型の「答えの細かさ」を直すことに寄せる。
# sft06 のデータ（sft_train_v5_template.jsonl。公開 Q&A #63 の型、根拠は配布チャンクだけ）を、文字の処理だけで組み替える:
#   1段・2段の合成の質問の末尾「は何ですか？」を、答え（導出の値）の形から決めた問い方に変える（コードで固定した規則。答えは変えない）:
#     「1999年3月4日」→「は何年何月何日ですか？」、「1999年3月」→「何年何月」、「1999年」→「何年」、
#     「◯◯県△△市」→「何県何市」、「◯◯都△△区□□町」→「何都何区何町」、「◯◯県」→「何県」（都道府県で始まり、区切りが全部つながるときだけ）。合わないものは元のまま
#   比較（日付）は 400 → T_CMP_DATE 件に減らす（すでに取れている型）。2段の合成は元の言い方と新しい言い方の両方を入れる。
#   検証の190問（JEMHopQA の問題そのまま・資料は配布チャンク）は T_REAL_REPEAT 回、sft02 の学習データは T_V1 件（最短の抜き出しの流儀なので減らす）。
# 質問や答えを人が見て直したり選んだりはしない（規則と乱数の種だけ）。
import json, re, random, os
from collections import Counter
from huggingface_hub import hf_hub_download, HfApi

T7_SRC = ("sft_train_v5_template.jsonl", "57fe5fe88de38229447c5524f935b118c59ce5cf")
T7_FILE = "sft_train_v6_comp.jsonl"
T7_SEED = 11
T7_CMP_DATE = 150
T7_REAL_REPEAT = 2
T7_V1 = 120
_r7 = random.Random(T7_SEED)
_repo7 = HF_USER + "/llm2026-rag-sft-data"
_p7 = hf_hub_download(_repo7, T7_SRC[0], repo_type="dataset", revision=T7_SRC[1], token=HF_WRITE_TOKEN)
with open(_p7, encoding="utf-8") as f:
    _src7 = [json.loads(l) for l in f if l.strip()]
_by7 = {}
for r in _src7:
    k = r.get("kind", "")
    k = "real" if k.startswith("jem_") else ("v1" if not k.startswith("tmpl_") else k)
    _by7.setdefault(k, []).append(r)
_real7 = list({r["q_id"]: r for r in _by7.get("real", [])}.values())
print("[sft07-data] 元のデータ:", {k: len(v) for k, v in _by7.items()}, "/ 検証の190問（重複を除く）", len(_real7))

def _wh(ans):
    a = ans.strip()
    if re.fullmatch(r"\d{3,4}年\d{1,2}月\d{1,2}日", a):
        return "何年何月何日"
    if re.fullmatch(r"\d{3,4}年\d{1,2}月", a):
        return "何年何月"
    if re.fullmatch(r"\d{3,4}年", a):
        return "何年"
    # 住所: 「都道府県」「市区町村」で終わる区切りに分け、全部がつながって元の文字列になるときだけ「何県何市」「何都何区何町」の形にする
    segs = re.findall(r"[^都道府県市区町村\s、。]+(?:都|道|府|県|市|区|町|村)", a)
    if segs and "".join(segs) == a and len(segs) <= 3 and segs[0][-1] in "都道府県":
        return "".join("何" + s[-1] for s in segs)
    return None

def _reword(row):
    # 質問の末尾「は何ですか？」を、答えの形から決めた問い方に変えた行を返す（変えられなければ None）
    q = row["prompt"][len("質問: "):row["prompt"].index("\n")]
    wh = _wh(json.loads(row["target"])["answer"])
    if not wh or not q.endswith("は何ですか？"):
        return None
    q2 = q[:-len("は何ですか？")] + "は%sですか？" % wh
    p2 = row["prompt"].replace("質問: " + q, "質問: " + q2)
    if p2.count("質問: " + q2) != 2:
        return None
    return dict(row, prompt=p2, q_id=row["q_id"] + "_w", kind=row["kind"] + "_w")

_single, _chain = _by7.get("tmpl_single", []), _by7.get("tmpl_chain", [])
_single_w = [x for x in (_reword(r) for r in _single) if x]
_chain_w = [x for x in (_reword(r) for r in _chain) if x]
_single_keep = [r for r in _single if not _reword(r)]          # 言い方を変えられなかった1段は元のまま
_cmp_date = list(_by7.get("tmpl_cmp_date", []))
_r7.shuffle(_cmp_date)
_v1 = list(_by7.get("v1", []))
_r7.shuffle(_v1)
print("[sft07-data] 言い方を変えた: 1段 %d / %d・2段 %d / %d" % (len(_single_w), len(_single), len(_chain_w), len(_chain)))
print("  例:", [x["prompt"][:x["prompt"].index("\n")] + " → " + json.loads(x["target"])["answer"] for x in (_single_w[:2] + _chain_w[:2])])
_mix7 = (_single_w + _single_keep + _chain + _chain_w + _cmp_date[:T7_CMP_DATE] + _by7.get("tmpl_cmp_same", [])
         + _real7 * T7_REAL_REPEAT + _v1[:T7_V1])
_r7.shuffle(_mix7)
_out7 = os.path.join("/content", T7_FILE)
with open(_out7, "w", encoding="utf-8") as f:
    for x in _mix7:
        f.write(json.dumps({k: x[k] for k in ("q_id", "kind", "prompt", "target") if k in x}, ensure_ascii=False) + "\n")
_c7 = HfApi(token=HF_WRITE_TOKEN).upload_file(path_or_fileobj=_out7, path_in_repo=T7_FILE, repo_id=_repo7, repo_type="dataset",
                                               commit_message="sft07 data: %d rows" % len(_mix7))
T7_REVISION = _c7.oid if hasattr(_c7, "oid") else str(_c7).rstrip("/").split("/")[-1]
print("[sft07-data] %d 件 %s" % (len(_mix7), dict(Counter(x.get("kind", "")[:14] for x in _mix7))))
print('[sft07-data] [train1.1] に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"' % (T7_FILE, T7_REVISION))
