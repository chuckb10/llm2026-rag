# [hop2w.5 writer-eval]（rag_sft_train ノートブックの一時セル。[train4.1] の後・[train5.1] の前に実行する。hop2w02 の学習のときだけ使う）
# 確認用（[hop2w.4 writer-data-v4] が分けた hop2_writer_v4_hold.jsonl）で、「次に調べる記事の名前」の正答率を hop2w01 と hop2w02 で比べる。
#   hop2w02 = メモリにある LoRA つきの model（[train4.1] の学習の最後の状態）
#   hop2w01 = 同じ model の LoRA を切ったもの（[train1.1] の起点が hop2w01 のとき。起点が別のモデルなら、hop2w01 を別に読み込む）
# 書かせ方は提出用ノートブックの [step5.2]（c52_hop2_writer.rep_fix.py）と同じ: チャットテンプレート（enable_thinking=False）・貪欲法・最大 32 トークン・
# 1行目だけ取り、前後の括弧と句読点を落とす。プロンプトは推論時と同じ2回並べた形（X5_REPEATS の先頭）と、学習と同じ1回の形の両方で測る。
# 正答の数え方（rag_dev の [hop2w.2] は書いた名前を記事に直して比べるが、このノートブックには記事名の表がないので文字で比べる）:
#   一致     : 書いた名前と正解の記事名が、正規化（NFKC・空白を除く・小文字）して同じ
#   含む     : 一致、または書いた名前の中に正解の記事名が入っている（推論時の writer_aids は、完全一致しないとき名前の中の記事名を拾う）
#   「なし」 : 正解が「なし」の行は、「なし」と書けば正答
# 読み方の注意:
#   ・「足した2段」（このセッションの版4 で足した行）は記事単位で分けてあり、hop2w01 も hop2w02 も学習していない。ただし入力は「最終の検索結果から
#     答えの記事を外したもの」で、推論時の1段目そのものではない。学習で足した行と同じ作り方なので、hop2w02 に有利に出る
#   ・「版3 の確認用」は入力が推論時と同じ1段目で、どちらも学習していない（件数は少ない）。ここで hop2w02 が下がっていないことを先に見る
#   ・seen01 の行（版3 の学習用から確認用に移した行）は hop2w01 が学習済みなので、比べる数字には入れず、参考として別に出す
#   ・ここでの正答率は「名前を書けるか」の確認で、本番の上がり幅の予測ではない（検証の190問の正答 44/58 とも別の問題）
import unicodedata
from collections import Counter
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForImageTextToText

X5_HOLD_FILE = "hop2_writer_v4_hold.jsonl"
X5_HOLD_REVISION = SFT_DATA_REVISION     # 学習データと同じコミット（[hop2w.4] は2つのファイルを1つのコミットで置く）。None なら最新
X5_HOP2W01 = {"model": HF_USER + "/qwen3.5-0.8b-rag-hop2", "revision": "22e5824218e6f161254084a2c8ed1b5f9666b450"}
X5_REPEATS = (2, 1)      # プロンプトを並べる回数。先頭が推論時の形（[step5.2] の WRITER_PROMPT_REPEAT = 2）
X5_BATCH = 8             # 提出用ノートブックの WRITER_BATCH と同じ
X5_MAX_NEW = 32          # 提出用ノートブックの WRITER_MAX_NEW と同じ
WRITER_NONE = "なし"

_local = os.path.join("/content", X5_HOLD_FILE)
if os.path.exists(_local):
    _x5_path = _local
    print("[writer-eval] /content の確認用を使う:", _local)
else:
    _x5_path = hf_hub_download(SFT_DATA_REPO, X5_HOLD_FILE, repo_type="dataset", revision=X5_HOLD_REVISION, token=HF_WRITE_TOKEN)
with open(_x5_path, encoding="utf-8") as f:
    _x5_rows = [json.loads(l) for l in f if l.strip()]

def _x5_norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()

def _x5_group(r):
    if r.get("seen01"):
        return "参考: hop2w01 が学習済みの行"
    if r["target"] == WRITER_NONE:
        return "「なし」"
    return "版3 の確認用（推論時と同じ1段目の入力）" if r.get("src") == "v3_hold" else "足した2段（記事単位で分けた）"

# 左詰めの埋め草でまとめて書かせる（推論時と同じ）。[train2.1] の tokenizer は学習用なので、別に読み込む
_x5_tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left", token=HF_WRITE_TOKEN)

@torch.inference_mode()
def _x5_write(lm, rows, rep, label):
    # 戻り値: 行ごとの書いた名前。長さの近いものをまとめて、埋め草を少なくする
    t0 = time.time()
    prompts = [_x5_tok.apply_chat_template([{"role": "user", "content": "\n\n".join([r["prompt"]] * rep)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for r in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    names = [None] * len(rows)
    for s in range(0, len(order), X5_BATCH):
        idx = order[s:s + X5_BATCH]
        enc = _x5_tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            out = lm.generate(**enc, max_new_tokens=X5_MAX_NEW, do_sample=False, use_cache=True)
        for j, seq in zip(idx, out):
            txt = _x5_tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
            names[j] = re.sub(r"^[「『\"'（(]+|[」』\"'）)。、．.]+$", "", txt).strip()
    print("  [writer-eval] %s・プロンプト %d 回: %d 行（%.0f s）" % (label, rep, len(rows), time.time() - t0))
    return names

def _x5_judge(name, target):
    # 戻り値: (一致, 含む)
    n, t = _x5_norm(name), _x5_norm(target)
    if target == WRITER_NONE:
        return n == t, n == t
    return n == t, bool(t) and t in n

_x5_was_training = model.training
model.eval()
_x5_same_base = (BASE_MODEL == X5_HOP2W01["model"] and BASE_REVISION == X5_HOP2W01["revision"])
X5_NAMES = {}   # (モデル, 回数) → 行ごとの書いた名前
try:
    for _rep in X5_REPEATS:
        X5_NAMES[("hop2w02", _rep)] = _x5_write(model, _x5_rows, _rep, "hop2w02（LoRA あり）")
    if _x5_same_base:
        # 起点が hop2w01 なので、LoRA を切った model が hop2w01 そのもの（重みは float32 で読み、計算は AMP_DTYPE。推論時は float16 で読む）
        with model.disable_adapter():
            for _rep in X5_REPEATS:
                X5_NAMES[("hop2w01", _rep)] = _x5_write(model, _x5_rows, _rep, "hop2w01（LoRA を切った起点）")
    else:
        print("[writer-eval] [train1.1] の起点が hop2w01 でないので、hop2w01 を別に読み込む（float16）")
        _x5_lm = AutoModelForImageTextToText.from_pretrained(X5_HOP2W01["model"], revision=X5_HOP2W01["revision"],
                                                             token=HF_WRITE_TOKEN, dtype=torch.float16).to("cuda").eval()
        try:
            for _rep in X5_REPEATS:
                X5_NAMES[("hop2w01", _rep)] = _x5_write(_x5_lm, _x5_rows, _rep, "hop2w01（別に読み込んだ）")
        finally:
            del _x5_lm
            gc.collect(); torch.cuda.empty_cache()
finally:
    if _x5_was_training:
        model.train()

# ---- 集計: 行の種類ごとに、hop2w01 と hop2w02 の正答と、同じ行の対（上がった／下がった）----
_x5_groups = ["足した2段（記事単位で分けた）", "版3 の確認用（推論時と同じ1段目の入力）", "「なし」", "参考: hop2w01 が学習済みの行"]
print("[writer-eval] 確認用 %d 行: %s" % (len(_x5_rows), dict(Counter(_x5_group(r) for r in _x5_rows))))
X5_SUMMARY = {}
for _rep in X5_REPEATS:
    print("[writer-eval] プロンプト %d 回%s" % (_rep, "（推論時の形）" if _rep == X5_REPEATS[0] else ""))
    for _g in _x5_groups:
        _idx = [i for i, r in enumerate(_x5_rows) if _x5_group(r) == _g]
        if not _idx:
            continue
        _j1 = [_x5_judge(X5_NAMES[("hop2w01", _rep)][i], _x5_rows[i]["target"]) for i in _idx]
        _j2 = [_x5_judge(X5_NAMES[("hop2w02", _rep)][i], _x5_rows[i]["target"]) for i in _idx]
        _up = sum(1 for a, b in zip(_j1, _j2) if b[1] and not a[1])
        _dn = sum(1 for a, b in zip(_j1, _j2) if a[1] and not b[1])
        _none1 = sum(1 for i in _idx if _x5_norm(X5_NAMES[("hop2w01", _rep)][i]) == _x5_norm(WRITER_NONE))
        _none2 = sum(1 for i in _idx if _x5_norm(X5_NAMES[("hop2w02", _rep)][i]) == _x5_norm(WRITER_NONE))
        X5_SUMMARY["%s / %d回" % (_g, _rep)] = {"n": len(_idx), "hop2w01_exact": sum(a[0] for a in _j1), "hop2w01_in": sum(a[1] for a in _j1),
                                              "hop2w02_exact": sum(b[0] for b in _j2), "hop2w02_in": sum(b[1] for b in _j2), "up": _up, "down": _dn}
        print("    %s n=%d: hop2w01 一致 %d・含む %d（%.1f%%） → hop2w02 一致 %d・含む %d（%.1f%%）/ 同じ行の対（含む）+%d / -%d /「なし」と書いた数 %d → %d" % (
            _g, len(_idx), sum(a[0] for a in _j1), sum(a[1] for a in _j1), 100.0 * sum(a[1] for a in _j1) / len(_idx),
            sum(b[0] for b in _j2), sum(b[1] for b in _j2), 100.0 * sum(b[1] for b in _j2) / len(_idx), _up, _dn, _none1, _none2))
_rep0 = X5_REPEATS[0]
_shown = 0
for i, r in enumerate(_x5_rows):   # 学習用に機械的に作った問題（本番の質問ではない）。2つのモデルで結果が分かれた行を少し出す
    if r.get("seen01") or r["target"] == WRITER_NONE:
        continue
    _a = _x5_judge(X5_NAMES[("hop2w01", _rep0)][i], r["target"])[1]
    _b = _x5_judge(X5_NAMES[("hop2w02", _rep0)][i], r["target"])[1]
    if _a != _b and _shown < 10:
        print("  例（%s）: %s → 正解 %s / hop2w01 %s / hop2w02 %s" % (
            r.get("kind"), str(r.get("question", ""))[:50], r["target"], X5_NAMES[("hop2w01", _rep0)][i], X5_NAMES[("hop2w02", _rep0)][i]))
        _shown += 1

_x5_out = os.path.join(OUT_DIR, "hop2w02_eval_%s.json" % time.strftime("%Y%m%d_%H%M"))
os.makedirs(OUT_DIR, exist_ok=True)
with open(_x5_out, "w", encoding="utf-8") as f:
    json.dump({"hold_file": X5_HOLD_FILE, "hold_revision": X5_HOLD_REVISION, "base": [BASE_MODEL, BASE_REVISION], "summary": X5_SUMMARY,
               "rows": [{"qid": r.get("qid"), "kind": r.get("kind"), "src": r.get("src"), "seen01": bool(r.get("seen01")), "target": r["target"],
                         "names": {"%s_rep%d" % k: v[i] for k, v in X5_NAMES.items()}} for i, r in enumerate(_x5_rows)]},
              f, ensure_ascii=False)
print("[writer-eval] 1行ごとの結果を保存した:", _x5_out)
print("[writer-eval] 進め方: プロンプト %d 回（推論時の形）で、「版3 の確認用」が hop2w01 から下がらず、「足した2段」が上がっていれば [train5.1]（t51_merge_upload.hop2w02.py）へ進む。"
      "「版3 の確認用」や「なし」がはっきり下がっていたら置かない（本番は hop2w01 のまま）" % _rep0)
