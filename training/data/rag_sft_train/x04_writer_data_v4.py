# [hop2w.4 writer-data-v4]（rag_sft_train ノートブックの一時セル。GPU は使わない。[train1.1] の Hugging Face のトークンの後に実行する。
#  [train1.1] をまだ実行していなければ、このセルが自分でトークンを読む）
# 記事名の役（hop2w02）の学習データ 版4 を作る。版3（hop2_writer_v3.jsonl = hop2w01 の学習データ。JEMHopQA の少数＋sft_train_v1 の規則の2ホップ）に、
# 回答のモデルの学習データ（X4_SOURCES。各行 {q_id, kind, prompt, target}）から機械的に拾った2段の問題を足す。
#
# 1行の形は版3（rag_dev の [hop2w.0]・[hop2w.1]・[hop2w.1b]）と同じ:
#   prompt = 記事名の役の指示文 ＋ 「資料:」に WRITER_TOP_CHUNKS 件を「[番号] 記事名\n本文の先頭 WRITER_CHARS 字」で並べたもの ＋ 「質問: …」＋「次に調べる記事の名前:」
#            （1回分。提出用ノートブックの [step5.2]（c52_hop2_writer.rep_fix.py）の _writer_prompt_once と同じ文言。2回並べるのは学習・推論の側で行う）
#   target = 次に調べる記事の名前（配布チャンクの title のまま）。調べる記事がなければ「なし」
#   kind   = hop2w_x_<元の kind の先頭>（このセルが足した2段の問題）／hop2w_none（「なし」）／版3 の行は元の kind のまま
#
# 2段の問題の拾い方（[sel0.1 selector-data]（x01_selector_data.py）の橋渡しの拾い方と同じ規則。中身を人が見て選ぶことはしない）:
#   元の prompt（[step7.1] の answer_prompt_fixed の形）を質問と資料に分ける。答えのチャンク（target の chunk_id）の記事名が質問文に出ず、
#   「質問文にタイトルが出る記事のチャンク」の本文（先頭 WRITER_CHARS 字）に答えのチャンクの記事名が書かれていれば 2段の問題とみなし、
#   答えのチャンクの記事名を正解にする（例: 「Aの監督の出身地は？」で、A の記事のチャンクに監督 B の名前があり、答えのチャンクが B の記事 → 正解は B）。
# 入力に入れる資料:
#   提出用ノートブックの [step5.2] が記事名の役に渡すのは1段目の上位 WRITER_TOP_CHUNKS 件（2段目を調べる前の資料）。このノートブックには検索がないので、
#   元の prompt の資料（最終の検索結果。並びはリランカーの順。一部の行は並びを混ぜてある）から、答えの記事のチャンクをすべて外し、
#   残りを元の並びのまま先頭から WRITER_TOP_CHUNKS 件取る（答えの記事が入力にあると、その記事名を写すだけの近道になる。推論時の1段目には普通は入っていない）。
#   正解の名前がその WRITER_TOP_CHUNKS 件に書かれていない例は、X4_PULL_BRIDGE なら最後の1件を橋渡しのチャンクに入れ替え、False なら使わない
#   （版3 の WRITER_REQUIRE_IN_CTX と同じ考え: 資料から名前を読み取る練習にする）。
#   版3 との違い: 版3 の入力は推論時と同じ検索の1段目そのもの。このセルが足す行は「最終の検索結果から答えの記事を外したもの」で、1段目そのものではない。
# 「なし」の例: 答えのチャンクの記事名が質問文に出ている問題（質問に名前が出る記事だけで答えられる）。入力は元の資料の先頭 WRITER_TOP_CHUNKS 件（外さない）。
#   全体の WRITER_NONE_MAX まで（版3 と同じ 3割）。
# どちらでもない問題（答えの記事名が質問文に出ず、橋渡しのチャンクも見つからない）は使わない。
# 重複: 同じ質問文（正規化して比べる）は1つにする。版3 の行を優先し、次に X4_SOURCES の並びの上のものを優先する。
# 確認用: 記事単位で X4_HOLD_PCT % を分ける（正解の記事名のハッシュで決める。「なし」は答えのチャンクの記事名）。
#   ・版3 の確認用（hop2_writer_v3_hold.jsonl。hop2w01 が学習していない）は、そのまま確認用に入れる（src = "v3_hold"）
#   ・版3 の学習用の行で、正解の記事が確認用の記事に当たったものは確認用に移す（seen01 = true。hop2w01 は学習済みなので、比べるときは別に数える）
# 出力は [train2.1]（t21_data.rep2.py）がそのまま読める形（{prompt, target, kind}。ほかの項目は読まれない）。
# 注意: X4_SOURCES には検証の190問（kind が jem_ で始まる行）と JEMHopQA の型の問題が入っている。これを使うと、hop2w02 の良し悪しを
#       rag_dev の検証の190問（[hop2w.2]）では測れなくなる（確認用で測る）。外すなら X4_SKIP_KIND_PREFIXES = ("jem",)。
import os, re, json, time, random, hashlib, unicodedata
from collections import Counter
from huggingface_hub import hf_hub_download, HfApi, CommitOperationAdd

# 元にする回答のモデルの学習データ（上のものを優先）。形が違って読めない行は数えて飛ばす
X4_SOURCES = [("sft_train_v8_big.jsonl", "a0b9c714553bdd4f93b5a2fecfb8ac40315ee498"),   # sft08・sft09rep の学習データ（規則の2段を多め＋JEMHopQA の型）
              ("sft_train_v2.jsonl", "41b9a04d78d4423ce6ab65bad6be3e30891d3024"),       # sft03 の学習データ（2,778件。規則の問題）
              ("sft_train_v1.jsonl", "b80fbb85c3f8f7f18b9b847072b9b9dcb6aec145")]       # sft02 の学習データ（版3 が 2ホップを 900問まで使った。残りを拾う）
#             ("sft_train_v4_jemfull.jsonl", "061fde500aa60aaaf78d586c0e5e1f8746daca6a"),   # 件数が足りないときに足す候補（JEMHopQA の残り）
#             ("sft_train_v5_template.jsonl", "57fe5fe88de38229447c5524f935b118c59ce5cf"),  # 同上（#63 の型。比較が多く「なし」が増えるだけの見込み）
X4_V3_TRAIN, X4_V3_HOLD = "hop2_writer_v3.jsonl", "hop2_writer_v3_hold.jsonl"   # 版3（学習 1,042・確認 111 の記録）
X4_V3_REVISION = None    # 版3 のコミット（None なら最新。hop2w01 の学習のときも None だった。読んだコミットは下で表示する）
X4_TRAIN_FILE = "hop2_writer_v4.jsonl"
X4_HOLD_FILE = "hop2_writer_v4_hold.jsonl"
X4_SEED = 23
X4_HOLD_PCT = 5          # 確認用に分ける記事の割合（%）
X4_PULL_BRIDGE = True    # 正解の名前が先頭 WRITER_TOP_CHUNKS 件に書かれていないとき、最後の1件を橋渡しのチャンクに入れ替えて使う（False: その問題は使わない）
X4_SKIP_KIND_PREFIXES = ()   # 元の kind がこの文字列で始まる行は使わない。例: ("jem",) で JEMHopQA の行を外す
X4_MAX_TOTAL = 5000      # 学習＋確認の上限（超えたら、このセルが足した行を乱数の種で減らす）
X4_MIN_TOTAL = 3000      # これより少なければ知らせる（止めはしない）
WRITER_TOP_CHUNKS = 5    # 提出用ノートブックの [step5.2]・版3 と同じ値
WRITER_CHARS = 600       # 同上
WRITER_NONE = "なし"
WRITER_NONE_MAX = 0.3    # 「なし」の例は全体のこの割合まで（版3 と同じ）

# ---- Hugging Face のトークン（[train1.1] と同じ扱い: HF_WRITE_TOKEN → HF_READ_TOKEN の順。シークレット HF_TOKEN は使わない）----
# 先に [train1.1] を実行してあれば、そのトークンをそのまま使う
if not (globals().get("HF_WRITE_TOKEN") and globals().get("HF_USER")):
    from google.colab import userdata
    def _secret(name):
        try:
            return userdata.get(name)
        except Exception:
            return None
    _RANK = {"write": 2, "fineGrained": 1}
    HF_WRITE_TOKEN, HF_USER, HF_TOKEN_ROLE, HF_TOKEN_NAME = None, "", None, None
    for _n in ("HF_WRITE_TOKEN", "HF_READ_TOKEN"):
        _t = _secret(_n)
        if not _t:
            continue
        try:
            _who = HfApi(token=_t).whoami()
        except Exception as _e:
            print("[hf] シークレット %s のトークンは使えない（%s）" % (_n, type(_e).__name__))
            continue
        _role = _who.get("auth", {}).get("accessToken", {}).get("role")
        if HF_WRITE_TOKEN is None or _RANK.get(_role, 0) > _RANK.get(HF_TOKEN_ROLE, 0):
            HF_WRITE_TOKEN, HF_USER, HF_TOKEN_ROLE, HF_TOKEN_NAME = _t, _who.get("name", ""), _role, _n
        if _RANK.get(_role, 0) >= 1:   # 書き込みできそうなトークンが見つかったら、残りのシークレットは読まない
            break
    print("[hf] シークレット: %s / ユーザー: %s / トークンの権限: %s" % (HF_TOKEN_NAME, HF_USER or "（トークンなし）", HF_TOKEN_ROLE))
    if HF_WRITE_TOKEN:
        os.environ["HF_TOKEN"] = HF_WRITE_TOKEN
        try:
            import huggingface_hub.utils._auth as _hfa
            _hfa._IS_GOOGLE_COLAB_CHECKED, _hfa._GOOGLE_COLAB_SECRET = True, HF_WRITE_TOKEN
        except Exception:
            pass
if not HF_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
X4_REPO = HF_USER + "/llm2026-rag-sft-data"
_x4_api = HfApi(token=HF_WRITE_TOKEN)

# 同じ名前のファイルがすでにあれば、作る前に止める（置き換えない。別の版にするならファイル名を変える）
_x4_exists = [fn for fn in (X4_TRAIN_FILE, X4_HOLD_FILE) if _x4_api.file_exists(X4_REPO, fn, repo_type="dataset")]
if _x4_exists:
    raise RuntimeError("同じ名前のファイルがすでに %s にある: %s（置き換えない。別の版にするなら X4_TRAIN_FILE・X4_HOLD_FILE の名前を変える）" % (X4_REPO, _x4_exists))

def writer_prompt_v4(question, chunks):
    # 記事名の役のプロンプト（1回分）。rag_dev の [hop2w.0] の writer_prompt・提出用ノートブックの [step5.2] の _writer_prompt_once と同じ文言
    # （片方を変えたら、もう片方も変えて学習し直す）。chunks は {"title", "text"} のリスト
    ctx = "\n\n".join("[%d] %s\n%s" % (i + 1, c["title"], c["text"][:WRITER_CHARS]) for i, c in enumerate(chunks))
    return ("質問に答えるには、複数の記事をたどる必要があることがある。資料と質問を読み、"
            "答えを見つけるために次に調べるべき記事の名前（人物・作品・会社・組織・場所など）を1つだけ書く。"
            "質問の答えそのもの（年・日付・数など）は書かない。説明は書かない。"
            "質問に名前が出てくる記事だけで答えられ、ほかに調べる記事がなければ「%s」と書く。"
            "\n\n資料:\n%s\n\n質問: %s\n\n次に調べる記事の名前:" % (WRITER_NONE, ctx, question))

def _x4_norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()

def _x4_pct(s):
    return int(hashlib.md5(_x4_norm(s).encode("utf-8")).hexdigest(), 16) % 100

# ---- 元の prompt を質問と資料に分ける（answer_prompt_fixed・answer_prompt_typed の形。[sel0.1] の _x_parse と同じ）----
_X4_HEAD, _X4_CTX, _X4_TAIL = "質問: ", "\n\n資料:\n", "\n\n上の資料を根拠に、次の質問に答えてください。\n"
_X4_CHUNK_RE = re.compile(r"(?:\A|\n\n)\[chunk_id=(\d+)\] ")

def _x4_parse(prompt):
    # 戻り値: (質問文, [{"chunk_id", "title", "text"}, ...]（prompt 内の並び）)。形が違えば None
    if not prompt.startswith(_X4_HEAD):
        return None
    i, j = prompt.find(_X4_CTX), prompt.rfind(_X4_TAIL)
    if i < 0 or j < i:
        return None
    question = prompt[len(_X4_HEAD):i]
    if not question or "\n" in question or not prompt.endswith("質問: " + question):
        return None
    body = prompt[i + len(_X4_CTX):j]
    ms = list(_X4_CHUNK_RE.finditer(body))
    if not ms or ms[0].start() != 0:
        return None
    chunks, seen = [], set()
    for k, m in enumerate(ms):
        seg = body[m.end():(ms[k + 1].start() if k + 1 < len(ms) else len(body))]
        title, _, text = seg.partition("\n")
        cid = int(m.group(1))
        if cid in seen:
            return None
        seen.add(cid)
        chunks.append({"chunk_id": cid, "title": title, "text": text})
    return question, chunks

def _x4_read(fname, rev):
    _local = os.path.join("/content", fname)
    if os.path.exists(_local):
        print("[writer-data] /content に上げたファイルを使う:", _local)
        p = _local
    else:
        p = hf_hub_download(X4_REPO, fname, repo_type="dataset", revision=rev, token=HF_WRITE_TOKEN)
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

t0 = time.time()
# ---- 版3 を読む ----
_x4_v3_sha = X4_V3_REVISION or _x4_api.dataset_info(X4_REPO).sha
_x4_v3_train = _x4_read(X4_V3_TRAIN, _x4_v3_sha)
_x4_v3_hold = _x4_read(X4_V3_HOLD, _x4_v3_sha)
print("[writer-data] 版3（コミット %s）: 学習 %d・確認 %d（記録は 1,042・111）/ 型 %s" % (
    _x4_v3_sha, len(_x4_v3_train), len(_x4_v3_hold), dict(Counter(r.get("kind") for r in _x4_v3_train + _x4_v3_hold))))
_x4_seen_q = {}   # 正規化した質問文 → どこにあったか
for _r in _x4_v3_train + _x4_v3_hold:
    _x4_seen_q.setdefault(_x4_norm(_r.get("question") or _r["prompt"]), "v3")

# ---- 元の学習データから 2段の問題と「なし」の候補を拾う ----
_X4_NUM_RE = re.compile(r"[0-9０-９年月日〜~\-\s]+")   # 推論時の writer_aids が記事に直さない名前（年・数だけ）。正解にしない
_x4_stats = {}
_x4_new_some, _x4_new_none = [], []
_x4_seen_prompt = set()
for _fname, _rev in X4_SOURCES:
    _st = _x4_stats.setdefault(_fname, Counter())
    for _r in _x4_read(_fname, _rev):
        _st["元の行"] += 1
        _kind0 = str(_r.get("kind", ""))
        if X4_SKIP_KIND_PREFIXES and _kind0.startswith(tuple(X4_SKIP_KIND_PREFIXES)):
            _st["使わない kind"] += 1
            continue
        if _r["prompt"] in _x4_seen_prompt:   # 同じ prompt（検証の190問×2 の重ねなど）
            _st["同じ prompt の重複"] += 1
            continue
        _x4_seen_prompt.add(_r["prompt"])
        _parsed = _x4_parse(_r["prompt"])
        try:
            _ans_cid = int(json.loads(_r["target"])["chunk_id"])
        except Exception:
            _parsed = None
        if _parsed is None:
            _st["形が違って読めない"] += 1
            continue
        _q, _chunks = _parsed
        _by_cid = {c["chunk_id"]: c for c in _chunks}
        if _ans_cid not in _by_cid:
            _st["答えのチャンクが資料にない"] += 1
            continue
        _qkey = _x4_norm(_q)
        if _qkey in _x4_seen_q:
            _st["同じ質問文がすでにある（%s）" % ("版3" if _x4_seen_q[_qkey] == "v3" else "元データ")] += 1
            continue
        _ans_title = _by_cid[_ans_cid]["title"]
        _ans_tn = _x4_norm(_ans_title)
        if len(_ans_tn) < 2:
            _st["答えの記事名が短すぎる"] += 1
            continue
        _base = {"qid": "x4_%s_%s" % (_fname.replace("sft_train_", "").replace(".jsonl", ""), _r.get("q_id", _st["元の行"])),
                 "question": _q, "src": _fname, "src_kind": _kind0, "ans_title": _ans_title}
        if _ans_tn in _qkey:
            # 答えの記事名が質問文に出ている → 「なし」の候補。入力は元の資料の先頭（答えの記事も外さない。推論時の1段目にも入る）
            _x4_seen_q[_qkey] = _fname
            _x4_new_none.append(dict(_base, prompt=writer_prompt_v4(_q, _chunks[:WRITER_TOP_CHUNKS]), target=WRITER_NONE,
                                     kind="hop2w_none", in_ctx=False))
            _st["「なし」の候補"] += 1
            continue
        # 答えの記事のチャンクを外し、残りから橋渡しのチャンク（質問文にタイトルが出る記事で、本文の先頭に答えの記事名がある）を探す
        _rest = [c for c in _chunks if _x4_norm(c["title"]) != _ans_tn]
        _bridge = [c for c in _rest if len(_x4_norm(c["title"])) >= 2 and _x4_norm(c["title"]) in _qkey
                   and _ans_tn in _x4_norm(c["text"][:WRITER_CHARS])]
        if not _bridge:
            _st["どちらでもない（橋渡しが見つからない）"] += 1
            continue
        if _X4_NUM_RE.fullmatch(unicodedata.normalize("NFKC", _ans_title).strip()):
            _st["正解が年・数だけの記事名"] += 1
            continue
        _top = _rest[:WRITER_TOP_CHUNKS]
        _pulled = False
        if not any(c["chunk_id"] == b["chunk_id"] for c in _top for b in _bridge):
            if not X4_PULL_BRIDGE:
                _st["橋渡しが先頭 %d 件にない" % WRITER_TOP_CHUNKS] += 1
                continue
            _top = _top[:WRITER_TOP_CHUNKS - 1] + [_bridge[0]]
            _pulled = True
            _st["橋渡しを最後の1件に入れ替えた"] += 1
        if any(_x4_norm(c["title"]) == _ans_tn for c in _top):   # 近道の検査（答えの記事が入力に残っていないこと）
            raise RuntimeError("答えの記事のチャンクが入力に残っている: %s" % _base["qid"])
        _x4_seen_q[_qkey] = _fname
        _x4_new_some.append(dict(_base, prompt=writer_prompt_v4(_q, _top), target=_ans_title,
                                 kind="hop2w_x_" + (_kind0.split("_")[0] or "other"), in_ctx=True, pulled=_pulled))
        _st["2段の問題"] += 1
for _fname, _st in _x4_stats.items():
    print("[writer-data] %s: %s" % (_fname, dict(_st)))

# ---- 版3 と合わせる。件数の上限 → 「なし」を全体の WRITER_NONE_MAX までに → 記事単位で確認用を分ける ----
_rs = random.Random(X4_SEED)
_v3_rows = [dict(r, src="v3", hold=False) for r in _x4_v3_train] + [dict(r, src="v3_hold", hold=True) for r in _x4_v3_hold]
_v3_some = [r for r in _v3_rows if r["target"] != WRITER_NONE]
_v3_none = [r for r in _v3_rows if r["target"] == WRITER_NONE]
_rs.shuffle(_x4_new_some); _rs.shuffle(_x4_new_none)
_some_max = int(X4_MAX_TOTAL * (1 - WRITER_NONE_MAX)) - len(_v3_some)
if len(_x4_new_some) > _some_max:
    print("[writer-data] 2段の問題が上限を超えるので %d → %d に減らす" % (len(_x4_new_some), max(0, _some_max)))
    _x4_new_some = _x4_new_some[:max(0, _some_max)]
_n_some = len(_v3_some) + len(_x4_new_some)
_none_cap = int(WRITER_NONE_MAX / (1 - WRITER_NONE_MAX) * _n_some)
_new_none_use = _x4_new_none[:max(0, _none_cap - len(_v3_none))]   # 版3 の「なし」（推論時と同じ1段目の入力）はすべて残す
for r in _x4_new_some + _new_none_use:
    r["hold"] = _x4_pct(r["ans_title"]) < X4_HOLD_PCT
for r in _v3_rows:   # 版3 の学習用の行で、正解の記事が確認用の記事に当たったものは確認用に移す（hop2w01 は学習済み = seen01）
    if r["src"] == "v3" and r["target"] != WRITER_NONE and _x4_pct(r["target"]) < X4_HOLD_PCT:
        r["hold"], r["seen01"] = True, True
_x4_all = _v3_rows + _x4_new_some + _new_none_use
_KEYS = ("prompt", "target", "kind", "qid", "question", "in_ctx", "hold", "src", "src_kind", "pulled", "seen01")
_x4_train = [{k: r[k] for k in _KEYS if k in r} for r in _x4_all if not r["hold"]]
_x4_hold = [{k: r[k] for k in _KEYS if k in r} for r in _x4_all if r["hold"]]
_rs.shuffle(_x4_train)
# 記事単位の分け方の検査: このセルが決めた確認用の記事（正解の記事名）が、学習用の正解に残っていないこと
_hold_titles = {_x4_norm(r["target"]) for r in _x4_hold if r["target"] != WRITER_NONE and r["src"] != "v3_hold"}
_leak = [r["qid"] for r in _x4_train if _x4_norm(r["target"]) in _hold_titles]
if _leak:
    raise RuntimeError("確認用の記事が学習用の正解に残っている: %s" % _leak[:5])

print("[writer-data] 版4: 例 %d（2段 %d = 版3 %d ＋ 足した %d /「なし」%d = 版3 %d ＋ 足した %d（候補 %d））" % (
    len(_x4_all), _n_some, len(_v3_some), len(_x4_new_some), len(_v3_none) + len(_new_none_use), len(_v3_none), len(_new_none_use), len(_x4_new_none)))
print("[writer-data] 学習 %d 行: 型 %s" % (len(_x4_train), dict(Counter(r["kind"] for r in _x4_train))))
print("[writer-data] 確認用 %d 行: 型 %s / 出どころ %s / hop2w01 が学習済みの行（seen01）%d" % (
    len(_x4_hold), dict(Counter(r["kind"] for r in _x4_hold)), dict(Counter(r["src"] for r in _x4_hold)), sum(1 for r in _x4_hold if r.get("seen01"))))
_n_new_train = sum(1 for r in _x4_train if r["src"] != "v3")
print("[writer-data] 学習のうち hop2w01 が見ていない行: %d / %d（[train1.1] の MAX_TRAIN で先頭を取ると、この割合で入る）" % (_n_new_train, len(_x4_train)))
_lens = sorted(len(r["prompt"]) for r in _x4_train)
_lens3 = sorted(len(r["prompt"]) for r in _x4_train if r["src"] == "v3")
if _lens and _lens3:
    print("[writer-data] プロンプトの字数（1回分）: 全体 中央値 %d・最大 %d / 版3 の行 中央値 %d・最大 %d（hop2w01 の学習は版3 を 2,084回分・約68分）" % (
        _lens[len(_lens) // 2], _lens[-1], _lens3[len(_lens3) // 2], _lens3[-1]))
for r in [r for r in _x4_train if r["src"] != "v3" and r["target"] != WRITER_NONE][:6]:   # 学習用に機械的に作った問題（本番の質問ではない）
    print("  例（%s）: %s → %s" % (r["kind"], r["question"][:60], r["target"]))
if not _x4_train or not _x4_hold:
    raise RuntimeError("学習か確認用が空である（元のデータの形が変わっていないか確かめる）")
if len(_x4_all) < X4_MIN_TOTAL:
    print("[writer-data] ★ 例が %d 件で、目安の %d 件より少ない。X4_SOURCES のコメントにしてある候補を足すか、このまま進めるかを決める" % (len(_x4_all), X4_MIN_TOTAL))

_x4_paths = {}
for _fn, _rows in ((X4_TRAIN_FILE, _x4_train), (X4_HOLD_FILE, _x4_hold)):
    _x4_paths[_fn] = os.path.join("/content", _fn)
    with open(_x4_paths[_fn], "w", encoding="utf-8") as f:
        for r in _rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[writer-data] ローカルに保存した: %s（%.1f MB）" % (_x4_paths[_fn], os.path.getsize(_x4_paths[_fn]) / 1e6))

# ---- Hugging Face（非公開のデータセット）に2つのファイルを1つのコミットで置く ----
X4_REVISION = None
try:
    _c = _x4_api.create_commit(repo_id=X4_REPO, repo_type="dataset",
                               operations=[CommitOperationAdd(path_in_repo=fn, path_or_fileobj=p) for fn, p in _x4_paths.items()],
                               commit_message="hop2 writer data v4: %d train rows / %d hold rows (v3 + %s)" % (
                                   len(_x4_train), len(_x4_hold), ", ".join(f for f, _ in X4_SOURCES)))
    X4_REVISION = _c.oid
    print("[writer-data] Hugging Face（非公開）に置いた: %s / %s・%s" % (X4_REPO, X4_TRAIN_FILE, X4_HOLD_FILE))
    print('  [train1.1]（t11_train.hop2w02.py）に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"' % (X4_TRAIN_FILE, X4_REVISION))
except Exception as _e:
    print("[writer-data] Hugging Face に置けなかった（%s: %s）。トークン %s の権限は %s。ローカルのファイルは残っているので、左のフォルダからダウンロードしておく"
          "（学習用ノートブックの /content にあれば [train2.1]・[hop2w.5] はそれを使う）" % (
              type(_e).__name__, str(_e)[:300], globals().get("HF_TOKEN_NAME"), globals().get("HF_TOKEN_ROLE")))
print("[writer-data] 完了（%.0f s）" % (time.time() - t0))
