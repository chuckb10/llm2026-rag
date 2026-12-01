# [x6 prod-sft-data]（2回目。1回目（sft_train_v10_prod.jsonl）と重ならない別の800問で、回答のモデルの学習データを足す（sft12prod2 用））
# （提出用ノートブック rag_baseline_modify の検索のセル [step1.1]〜[step6.4] を実行した状態で使うセル。検索の関数をそのまま使う）
# 回答のモデルの学習データ（v11_prod2。sft12prod2 が学習）を、このノートブックの検索の関数で作る。
#
# やること（規則と乱数の種だけ。中身を人が見て選ぶことはしない）:
#   1) 元の学習データの各行から、質問文（prompt の先頭「質問: …」）と target（{"answer", "chunk_id"}）を取り出す。同じ質問は1つにまとめ、乱数の種で X6_N 問を選ぶ
#   2) 選んだ質問を検索に通す
#        ・埋め込み検索: 学習の質問の分を search_dense_index で作り、DENSE_RESULTS に足す（[step5.1] の SEARCHERS は DENSE_RESULTS[name] の辞書をそのまま見ているので、同じ辞書に足す）
#        ・BM25（[step3.1] の bm25）・記事名の表（[step2.2]）・リランカー（[step4.2]。[step7.2] が解放するまで読み込まれたまま）はどの質問でもそのまま動く
#        ・記事名の役（[step5.2]）と同じ手順（hop1_ranked → writer_generate → writer_aids）で学習の質問にも名前を書かせ、
#          WRITER_AIDS と _wnames に学習の質問の分を足す
#   3) 資料の選び方は X6_SELECT の関数。並びも run_retrieval が返したまま（混ぜない）
#   4) 答えのチャンク（target の chunk_id）が選んだ資料に入っていない問題は使わない（X6_INJECT_PCT % だけ、最下位の資料と入れ替えて入れられる。既定 0）
#   5) プロンプトは [step7.1] の answer_prompt_fixed(question, contexts) の1回分。学習の [train2.1]（t21_data.rep2.py）が SFT_PROMPT_REPEAT = 2 で
#      "\n\n".join([prompt] * 2) にし、推論時の rep2（p + "\n\n" + p）と同じ文字列になる。target は元データ（[sft7.3] の _target）と同じ書き方
#   6) /content/sft_train_v11_prod2.jsonl（X6_FILE。{q_id, kind, prompt, target}）に保存し、Hugging Face の非公開データセットに1コミットで置く
#
# 時間の見込み（T4。X6_N = 800 のとき 85〜115分。実測は各ブロックの表示で分かる）:
#   リランク（Ruri・max_length 512・32組ずつ）: 1問あたり 300〜400組
#       1段目 = 統合の上位 100 件＋質問の記事のチャンク（最大 4記事×13）
#       2段目 = 橋渡し 最大12記事×7チャンク＋質問の記事のチャンク。「質問」と「質問（記事名）」の2通り → 新しく 180〜220組
#       （X6_SELECT が rq_… のときは「質問（名前）」でのかけ直しが 1問 30組増える）
#     T4 では 60〜80組/秒（記録: 候補80 のころ 1問約3秒）→ 1問 5〜7秒 → 800問で 65〜95分
#   記事名の役の生成（0.8B・8問ずつ・入力は資料5件×600字を2回・出力 32トークンまで）: 1問 0.5〜0.8秒 → 800問で 7〜10分（ブロックごとにモデルを読み込み直す 約20秒×4回を含む）
#   埋め込み検索（ruri・bge・qwen の3つ。質問の埋め込み 1問ずつ＋文書ベクトルを1回ずつ読む）: 合わせて 5〜10分
#   BM25・記事名の照合（CPU）: 3〜5分
#   X6_MAX_MIN 分を超えそうになったら、次のブロックに進まず、そこまでの分で保存する。
import os, re, json, time, random
from collections import Counter
from huggingface_hub import hf_hub_download, HfApi, CommitOperationAdd

X6_SOURCE = ("sft_train_v2.jsonl", "41b9a04d78d4423ce6ab65bad6be3e30891d3024")   # 2回目: sft03 の学習データ（配布チャンクから規則で作った2段の問い 2,778件）。1回目の v8_big は sft09rep が学習済みで答えを覚えている（損失 0.03）ので、別の出どころの問いにする
X6_FILE = "sft_train_v11_prod2.jsonl"   # 2回目
X6_N = 800               # 検索に通す質問の数（乱数の種で選ぶ）。答えのチャンクが資料に入った分だけが学習データになる
X6_SEED = 47   # 2回目: 1回目は 31
X6_KINDS = None          # None: すべての型から選ぶ。型の名前の先頭のタプル（例: ("chain", "jem_")）にすると、その型だけから選ぶ（型の内訳は実行時に表示する）
X6_SELECT = "rq_replace"   # 資料の選び方
                         #   "current"   : 今の select_contexts（[step5.2] までの選び方。[step6.4] は最後にこれに戻している）
                         #   "rq_replace": [step6.4] の RQ_MODE = "replace"（記事名の役が名前を書いた問題だけ、上位 RQ_TOP 件を「質問（名前）」の点に置き換えて選ぶ）
                         #   "rq_max"    : [step6.4] の RQ_MODE = "max"（max(今の点, 「質問（名前）」の点)）
X6_INJECT_PCT = 0        # 答えのチャンクが資料に入らなかった問題のうち、最下位の資料と入れ替えて入れる割合（%）。0 なら入れない（検索で選んだ資料だけで学習する）
X6_BLOCK = 200           # 何問ずつ処理するか（ブロックごとに進み具合を表示し、時間の上限を確かめる）
X6_MAX_MIN = 170         # このセルの時間の上限（分）。次のブロックで超えそうなら、そこまでの分で保存する
X6_OVERWRITE = False     # True: Hugging Face に同じ名前のファイルがあっても置き換える（False なら最初に止める）
X6_YES_NO, X6_ALLOW_ABSTAIN = ("YES", "NO"), False   # [step7.1] の YES_NO・ALLOW_ABSTAIN と同じ値（[step7.1] を先に実行してあれば照合する）
X6_NAMES_PATH = "/content/x06_writer_names.json"     # 記事名の役が学習の質問に書いた名前の控え（やり直し用。学習の質問だけ）
X6_EXCLUDE_FILES = ["/content/sft_train_v10_prod.jsonl"]   # 2回目: ここにある質問（1回目に使った分）は選ばない

_x6_t0 = time.time()

# ---- 前提の確認（[step6.4] まで実行済みで、リランカーが読み込まれていること）----
_x6_need = ["run_retrieval", "select_contexts", "rerank_pairs", "RERANK_CACHE", "_context", "_CHUNK_CACHE",
            "search_dense_index", "DENSE_RESULTS", "QUERY_VECS", "SEARCHERS", "LAST_RETRIEVAL_DEBUG",
            "hop1_ranked", "writer_generate", "writer_aids", "WRITER_AIDS", "_wnames", "find_bridges_with_writer", "select_contexts_cover_writer"]
_x6_lack = [n for n in _x6_need if n not in globals()]
if _x6_lack:
    raise RuntimeError("先に [step1.1]〜[step6.4] を実行すること（見つからない: %s）" % _x6_lack)
if reranker is None:
    raise RuntimeError("リランカーが読み込まれていない。[step4.2] を実行してから、このセルを実行する")
if not (WRITER_MODEL and USE_HOP2) or find_bridges is not find_bridges_with_writer:
    raise RuntimeError("記事名の役（[step5.2]）が有効になっていない。記事名の役を使った検索にならないので止める")
if X6_SELECT not in ("current", "rq_replace", "rq_max"):
    raise ValueError('X6_SELECT は "current" | "rq_replace" | "rq_max" のいずれかにすること')
if getattr(select_contexts, "__name__", "") in ("_select_rq", "_select_collect", "_x6_collect"):
    raise RuntimeError("select_contexts が途中の状態（%s）のままである。[step5.2]・[step6.4] を実行し直してから、このセルを実行する" % select_contexts.__name__)
if X6_SELECT != "current":
    _x6_lack = [n for n in ("_select_rq", "_rq_base_scores", "_RQ_NAMES", "_SELECT_PRE_RQ", "RQ_TOP", "RQ_MODE") if n not in globals()]
    if _x6_lack:
        raise RuntimeError('X6_SELECT = "%s" には [step6.4] の実行が要る（見つからない: %s）' % (X6_SELECT, _x6_lack))
    if select_contexts is not _SELECT_PRE_RQ:
        raise RuntimeError("select_contexts が [step6.4] の _SELECT_PRE_RQ と違う。[step6.4] を実行し直すこと")
for _name in DENSE_NAMES:
    if getattr(SEARCHERS.get(_name), "__self__", None) is not DENSE_RESULTS[_name]:
        raise RuntimeError("SEARCHERS[%r] が DENSE_RESULTS[%r] の辞書を見ていない（[step4.1] を [step5.1] の後に実行し直した？）。[step5.1] から実行し直すこと" % (_name, _name))
_X6_SEL_CURRENT = select_contexts   # 今の資料の選び方（[step5.2] まで）

# ---- Hugging Face のトークン（HF_WRITE_TOKEN → HF_READ_TOKEN の順。シークレット HF_TOKEN は使わない）----
# 提出用ノートブックの環境変数 HF_TOKEN・huggingface_hub の Colab 用の控えは変えない（このセルではトークンを引数で渡すだけ）。
# 先に左の鍵アイコン（シークレット）で、このノートブックからの HF_WRITE_TOKEN のアクセスをオンにしておく（オフだと許可の画面が出て、押すまで止まる）
def _x6_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None
_x6_rank = {"write": 2, "fineGrained": 1}
_X6_TOKEN, _X6_USER, _X6_ROLE, _X6_TOKEN_NAME = None, "", None, None
for _n in ("HF_WRITE_TOKEN", "HF_READ_TOKEN"):
    _t = globals().get("HF_READ_TOKEN") if _n == "HF_READ_TOKEN" and globals().get("HF_READ_TOKEN") else _x6_secret(_n)   # HF_READ_TOKEN は [step1.3] が読んだものを使う
    if not _t:
        continue
    try:
        _who = HfApi(token=_t).whoami()
    except Exception as _e:
        print("[hf] シークレット %s のトークンは使えない（%s）" % (_n, type(_e).__name__))
        continue
    _role = _who.get("auth", {}).get("accessToken", {}).get("role")
    if _X6_TOKEN is None or _x6_rank.get(_role, 0) > _x6_rank.get(_X6_ROLE, 0):
        _X6_TOKEN, _X6_USER, _X6_ROLE, _X6_TOKEN_NAME = _t, _who.get("name", ""), _role, _n
    if _x6_rank.get(_role, 0) >= 1:   # 書き込みできそうなトークンが見つかったら、残りのシークレットは読まない
        break
print("[hf] シークレット: %s / ユーザー: %s / トークンの権限: %s" % (_X6_TOKEN_NAME, _X6_USER or "（トークンなし）", _X6_ROLE))
if not _X6_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
if _X6_ROLE != "write":
    print("[hf] 書き込みの権限があるとは限らない（%s）。最後に置くところで失敗したら、/content のファイルを左のフォルダからダウンロードする" % _X6_ROLE)
X6_REPO = _X6_USER + "/llm2026-rag-sft-data"
_x6_api = HfApi(token=_X6_TOKEN)
# 同じ名前のファイルがあれば、時間のかかる計算の前に止める
if _x6_api.file_exists(X6_REPO, X6_FILE, repo_type="dataset") and not X6_OVERWRITE:
    raise RuntimeError("同じ名前のファイルがすでにある: %s / %s（置き換えるなら X6_OVERWRITE = True、別の版にするなら X6_FILE の名前を変える）" % (X6_REPO, X6_FILE))

# ---- 回答のプロンプト（[step7.1] の answer_prompt_fixed の1回分）----
def _x6_prompt_copy(question, contexts):
    # c71_generation_config.sft09rep.prompts2rep2.py の answer_prompt_fixed（fine = False・BASELINE_GENERATION = False）の写し。
    # [step7.1] の文言を変えたら、ここも同じに変える（下で、元の学習データの prompt を作り直して同じ文字列になるかを確かめる）
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    rules = [
        "資料に書かれている事実だけを根拠にする。答えを出すために、複数の資料の情報を組み合わせてよい。",
        ("「はい」か「いいえ」で答える質問なら、answer には「はい」か「いいえ」の一語だけを書く。" if X6_YES_NO[0] == "はい" else
         "「はい」か「いいえ」で答える質問なら、answer には「%s」（はい）か「%s」（いいえ）の一語だけを書く。" % X6_YES_NO),
        "質問文に出てくる対象のうち当てはまるものを選ぶ質問なら、answer にはその対象の名前を質問文の表記のまま書く。",
        "年や日付を比べるときは、資料からそれぞれの年月日を読み取って比べる。年の数が小さい方が「先」「早い」「古い」「年上」である。",
        "それ以外の質問なら、answer には質問が求めている答えだけを、資料に書かれている表記のまま短く書く。説明や文にしない。質問が単位（年・年後・人など）を求めているときは単位を付ける。",
        "chunk_id には、答え（または答えを決める事実）が書かれている資料の chunk_id を1つ選ぶ。",
    ]
    if X6_ALLOW_ABSTAIN:
        rules.append("資料から答えを確定できない場合は、answer を「資料からは特定できません」、chunk_id を null にする。")
    else:
        rules.append("確信がなくても、資料から最も確からしい答えを必ず1つ書き、chunk_id も必ず資料の中から1つ選ぶ。")
    return (
        "質問: " + question + "\n\n"
        "資料:\n" + context_text + "\n\n"
        "上の資料を根拠に、次の質問に答えてください。\n"
        + "\n".join("- " + r for r in rules) + "\n"
        'JSONだけを返してください。形式: {"answer":"回答","chunk_id":整数}\n\n'
        "質問: " + question
    )

_x6_prompt = _x6_prompt_copy
if callable(globals().get("answer_prompt_fixed")):
    # [step7.1] を先に実行してある場合: [step7.1] の関数そのものを使い、写しと同じ文字列になるかを確かめる
    if globals().get("BASELINE_GENERATION") or globals().get("ALLOW_ABSTAIN") != X6_ALLOW_ABSTAIN or tuple(globals().get("YES_NO", ())) != tuple(X6_YES_NO):
        raise RuntimeError("[step7.1] の BASELINE_GENERATION・ALLOW_ABSTAIN・YES_NO が、このセルの想定（False・%s・%s）と違う" % (X6_ALLOW_ABSTAIN, X6_YES_NO))
    _x6_probe = [{"chunk_id": 1, "title": "題", "text": "本文"}, {"chunk_id": 2, "title": "題2", "text": "本文2"}]
    if answer_prompt_fixed("問い", _x6_probe) != _x6_prompt_copy("問い", _x6_probe):
        raise RuntimeError("このセルのプロンプトの写しが [step7.1] の answer_prompt_fixed と違う。写し（_x6_prompt_copy）を [step7.1] と同じ文言に直すこと")
    _x6_prompt = answer_prompt_fixed
    print("[x6] プロンプト: [step7.1] の answer_prompt_fixed をそのまま使う（写しと同じ文字列になることを確かめた）")
else:
    print("[x6] プロンプト: [step7.1] がまだなので、このセルの写し（c71_generation_config.sft09rep.prompts2rep2.py の answer_prompt_fixed と同じ文言）を使う")

def _x6_target(answer, cid):
    # 元データ（[sft7.3] s73_sft_export.py の _target）と同じ書き方: {\n"answer": "…",\n"chunk_id": N\n}
    return '{\n"answer": %s,\n"chunk_id": %d\n}' % (json.dumps(answer, ensure_ascii=False), int(cid))

# ---- 元の学習データから質問文と target を取り出す（[sel0.1] x01_selector_data.py の _x_parse と同じ切り方）----
_X6_HEAD, _X6_CTX, _X6_TAIL = "質問: ", "\n\n資料:\n", "\n\n上の資料を根拠に、次の質問に答えてください。\n"
_X6_CHUNK_RE = re.compile(r"(?:\A|\n\n)\[chunk_id=(\d+)\] ")

def _x6_parse(prompt):
    # 戻り値: (質問文, [{"chunk_id", "title", "text"}, ...] か None（資料の部分が読めないとき）)。質問文が取れなければ None
    if not prompt.startswith(_X6_HEAD):
        return None
    i, j = prompt.find(_X6_CTX), prompt.rfind(_X6_TAIL)
    if i < 0 or j < i:
        return None
    question = prompt[len(_X6_HEAD):i]
    if not question or "\n" in question or not prompt.endswith("質問: " + question):
        return None
    body = prompt[i + len(_X6_CTX):j]
    ms = list(_X6_CHUNK_RE.finditer(body))
    if not ms or ms[0].start() != 0:
        return question, None
    chunks = []
    for k, m in enumerate(ms):
        seg = body[m.end():(ms[k + 1].start() if k + 1 < len(ms) else len(body))]
        title, _, text = seg.partition("\n")
        chunks.append({"chunk_id": int(m.group(1)), "title": title, "text": text})
    return question, chunks

_x6_local = os.path.join("/content", X6_SOURCE[0])
_x6_src = _x6_local if os.path.exists(_x6_local) else hf_hub_download(X6_REPO, X6_SOURCE[0], repo_type="dataset", revision=X6_SOURCE[1], token=_X6_TOKEN)
with open(_x6_src, encoding="utf-8") as f:
    _x6_raw = [json.loads(l) for l in f if l.strip()]

_x6_stats = Counter()
_x6_items, _x6_by_q = [], {}
for _r in _x6_raw:
    _x6_stats["元の行"] += 1
    _p = _x6_parse(_r.get("prompt", ""))
    try:
        _tg = json.loads(_r["target"])
        _ans, _cid = _tg["answer"], int(_tg["chunk_id"])
        if not isinstance(_ans, str) or not _ans.strip() or not (0 <= _cid < N_CHUNKS):
            raise ValueError
    except Exception:
        _p = None
    if _p is None:
        _x6_stats["形が違って読めない"] += 1
        continue
    _q, _chunks = _p
    # 写しのプロンプトで元の prompt を作り直し、同じ文字列になるかを数える（切り方と文言の確認）
    if _chunks is not None:
        _x6_stats["元の prompt を作り直して一致" if _x6_prompt(_q, _chunks) == _r["prompt"] else "元の prompt を作り直すと違う"] += 1
    if _x6_target(_ans, _cid) != _r["target"]:
        _x6_stats["target の書き方が [sft7.3] と違う行"] += 1
    if _q in _x6_by_q:
        _x6_stats["同じ質問の重複" if (_x6_by_q[_q]["answer"], _x6_by_q[_q]["cid"]) == (_ans, _cid) else "同じ質問で正解が違う（先の行を使う）"] += 1
        continue
    _x6_by_q[_q] = {"question": _q, "answer": _ans, "cid": _cid, "kind": str(_r.get("kind", "")), "old_len": len(_r["prompt"])}
    _x6_items.append(_x6_by_q[_q])
print("[x6] 元の行の内訳:", dict(_x6_stats))
print("[x6] 質問 %d 種 / 型: %s" % (len(_x6_items), dict(Counter(it["kind"] for it in _x6_items))))
# 2回目: 1回目に使った質問を外す（同じ切り方で質問文を取り出して比べる）
_x6_used = set()
for _ex in X6_EXCLUDE_FILES:
    if not os.path.exists(_ex):
        raise RuntimeError("1回目の学習データがない: %s（x06 の1回目の学習データを /content に置いておく）" % _ex)
    with open(_ex, encoding="utf-8") as f:
        for _l in f:
            if _l.strip():
                _pp = _x6_parse(json.loads(_l)["prompt"])
                if _pp is not None:
                    _x6_used.add(_pp[0])
_n0 = len(_x6_items)
_x6_items = [it for it in _x6_items if it["question"] not in _x6_used]
print("[x6] 1回目に使った質問 %d 種を外した: %d → %d 種" % (len(_x6_used), _n0, len(_x6_items)))
if not _x6_used:
    raise RuntimeError("1回目の学習データから質問を1つも取り出せない")
if not _x6_stats["元の prompt を作り直して一致"]:
    # 2回目: v2 は古い形のプロンプトなので一致しないのが当たり前。写しが [step7.1] と同じことは1回目（v8_big で 3,345件一致）で確かめてある。
    # 学習の prompt はこのセルで今の形（_x6_prompt）で作り直すので、元の prompt の文言は使わない（質問文と target だけを使う）
    print("[x6] 注意: 元の学習データの prompt は今の形と一致しない（古い形）。質問文と target だけを使う")
if X6_KINDS:
    _x6_items = [it for it in _x6_items if it["kind"].startswith(tuple(X6_KINDS))]
    print("[x6] X6_KINDS %s に絞った: %d 種" % (list(X6_KINDS), len(_x6_items)))
if len(_x6_items) > X6_N:
    _x6_items = random.Random(X6_SEED).sample(_x6_items, X6_N)
_x6_qs = [it["question"] for it in _x6_items]
print("[x6] 検索に通す質問: %d（乱数の種 %d）/ 型: %s" % (len(_x6_items), X6_SEED, dict(Counter(it["kind"] for it in _x6_items))))
print("[x6] 時間の見込み（T4）: リランク %.0f〜%.0f 分＋記事名の役 %.0f〜%.0f 分＋埋め込み検索など 10〜15 分（上限 %d 分）" % (
    len(_x6_qs) * 5 / 60, len(_x6_qs) * 7 / 60, len(_x6_qs) * 0.5 / 60, len(_x6_qs) * 0.8 / 60, X6_MAX_MIN))

def _x6_retrieve_current(qs):
    # 今の選び方（[step5.2] まで）で資料を選ぶ。select_contexts と LAST_RETRIEVAL_DEBUG は元に戻す。戻り値: (資料, 途中経過)
    global select_contexts
    _keep_sel, _keep_dbg = select_contexts, list(LAST_RETRIEVAL_DEBUG)
    try:
        select_contexts = _X6_SEL_CURRENT
        out = run_retrieval(qs)
        return out, list(LAST_RETRIEVAL_DEBUG)
    finally:
        select_contexts = _keep_sel
        LAST_RETRIEVAL_DEBUG[:] = _keep_dbg

def _x6_retrieve(qs):
    # X6_SELECT の選び方で資料を選ぶ。rq_… は [step6.4] と同じ手順:
    #   今の選び方で状態を作り、かけ直す組（質問（名前）, 上位 RQ_TOP 件）を集めてリランク → _select_rq で選び直す
    global select_contexts, RQ_MODE
    if X6_SELECT == "current":
        return _x6_retrieve_current(qs)
    _keep_sel, _keep_dbg, _keep_mode = select_contexts, list(LAST_RETRIEVAL_DEBUG), RQ_MODE
    _pairs = []
    def _x6_collect(st):
        out = _SELECT_PRE_RQ(st)
        q = st["question"]
        if q in _RQ_NAMES:
            base = _rq_base_scores(st)
            q2 = hop2_query(q, _RQ_NAMES[q])
            _pairs.extend((q2, c) for c in sorted(base, key=lambda c: (-base[c], c))[:RQ_TOP])
        return out
    try:
        select_contexts = _x6_collect
        run_retrieval(qs)
        rerank_pairs(_pairs, "学習の質問＋記事名の役の名前")
        select_contexts = _select_rq
        RQ_MODE = {"rq_replace": "replace", "rq_max": "max"}[X6_SELECT]
        out = run_retrieval(qs)
        return out, list(LAST_RETRIEVAL_DEBUG)
    finally:
        select_contexts, RQ_MODE = _keep_sel, _keep_mode
        LAST_RETRIEVAL_DEBUG[:] = _keep_dbg

_x6_chunk_keys_before = set(_CHUNK_CACHE)
# ---- 埋め込み検索: 学習の質問の分を作って足す（[step4.1] と同じ search_dense_index。モデルは中で読み込み、終わったら解放される）----
for _name in DENSE_NAMES:
    _todo = list(dict.fromkeys(_x6_qs))
    if not _todo:
        print("[x6] 埋め込み検索 %s: すべて作ってある" % _name)
        continue
    _t1 = time.time()
    _res = search_dense_index(_name, _todo)     # QUERY_VECS[_name] にも学習の質問の埋め込みが足される
    for _q, _v in _res.items():
        DENSE_RESULTS[_name][_q] = _v
    print("[x6] 埋め込み検索 %s: %d 問を足した（%.0f s）" % (_name, len(_todo), time.time() - _t1))

# ---- 記事名の役の名前の控え（同じモデル・同じ設定のときだけ使う）----
_x6_names_key = "%s@%s/top%d/chars%d/rep%d" % (WRITER_MODEL["model"], WRITER_MODEL["revision"], WRITER_TOP_CHUNKS, WRITER_CHARS, WRITER_PROMPT_REPEAT)
_x6_names = {}
if os.path.exists(X6_NAMES_PATH):
    with open(X6_NAMES_PATH, encoding="utf-8") as f:
        _saved_names = json.load(f)
    if _saved_names.get("key") == _x6_names_key:
        _x6_names = _saved_names["names"]
        print("[x6] 記事名の役の名前の控え %d 問を使う（%s）" % (len(_x6_names), X6_NAMES_PATH))

# ---- ブロックごとに: 1段目 → 記事名の役 → 2段目の検索・資料の選び方 ----
_x6_rows, _x6_res, _x6_rank_hist = [], Counter(), Counter()
_x6_inj_rng = random.Random(X6_SEED + 1)
_x6_done = 0
_x6_loop_t0 = time.time()
for _b0 in range(0, len(_x6_items), X6_BLOCK):
    if _b0 > 0:
        _per_block = (time.time() - _x6_loop_t0) / (_b0 / X6_BLOCK)
        if (time.time() - _x6_t0 + _per_block) / 60 > X6_MAX_MIN:
            print("[x6] 時間の上限（%d 分）を超えそうなので、%d 問までで止める（1ブロック %.0f 分）" % (X6_MAX_MIN, _b0, _per_block / 60))
            break
    _blk = _x6_items[_b0:_b0 + X6_BLOCK]
    _bq = [it["question"] for it in _blk]
    # 1) 1段目（[step5.2] と同じ hop1_ranked。点は RERANK_CACHE に入り、run_retrieval がそのまま使う）
    _h1 = hop1_ranked(_bq, "学習の質問の1段目（%d〜%d）" % (_b0 + 1, _b0 + len(_bq)))
    # 2) 記事名の役に名前を書かせる（[step5.2] と同じ writer_generate。終わったらモデルは解放される）
    _wq = [q for q in _bq if q not in _x6_names]
    if _wq:
        _x6_names.update(writer_generate(_wq, {q: _h1[q][1] for q in _wq}))
        with open(X6_NAMES_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"key": _x6_names_key, "names": _x6_names}, f, ensure_ascii=False)
        os.replace(X6_NAMES_PATH + ".tmp", X6_NAMES_PATH)
    # 3) 名前を記事に直して WRITER_AIDS・_wnames に足す（学習の質問の分を足す）
    for _q in _bq:
        WRITER_AIDS[_q] = writer_aids(_x6_names[_q], _h1[_q][0])
        _wnames[_q] = _x6_names[_q]
        if "_RQ_NAMES" in globals():   # [step6.4] の「質問（名前）」でのかけ直し用（名前が空・「なし」は入れない。[step6.4] と同じ決め方）
            _k = norm_text(_x6_names[_q]).strip() if _x6_names[_q] else ""
            if _k and _k != norm_text(WRITER_NONE).strip():
                _RQ_NAMES[_q] = _x6_names[_q]
    # 4) 2段目の検索・資料の選び方（並びは返ってきたまま）
    _cxs, _dbg = _x6_retrieve(_bq)
    for _it, _cx, _d in zip(_blk, _cxs, _dbg):
        _ids = [c["chunk_id"] for c in _cx]
        _kind = _it["kind"]
        if _it["cid"] in _ids:
            _x6_res["答えのチャンクが資料に入った"] += 1
            _x6_rank_hist[_ids.index(_it["cid"]) + 1] += 1
        else:
            _x6_res["答えのチャンクが資料に入らなかった"] += 1
            _x6_res["  うち、候補の上位50件にはあった" if _it["cid"] in _d.get("order", []) else "  うち、候補の上位50件にもなかった"] += 1
            if not (_cx and _x6_inj_rng.random() * 100 < X6_INJECT_PCT):
                continue
            # 最下位の資料（並びが desc なら最後、asc なら先頭）と入れ替える
            _cx = list(_cx)
            _cx[0 if CONTEXT_ORDER == "asc" else len(_cx) - 1] = _context(_it["cid"])
            _x6_res["  うち、最下位と入れ替えて入れた"] += 1
            _kind += "_inj"
        # 行の ID の接頭辞（v10p_）と下のコミットの文は、1回目（v10_prod）と同じもののまま
        _x6_rows.append({"q_id": "v10p_%05d" % len(_x6_rows), "kind": _kind,
                         "prompt": _x6_prompt(_it["question"], _cx), "target": _x6_target(_it["answer"], _it["cid"]),
                         "_n_ctx": len(_cx), "_old_len": _it["old_len"]})
    _x6_done = _b0 + len(_blk)
    _el = time.time() - _x6_loop_t0
    print("[x6] %d / %d 問（このセル %.0f 分・1問 %.1f 秒・残りの見込み %.0f 分）/ 学習に使える例 %d" % (
        _x6_done, len(_x6_items), (time.time() - _x6_t0) / 60, _el / _x6_done, _el / _x6_done * (len(_x6_items) - _x6_done) / 60, len(_x6_rows)))

# ---- 選び方の関数が元に戻っていることを確かめる ----
if select_contexts is not _X6_SEL_CURRENT:
    raise RuntimeError("select_contexts が元に戻っていない（起きないはず）。[step5.2]・[step6.4] を実行し直すこと")
# 学習の質問のために読んだチャンクの控えを消す（RAM を空ける。控えなので消しても結果は変わらない）
for _c in [c for c in _CHUNK_CACHE if c not in _x6_chunk_keys_before]:
    del _CHUNK_CACHE[_c]

# ---- 件数の表示と保存 ----
_n_hit = _x6_res["答えのチャンクが資料に入った"]
print("[x6] 検索に通した質問 %d / 内訳: %s" % (_x6_done, dict(_x6_res)))
print("[x6] 答えのチャンクが資料に入った割合: %.1f%% / 資料の中の順位: %s" % (
    100.0 * _n_hit / max(1, _x6_done), dict(sorted(_x6_rank_hist.items()))))
print("[x6] 学習データ %d 件（選び方 %s・入れ替えて入れた %d）/ 型: %s" % (
    len(_x6_rows), X6_SELECT, _x6_res["  うち、最下位と入れ替えて入れた"], dict(Counter(r["kind"] for r in _x6_rows))))
if not _x6_rows:
    raise RuntimeError("学習データが空である")
_lens, _olds = sorted(len(r["prompt"]) for r in _x6_rows), sorted(r["_old_len"] for r in _x6_rows)
print("  資料の件数: %s / プロンプト1回分の字数: 中央値 %d・最大 %d（同じ質問の元データ: 中央値 %d・最大 %d。学習では2回並べる）" % (
    dict(sorted(Counter(r["_n_ctx"] for r in _x6_rows).items())), _lens[len(_lens) // 2], _lens[-1], _olds[len(_olds) // 2], _olds[-1]))
for _r in _x6_rows[:2]:   # 学習用に機械的に作った問題（本番の質問ではない）
    print("  例（%s）: %s … → %s" % (_r["kind"], _r["prompt"][:60].replace("\n", " "), _r["target"].replace("\n", "")))

X6_OUT_PATH = os.path.join("/content", X6_FILE)
with open(X6_OUT_PATH + ".tmp", "w", encoding="utf-8") as f:
    for _r in _x6_rows:
        f.write(json.dumps({k: _r[k] for k in ("q_id", "kind", "prompt", "target")}, ensure_ascii=False) + "\n")
os.replace(X6_OUT_PATH + ".tmp", X6_OUT_PATH)
print("[x6] ローカルに保存した: %s（%.1f MB）" % (X6_OUT_PATH, os.path.getsize(X6_OUT_PATH) / 1e6))

# ---- Hugging Face（非公開のデータセット）に1つのコミットで置く ----
try:
    if _x6_api.file_exists(X6_REPO, X6_FILE, repo_type="dataset") and not X6_OVERWRITE:
        raise RuntimeError("同じ名前のファイルがすでにある: %s（置き換えるなら X6_OVERWRITE = True、別の版にするなら X6_FILE の名前を変える）" % X6_FILE)
    _c = _x6_api.create_commit(repo_id=X6_REPO, repo_type="dataset",
                               operations=[CommitOperationAdd(path_in_repo=X6_FILE, path_or_fileobj=X6_OUT_PATH)],
                               commit_message="sft data v10 prod: %d rows (%s re-retrieved with %s, select %s, inject %s%%, %d questions)" % (
                                   len(_x6_rows), X6_SOURCE[0], RUN_ID, X6_SELECT, X6_INJECT_PCT, _x6_done))
    X6_REVISION = _c.oid
    print("[x6] Hugging Face（非公開）に置いた: %s / %s" % (X6_REPO, X6_FILE))
    print('  [train1.1]（t11_train.sft12prod2.py）に書く値: SFT_DATA_FILE = "%s" / SFT_DATA_REVISION = "%s"' % (X6_FILE, X6_REVISION))
except Exception as _e:
    print("[x6] Hugging Face に置けなかった（%s: %s）。トークン %s の権限は %s。ローカルのファイルは残っているので、左のフォルダからダウンロードしておく"
          "（学習用ノートブックの /content に上げれば [train2.1] はそれを使う）" % (type(_e).__name__, str(_e)[:300], _X6_TOKEN_NAME, _X6_ROLE))
print("[x6] 完了（%.0f 分）" % ((time.time() - _x6_t0) / 60))
