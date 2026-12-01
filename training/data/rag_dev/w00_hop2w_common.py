# [hop2w.0 common]（検証用ノートブックだけのセル。[step2.3] の後・[step5.1] の前に実行する）
# 2段目の検索で「次に調べる記事名」を書くモデル（記事名の役。Qwen3.5-0.8B の LoRA）の共通部分と、Hugging Face（非公開）への保存。
#   - 検証の結果とリランクのスコアを Hugging Face の非公開データセット DEV_STORE_REPO に置く（ランタイムが切れても残す）
#   - 置いてあるリランクのスコア（rerank_cache_*.pkl）を LOCAL_DATA に戻す（[step5.1] が読み込み、同じ組は計算し直さない）
#   - 記事名の役のプロンプト（学習データの作成・検証・本番で同じものを使う。固定の例は入れない）
# このノートブックでは本番の質問を読み込まないので、置くのは許可データ（JEMHopQA）の質問のスコアと結果だけ。
import pickle, hashlib, shutil, itertools
from huggingface_hub import HfApi, hf_hub_download

# Hugging Face のトークン: HF_WRITE_TOKEN → HF_READ_TOKEN の順に調べ、書き込みの権限があるものを使う（HF_TOKEN は使わない）
_RANK = {"write": 2, "fineGrained": 1}
HF_WRITE_TOKEN, HF_USER, _ROLE_BEST = None, "", None
for _n in ("HF_WRITE_TOKEN", "HF_READ_TOKEN"):
    try:
        from google.colab import userdata
        _t = userdata.get(_n)
    except Exception:
        _t = None
    if not _t:
        continue
    try:
        _who = HfApi(token=_t).whoami()
    except Exception as _e:
        print("[hf] シークレット %s のトークンは使えない（%s）" % (_n, type(_e).__name__))
        continue
    _role = _who.get("auth", {}).get("accessToken", {}).get("role")
    if HF_WRITE_TOKEN is None or _RANK.get(_role, 0) > _RANK.get(_ROLE_BEST, 0):
        HF_WRITE_TOKEN, HF_USER, _ROLE_BEST = _t, _who.get("name", ""), _role
    if _RANK.get(_role, 0) >= 1:
        break
if not HF_WRITE_TOKEN:
    raise ValueError("Hugging Face のトークン（シークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
print("[hf] ユーザー: %s / トークンの権限: %s" % (HF_USER, _ROLE_BEST))

DEV_STORE_REPO = HF_USER + "/llm2026-rag-dev-store"   # 検証の結果・リランクのスコアの置き場（非公開のデータセット）
_HF = HfApi(token=HF_WRITE_TOKEN)
_HF.create_repo(DEV_STORE_REPO, repo_type="dataset", private=True, exist_ok=True)

def hf_put(local_path, path_in_repo, repo=None, msg=None):
    # ファイルを Hugging Face の非公開データセットに置く。置けなくても止めない。戻り値はコミットのハッシュ（置けなければ None）
    try:
        info = _HF.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=repo or DEV_STORE_REPO,
                               repo_type="dataset", commit_message=msg or ("put " + path_in_repo))
        oid = getattr(info, "oid", None)
        print("[hf] %s を %s に置いた（%.1f MB・コミット %s）" % (path_in_repo, repo or DEV_STORE_REPO,
                                                         os.path.getsize(local_path) / 1e6, (oid or "")[:12]))
        return oid
    except Exception as e:
        print("[hf] %s を置けなかった（%s: %s）" % (path_in_repo, type(e).__name__, str(e)[:200]))
        return None

def hf_get(path_in_repo, local_path, repo=None):
    try:
        p = hf_hub_download(repo or DEV_STORE_REPO, path_in_repo, repo_type="dataset", token=HF_WRITE_TOKEN)
        shutil.copy(p, local_path)
        return True
    except Exception as e:
        print("[hf] %s を取れなかった（%s: %s）" % (path_in_repo, type(e).__name__, str(e)[:200]))
        return False

# 置いてあるリランクのスコアを戻す（[step5.1] の RERANK_CACHE_PATH と同じ名前で LOCAL_DATA に置く）
os.makedirs(LOCAL_DATA, exist_ok=True)
try:
    _store_files = _HF.list_repo_files(DEV_STORE_REPO, repo_type="dataset")
except Exception:
    _store_files = []
for _f in _store_files:
    if _f.startswith("cache/rerank_cache_") and _f.endswith(".pkl"):
        _dst = os.path.join(LOCAL_DATA, _f.split("/")[-1])
        if not os.path.exists(_dst) and hf_get(_f, _dst):
            print("[hf] リランクのスコアを戻した: %s（%.1f MB）" % (_dst, os.path.getsize(_dst) / 1e6))

def put_rerank_cache():
    # [step5.1] のリランクのスコアを Hugging Face に置く（検証用ノートブックだけ。許可データの質問のスコア）
    if RERANK_CACHE_PATH and os.path.exists(RERANK_CACHE_PATH):
        hf_put(RERANK_CACHE_PATH, "cache/" + os.path.basename(RERANK_CACHE_PATH))

# ---- 記事名の役 ----
WRITER_TOP_CHUNKS = 5     # 記事名の役に渡す1段目の上位チャンク数（リランクのスコア順）
WRITER_CHARS = 600        # 各チャンクの本文の先頭から渡す文字数（配布チャンクは約500字なので、ほぼ全文）
WRITER_NONE = "なし"      # 次に調べる記事がないときの答え

def writer_prompt(question, cids):
    ctx = "\n\n".join("[%d] %s\n%s" % (i + 1, chunk_of(c)["title"], chunk_of(c)["text"][:WRITER_CHARS])
                      for i, c in enumerate(cids))
    return ("質問に答えるには、複数の記事をたどる必要があることがある。資料と質問を読み、"
            "答えを見つけるために次に調べるべき記事の名前（人物・作品・会社・組織・場所など）を1つだけ書く。"
            "質問の答えそのもの（年・日付・数など）は書かない。説明は書かない。"
            "質問に名前が出てくる記事だけで答えられ、ほかに調べる記事がなければ「%s」と書く。"
            "\n\n資料:\n%s\n\n質問: %s\n\n次に調べる記事の名前:" % (WRITER_NONE, ctx, question))

def hop1_ranked(questions, label):
    # run_retrieval の1段目と同じ手順（各検索＋記事名の照合 → 統合 → リランク）で、質問ごとに
    # （質問に出てくる記事, 1段目の候補をリランクのスコア順に並べたもの）を返す。埋め込みの検索結果が要る（DENSE_RESULTS）
    states = []
    for q in questions:
        ents = question_entities(q) if USE_TITLE_MATCH else []
        results = {name: SEARCHERS[name](q) for name in RETRIEVERS}
        title_list = []
        if ents:
            groups = [article_chunks_for(aid, q, TITLE_CHUNKS_PER_ENTITY) for aid in ents]
            title_list = [c for row in itertools.zip_longest(*groups) for c in row if c is not None]
            results["title"] = [(c, 0.0) for c in title_list]
        hop1 = list(dict.fromkeys(fuse(results)[:RERANK_CANDIDATES] + title_list))
        states.append((q, ents, hop1))
    rerank_pairs([(q, c) for q, _, hop1 in states for c in hop1], label)
    return {q: (ents, sorted(hop1, key=lambda c: (-RERANK_CACHE[(q, c)], c))) for q, ents, hop1 in states}

def add_dense_queries(questions):
    # [step4.1] で検索していない質問の埋め込み検索をして、DENSE_RESULTS・QUERY_VECS に足す
    new = [q for q in dict.fromkeys(questions) if q not in DENSE_RESULTS[DENSE_NAMES[0]]]
    for name in DENSE_NAMES:
        t0 = time.time()
        DENSE_RESULTS[name].update(search_dense_index(name, new))
        print("[dense] %s: %d 問を追加（%.0f s）" % (name, len(new), time.time() - t0))

print("[hop2w] 共通部分を用意した / 置き場 %s / 戻したファイル %d" % (
    DEV_STORE_REPO, sum(1 for f in _store_files if f.startswith("cache/"))))
