# [sft-config]（学習データ作成用ノートブックだけのセル。[step1.1 config] の後に実行）
# 生成モデルの追加学習（LoRA）に使う学習データを、許可データと配布チャンクから機械的に作る。すべて Colab 上で行う。
# 学習用の問題だけを検索に通す（検証用の [step2.3 dev-set] は実行しない）。
# 検索・リランク・プロンプトは提出用と同じもの（[step1.1]〜[step5.1]・[step7.1]）を使う。生成モデル（[step7.2]）は起動しない。
if "generator" in globals():
    raise RuntimeError("生成モデルが GPU に残っている。「ランタイム」→「セッションを再起動」してから実行すること")
DEV_MODE = True
RUN_DIR = WORK_DIR + "/" + RUN_ID + "_sft_data"
SFT_SEED = 0                  # 合成問題（[sft2.3]）の乱数
SFT_QA_SEED = 0               # 許可データからの抽出（[sft2.4]）の乱数
# [sft2.3] 配布チャンクの先頭チャンクから作る比較・短答の問題
SFT_N_QUESTIONS = 1000       # sft03: 2段目・記事名の役ありの検索で作るので、全体を約2,800問に抑える（sft02 は 1500）
SFT_MIX = {"birth_which": 0.18, "event_which": 0.12, "death_which": 0.04, "life_which": 0.03,
           "birth_yn": 0.16, "event_yn": 0.08, "pref_yn": 0.08, "pref_which": 0.06,
           "gap_other": 0.07, "single": 0.18}   # job_yn・nation_yn は作らない（いいえの正解が誤りやすい）
assert abs(sum(SFT_MIX.values()) - 1) < 1e-6
# [sft2.4] 許可データ（auto-wiki-qa・JSQuAD）の1ホップと、auto-wiki-qa の2問を連結した2ホップ
SFT_N_ONEHOP_AWQA = 400
SFT_N_ONEHOP_JSQUAD = 200
SFT_N_TWOHOP = 900            # sft02: 連結の条件をゆるめた（v0 は条件が厳しく 282問だった）
# [sft2.5] 記事の先頭チャンクの関係（作者・監督・親会社・出身校など）から作る橋渡しの合成型（2段）と、関係そのものを問う1段の問題
SFT_N_BRIDGE = 1200
SFT_N_REL1 = 200
# [sft7.3] 書き出し
SFT_FRESH = True              # True: 前に書き出した学習データを消して作り直す（False: 同じ問題の分は再利用して続きから）
SFT_SHUFFLE_RATIO = 0.5       # 根拠が検索で入った例のうち、資料の並びを混ぜる割合（根拠を差し込んだ例は必ず混ぜる）
SFT_EXPORT_BATCH = 250        # 何問ずつ検索して書き出すか（途中で切れても、書き出した分から再開できる）
RERANK_CANDIDATES = 40        # 学習データの検索だけ、リランクの候補を減らして速くする（提出用は 80 のまま）
# T4 のリランクは約57組/秒。4,000問で2段目まで含めると約3時間かかる。False にすると2段目を省いて約1時間（根拠が入らない問題は差し込みで補う）
import torch
USE_HOP2 = True   # sft03: 推論時と同じく2段目まで使う（記事名の役 [step5.2] も入れる）。T4 で約2〜2.5時間
# Hugging Face のトークン（Colab のシークレット）。HF_WRITE_TOKEN → HF_READ_TOKEN の順に調べ、書き込みの権限があるものを優先する（HF_TOKEN は使わない）。
# ユーザー名とトークンの権限はトークンから調べる（置く操作には書き込みの権限が要る）。
# 先に左の鍵アイコン（シークレット）で、このノートブックからのアクセスをオンにしておく（オフだと許可の画面が出て、押すまで止まる）
from google.colab import userdata
from huggingface_hub import HfApi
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
    if _RANK.get(_role, 0) >= 1:   # 書き込みできそうなトークンが見つかったら、残りのシークレットは読まない（読むたびに許可の画面が出ることがある）
        break
print("[hf] シークレット: %s / ユーザー: %s / トークンの権限: %s" % (HF_TOKEN_NAME, HF_USER or "（トークンなし）", HF_TOKEN_ROLE))
if HF_USER and HF_TOKEN_ROLE != "write":
    print("[hf] 書き込みの権限があるとは限らない（%s）。Hugging Face に置くところで失敗したら、書き込みの権限のあるトークンをシークレット HF_WRITE_TOKEN に登録する" % HF_TOKEN_ROLE)
# ほかのセルのモデルのダウンロードでも同じトークンを使う（huggingface_hub がシークレット HF_TOKEN を自動で読みにいき、許可の画面で止まるのを防ぐ）
if HF_WRITE_TOKEN:
    import os
    os.environ["HF_TOKEN"] = HF_WRITE_TOKEN
    try:
        import huggingface_hub.utils._auth as _hfa
        _hfa._IS_GOOGLE_COLAB_CHECKED, _hfa._GOOGLE_COLAB_SECRET = True, HF_WRITE_TOKEN
    except Exception:
        pass
SFT_DATA_REPO = HF_USER + "/llm2026-rag-sft-data"   # 学習データの置き場所（非公開のデータセット）
SFT_DATA_FILE = "sft_train_v2.jsonl"   # sft03 用（sft02 は sft_train_v1.jsonl、sft01 は sft_train.jsonl）
if not HF_USER:
    print("[sft-config] トークンがない: 学習データは Hugging Face に置かず、ローカルに保存するだけにする")
print("[sft-config] 合成 %d・1ホップ %d+%d・2ホップ %d・橋渡し %d・1段の関係 %d → %s/%s / リランク候補 %d / 2段目 %s" % (
    SFT_N_QUESTIONS, SFT_N_ONEHOP_AWQA, SFT_N_ONEHOP_JSQUAD, SFT_N_TWOHOP, SFT_N_BRIDGE, SFT_N_REL1, SFT_DATA_REPO, SFT_DATA_FILE,
    RERANK_CANDIDATES, USE_HOP2))
