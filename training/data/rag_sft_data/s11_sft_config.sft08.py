# [sft-config]（学習データ作成用ノートブックだけのセル。[step1.1 config] の後に実行）sft08 用（2026-11-27）
# 生成モデルの追加学習（LoRA）に使う学習データを、許可データと配布チャンクから機械的に作る。すべて Colab 上で行う。
# 学習用の問題だけを検索に通す（検証用の [step2.3 dev-set] は実行しない）。
# 検索・リランク・プロンプトは提出用と同じもの（[step1.1]〜[step5.1]・[step7.1]）を使う。生成モデル（[step7.2]）は起動しない。
if "generator" in globals():
    raise RuntimeError("生成モデルが GPU に残っている。「ランタイム」→「セッションを再起動」してから実行すること")
DEV_MODE = True
RUN_DIR = WORK_DIR + "/" + RUN_ID + "_sft_data"
SFT_SEED = 3                  # sft08: 乱数の種を変えて、sft02・sft03 と違う問題を作る
SFT_QA_SEED = 3               # sft08: 同上
# [sft2.3] 配布チャンクの先頭チャンクから作る比較・短答の問題
SFT_N_QUESTIONS = 500        # sft08: 比較・短答の規則の問題は少なめ（sft07 のデータの比較型と合わせる）
SFT_MIX = {"birth_which": 0.18, "event_which": 0.12, "death_which": 0.04, "life_which": 0.03,
           "birth_yn": 0.16, "event_yn": 0.08, "pref_yn": 0.08, "pref_which": 0.06,
           "gap_other": 0.07, "single": 0.18}   # job_yn・nation_yn は作らない（いいえの正解が誤りやすい）
assert abs(sum(SFT_MIX.values()) - 1) < 1e-6
# [sft2.4] 許可データ（auto-wiki-qa・JSQuAD）の1ホップと、auto-wiki-qa の2問を連結した2ホップ
SFT_N_ONEHOP_AWQA = 300
SFT_N_ONEHOP_JSQUAD = 100
SFT_N_TWOHOP = 1400           # sft08: 合成型（2段）を増やす（公開 Q&A #57: 許可データの2問を規則で連結するのは可）
# [sft2.5] 記事の先頭チャンクの関係（作者・監督・親会社・出身校など）から作る橋渡しの合成型（2段）と、関係そのものを問う1段の問題
SFT_N_BRIDGE = 1800           # sft08: 合成型（2段）を増やす
SFT_N_REL1 = 300
# [sft7.3] 書き出し
SFT_FRESH = True              # True: 前に書き出した学習データを消して作り直す（False: 同じ問題の分は再利用して続きから）
SFT_SHUFFLE_RATIO = 0.5       # 根拠が検索で入った例のうち、資料の並びを混ぜる割合（根拠を差し込んだ例は必ず混ぜる）
SFT_EXPORT_BATCH = 250        # 何問ずつ検索して書き出すか（途中で切れても、書き出した分から再開できる）
RERANK_CANDIDATES = 40        # 学習データの検索だけ、リランクの候補を減らして速くする（提出用は 80 のまま）
# T4 のリランクは約57組/秒。4,000問で2段目まで含めると約3時間かかる。False にすると2段目を省いて約1時間（根拠が入らない問題は差し込みで補う）
import torch
USE_HOP2 = False  # sft08: 時間を優先して2段目を省く（約1時間）。根拠が入らない問題は差し込みで補う
# sft08: 資料の選び方を提出用ノートブックの当時の設定（imp007〜imp010）に合わせる（このノートブックの [step1.1] は sft01 の時の値のまま）
MAX_PER_TITLE = 3
COVER_MIN_SCORE = 0.0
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
SFT_DATA_FILE = "sft_train_v7_rule2.jsonl"   # sft08 用（sft03 は v2、sft02 は v1）。sft07 のデータと混ぜて学習する
if not HF_USER:
    print("[sft-config] トークンがない: 学習データは Hugging Face に置かず、ローカルに保存するだけにする")
print("[sft-config] 合成 %d・1ホップ %d+%d・2ホップ %d・橋渡し %d・1段の関係 %d → %s/%s / リランク候補 %d / 2段目 %s" % (
    SFT_N_QUESTIONS, SFT_N_ONEHOP_AWQA, SFT_N_ONEHOP_JSQUAD, SFT_N_TWOHOP, SFT_N_BRIDGE, SFT_N_REL1, SFT_DATA_REPO, SFT_DATA_FILE,
    RERANK_CANDIDATES, USE_HOP2))
