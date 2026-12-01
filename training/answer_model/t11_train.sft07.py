# [train1.1 config]
# 生成モデル Qwen/Qwen3.5-0.8B を LoRA で追加学習し、元のファイル構成のまま重みに足し込んで（マージして）Hugging Face に置く。
# 学習データは rag_sft_data.ipynb が作って Hugging Face のデータセットに置いたもの（配布チャンクから機械的に作った質問と、
# 改良版の検索結果・[step7.1] と同じプロンプト）。
import os, json, time, math, random, re, shutil, gc
import torch

BASE_MODEL = "chuckb10/qwen3.5-0.8b-rag-sft"   # sft07: sft06（本番 0.66777・今の最高）から追加学習する（元は Qwen/Qwen3.5-0.8B）
BASE_REVISION = "5d114299f67cf47fa1d0fcb49a61ad3fbe03e437"   # sft06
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
SFT_DATA_REPO = HF_USER + "/llm2026-rag-sft-data"    # 学習データ（非公開のデータセット）
SFT_MODEL_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft"   # 学習したモデル
SFT_DATA_FILE = "sft_train_v6_comp.jsonl"       # sft07: sft06 のデータを組み替え（1段・2段の問い方を答えの形に合わせる・比較の日付 150・190問×2・v1 120。このノートブックの [train1.0] が作る）
SFT_DATA_REVISION = "37d6985508441143d1b90a8ec7ebbf71684f6660"   # [train1.0] が表示したコミット（2026-11-27、1,224件）
MODEL_PRIVATE = True                           # 公開するときは False（README のライセンス表記を確認してから）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
# 言語モデルの線形層だけに LoRA を入れる（画像側・埋め込み・出力層は変えない）
LORA_TARGET_REGEX = (r"model\.language_model\.layers\.\d+\.("
                     r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                     r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                     r"mlp\.(gate_proj|up_proj|down_proj))")
LR = 5e-5   # sft07: sft04・sft06 と同じ
# 計算の型: bfloat16 が使える GPU（L4・A100）では bfloat16、T4 では float16（損失のスケーリングを使う）
# （is_bf16_supported() はエミュレーションも含めて True を返すので使わない。計算能力 8 以上が bfloat16 のテンソルコアを持つ）
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
SAVE_STEPS = ()          # 途中の LoRA は保存しない（最後は必ず保存する）
# 途中保存と再開: CKPT_EVERY 回の更新ごとに LoRA の重みと最適化の状態を Hugging Face の非公開リポジトリ CKPT_REPO の
# CKPT_TAG/stepN に置く（ランタイムが切れても続きから学習できる）。再開するときは RESUME_STEP に、置いてある一番新しい N を書く
CKPT_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft-ckpt"
CKPT_TAG = "sft07"
CKPT_EVERY = 50
RESUME_STEP = None
EPOCHS = 1
GRAD_ACCUM = 16          # 1問ずつ順伝播し、16問ごとに更新する
WARMUP_STEPS = 10
MAX_TRAIN = None         # 例: 200 にすると先頭200件だけで学習する（動作確認用）
MAX_SEQ_TOKENS = 7000    # これより長い例は除く（[step7.1] の max_model_len 8192 より短く）
SEED = 42
OUT_DIR = "/content/sft_model"

if not HF_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
random.seed(SEED); torch.manual_seed(SEED)
print("base:", BASE_MODEL, BASE_REVISION[:8], "/ data:", SFT_DATA_REPO, "/ out:", SFT_MODEL_REPO, "/ GPU:", torch.cuda.get_device_name(0), "/ 計算の型:", AMP_DTYPE)
