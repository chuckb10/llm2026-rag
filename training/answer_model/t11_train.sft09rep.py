# [train1.1 config]（sft09rep: soup から、プロンプトを2回並べた形（推論時の rep2、提出16 で +2.7）で追加学習）
# 生成モデル Qwen/Qwen3.5-0.8B を LoRA で追加学習し、元のファイル構成のまま重みに足し込んで（マージして）Hugging Face に置く。
# 学習データは rag_sft_data.ipynb が作って Hugging Face のデータセットに置いたもの（配布チャンクから機械的に作った質問と、
# 改良版の検索結果・[step7.1] と同じプロンプト）。
import os, json, time, math, random, re, shutil, gc
import torch

BASE_MODEL = "chuckb10/qwen3.5-0.8b-rag-sft"   # sft09rep: soup（提出12・提出16 の回答のモデル）から追加学習する（元は Qwen/Qwen3.5-0.8B）
BASE_REVISION = "61825dd4690466382533a3e65999b28986888f5a"   # soup（sft06・sft07・sft08 の重みの平均）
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
SFT_DATA_FILE = "sft_train_v8_big.jsonl"        # sft09rep: sft08 と同じデータ。プロンプトを推論時の rep2（固定プロンプト全体を2回）の形にして学習する（[train2.1] の SFT_PROMPT_REPEAT）
SFT_DATA_REVISION = "a0b9c714553bdd4f93b5a2fecfb8ac40315ee498"   # sft08 と同じコミット
MODEL_PRIVATE = True                           # 公開するときは False（README のライセンス表記を確認してから）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
# 言語モデルの線形層だけに LoRA を入れる（画像側・埋め込み・出力層は変えない）
LORA_TARGET_REGEX = (r"model\.language_model\.layers\.\d+\.("
                     r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                     r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                     r"mlp\.(gate_proj|up_proj|down_proj))")
LR = 3e-5   # sft09rep: soup の答え方を大きく崩さないよう、sft08 より小さく
SFT_PROMPT_REPEAT = 2   # sft09rep: プロンプトを何回並べるか（提出用ノートブックの [step7.1] の rep2 と同じ形: p + "\n\n" + p）
# 計算の型: bfloat16 が使える GPU（L4・A100）では bfloat16、T4 では float16（損失のスケーリングを使う）
# （is_bf16_supported() はエミュレーションも含めて True を返すので使わない。計算能力 8 以上が bfloat16 のテンソルコアを持つ）
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
SAVE_STEPS = ()          # 途中の LoRA は保存しない（最後は必ず保存する）
# 途中保存と再開: CKPT_EVERY 回の更新ごとに LoRA の重みと最適化の状態を Hugging Face の非公開リポジトリ CKPT_REPO の
# CKPT_TAG/stepN に置く（ランタイムが切れても続きから学習できる）。再開するときは RESUME_STEP に、置いてある一番新しい N を書く
CKPT_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft-ckpt"
CKPT_TAG = "sft09rep"
CKPT_EVERY = 50
RESUME_STEP = None
EPOCHS = 1
GRAD_ACCUM = 16          # 1問ずつ順伝播し、16問ごとに更新する
WARMUP_STEPS = 10
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
MAX_TRAIN = None if ("A100" in _GPU_NAME or "H100" in _GPU_NAME) else (1200 if "L4" in _GPU_NAME else 800)   # sft09rep: A100 は全件（3,345件）、L4 は 1,200件、T4 は 800件（入力が2倍の長さなので時間を抑える）
MAX_SEQ_TOKENS = 7000    # sft09rep: プロンプトが2回で長くなるが、T4 では 8453 トークンの例でメモリが足りなかったので 7000 を超える例は除く（中央値 5476）
SEED = 42
OUT_DIR = "/content/sft_model"

if not HF_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
random.seed(SEED); torch.manual_seed(SEED)
print("base:", BASE_MODEL, BASE_REVISION[:8], "/ data:", SFT_DATA_REPO, "/ out:", SFT_MODEL_REPO, "/ GPU:", torch.cuda.get_device_name(0), "/ 計算の型:", AMP_DTYPE)
