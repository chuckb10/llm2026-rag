# [train1.1 config]（sft12prod2: sft11prod から、x06 の2回目（v11_prod2。1回目と重ならない別の質問）の資料で続けて学習）
# 生成モデル Qwen/Qwen3.5-0.8B を LoRA で追加学習し、元のファイル構成のまま重みに足し込んで（マージして）Hugging Face に置く。
# 学習データは x06 が作ったもの（規則で作った学習の質問と、その検索の結果・[step7.1] と同じプロンプト）。
import os, json, time, math, random, re, shutil, gc
import torch

BASE_MODEL = "chuckb10/qwen3.5-0.8b-rag-sft"   # sft12prod2: 次の BASE_REVISION（sft11prod）から追加学習する（元は Qwen/Qwen3.5-0.8B）
BASE_REVISION = "48b062ce932364f8fb2046f8ca9ae410b882cec1"   # sft11prod（sft09rep から x06 の1回目 714件で追加学習、2026-11-30）
if not BASE_REVISION:
    raise ValueError("BASE_REVISION に sft11prod のコミットを書くこと")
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
SFT_DATA_FILE = "sft_train_v11_prod2.jsonl"   # sft12prod2: x06 の2回目が、v2 の質問を検索に通して作ったもの。/content にあればそれを使う
SFT_DATA_REVISION = None   # sft12prod2: [x6] が表示したコミット（40桁）をここに書く（Hugging Face に置けなかったときは /content のファイルを使う）
if SFT_DATA_REVISION is None and not os.path.exists(os.path.join("/content", SFT_DATA_FILE)):
    raise ValueError("SFT_DATA_REVISION に [x6 prod-sft-data] が表示したコミットを書くこと（Hugging Face に置けなかったときは、ファイルを /content に上げる）")
MODEL_PRIVATE = True                           # 公開するときは False（README のライセンス表記を確認してから）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
# 言語モデルの線形層だけに LoRA を入れる（画像側・埋め込み・出力層は変えない）
LORA_TARGET_REGEX = (r"model\.language_model\.layers\.\d+\.("
                     r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                     r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                     r"mlp\.(gate_proj|up_proj|down_proj))")
LR = 3e-5   # sft11prod: sft09rep の答え方を大きく崩さないよう、sft09rep・sft10short と同じ
SFT_PROMPT_REPEAT = 2   # sft09rep: プロンプトを何回並べるか（提出用ノートブックの [step7.1] の rep2 と同じ形: p + "\n\n" + p）
# 計算の型: bfloat16 が使える GPU（L4・A100）では bfloat16、T4 では float16（損失のスケーリングを使う）
# （is_bf16_supported() はエミュレーションも含めて True を返すので使わない。計算能力 8 以上が bfloat16 のテンソルコアを持つ）
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
SAVE_STEPS = ()          # 途中の LoRA は保存しない（最後は必ず保存する）
# 途中保存と再開: CKPT_EVERY 回の更新ごとに LoRA の重みと最適化の状態を Hugging Face の非公開リポジトリ CKPT_REPO の
# CKPT_TAG/stepN に置く（ランタイムが切れても続きから学習できる）。再開するときは RESUME_STEP に、置いてある一番新しい N を書く
CKPT_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft-ckpt"
CKPT_TAG = "sft12prod2"
CKPT_EVERY = 10          # sft11prod: T4 は更新が 38回ほどなので、10回ごとに置く（50 のままだと途中保存が1回もない）
RESUME_STEP = None
EPOCHS = 1
GRAD_ACCUM = 16          # 1問ずつ順伝播し、16問ごとに更新する
WARMUP_STEPS = 10
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
MAX_TRAIN = None if ("A100" in _GPU_NAME or "H100" in _GPU_NAME) else (1200 if "L4" in _GPU_NAME else 760)   # sft11prod（600 → 760: x06 の1回目が約700件になる見込みなので全部使う。T4 で約103分）: T4 は元 600件（約38回の更新・約1.5時間。sft09rep は同じ rep2 の形で T4 800件・50回の更新が 117分 = 1件 約8.8秒）。データは [x6] の X6_N = 800 のとき 600〜700件の見込み。[train3.1] の見込みを見て調整
MAX_SEQ_TOKENS = 7000    # sft11prod: sft09rep と同じ（T4 では 8453 トークンの例でメモリが足りなかった）。推論時と同じ資料8件・2回並べた形で、超える例は除く（[train2.1] が件数を表示する）
SEED = 42
OUT_DIR = "/content/sft_model"

if not HF_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
random.seed(SEED); torch.manual_seed(SEED)
print("base:", BASE_MODEL, BASE_REVISION[:8], "/ data:", SFT_DATA_REPO, "/ out:", SFT_MODEL_REPO, "/ GPU:", torch.cuda.get_device_name(0), "/ 計算の型:", AMP_DTYPE)
