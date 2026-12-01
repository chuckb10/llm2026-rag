# [train1.1 config]（hop2w02: 記事名の役を、学習データを増やした版4 で hop2w01 から続けて学習する）
# 記事名の役 = 提出用ノートブックの [step5.2]（c52_hop2_writer.rep_fix.py）で、質問と1段目の資料から「次に調べる記事の名前」を書く Qwen3.5-0.8B。
# LoRA で追加学習し、元のファイル構成のまま重みに足し込んで（マージして）Hugging Face の同じリポジトリに新しいコミットとして置く。
# 学習データは [hop2w.4 writer-data-v4]（x04_writer_data_v4.py）が作った hop2_writer_v4.jsonl（版3 ＋ 回答のモデルの学習データから機械的に拾った2段の問題）。
# 起点を hop2w01 にした理由:
#   ・T4 で1時間前後に収めると 1,800件ほどしか回せない（hop2w01 は版3 の 1,042件×2周 = 261回の更新で約68分 → 1件 約2秒）。元のモデルからだと、
#     版4（3,000件以上）を hop2w01 と同じ2周させるのに T4 で3時間以上かかり、1,800件・1周では hop2w01（本番 +6.1）より弱くなるおそれがある
#   ・hop2w01 は版3 を2周して名前の書き方（記事名を1つ・「なし」）をすでに覚えている。続きからなら、1周・小さめの学習率で新しい2段の問題を足すだけで済む
#   ・[hop2w.5 writer-eval]（x05_writer_eval.py）で LoRA を切れば hop2w01 そのものになるので、同じモデルの読み込みで hop2w01 と hop2w02 を比べられる
#   心配: 版3 に寄りすぎた癖を引き継ぐ。確認用の正答が hop2w01 を下回ったら [train5.1] に進まない（元のモデルからやり直すなら BASE_MODEL・BASE_REVISION を
#         "Qwen/Qwen3.5-0.8B"・"2fc06364715b967f1860aea9cf38778875588b17" に、LR を 1e-4、EPOCHS を 2 にする。時間は約2倍以上）
# このセルのあとは [train2.1]（t21_data.rep2.py）→ [train3.1]（t31_model.live.py）→ [train4.1]（t41_loop.py）→ [hop2w.5 writer-eval]（x05_writer_eval.py）
# → [train5.1]（t51_merge_upload.hop2w02.py）の順に実行する。
import os, json, time, math, random, re, shutil, gc
import torch

BASE_MODEL = "chuckb10/qwen3.5-0.8b-rag-hop2"   # hop2w02: 記事名の役 hop2w01（提出用ノートブックの [step5.2] で使っているもの）から続けて学習する（元は Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17）
BASE_REVISION = "22e5824218e6f161254084a2c8ed1b5f9666b450"   # hop2w01（版3・2周、2026-11-25）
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
SFT_MODEL_REPO = HF_USER + "/qwen3.5-0.8b-rag-hop2"  # 学習したモデル（記事名の役。回答のモデルとは別のリポジトリ）
SFT_DATA_FILE = "hop2_writer_v4.jsonl"          # hop2w02: [hop2w.4 writer-data-v4] が置いた版4（{prompt, target, kind}。target は記事名か「なし」）
SFT_DATA_REVISION = None   # ★アップロード後に入れる: [hop2w.4 writer-data-v4] が表示したコミットを書く（学習の記録を残すため）
if SFT_DATA_REVISION is None and globals().get("X4_REVISION"):   # 同じセッションで [hop2w.4] を先に実行していれば、そのコミットを使う
    SFT_DATA_REVISION = X4_REVISION
print("[config] 学習データ: %s @ %s" % (SFT_DATA_FILE, SFT_DATA_REVISION or "（最新。コミットを書いていない）"))
MODEL_PRIVATE = True                           # 公開するときは False（README のライセンス表記を確認してから）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
# 言語モデルの線形層だけに LoRA を入れる（画像側・埋め込み・出力層は変えない）
LORA_TARGET_REGEX = (r"model\.language_model\.layers\.\d+\.("
                     r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                     r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                     r"mlp\.(gate_proj|up_proj|down_proj))")
LR = 5e-5   # hop2w02: hop2w01（元のモデルから 1e-4）の続きなので半分にする（書き方を崩さずに新しい例を足す。sft09rep の続きの学習は 3e-5 だった）
SFT_PROMPT_REPEAT = 1   # hop2w02: 学習のプロンプトは1回（hop2w01 と同じ形）。提出用ノートブックの [step5.2] は2回並べるが、hop2w01 も1回で学習して本番で2回の形で使っている。
                        # 変えるのはデータだけにして hop2w01 と比べる。2 にすると1件の長さが2倍になり、同じ時間で回せる件数が半分になる
# 計算の型: bfloat16 が使える GPU（L4・A100）では bfloat16、T4 では float16（損失のスケーリングを使う）
# （is_bf16_supported() はエミュレーションも含めて True を返すので使わない。計算能力 8 以上が bfloat16 のテンソルコアを持つ）
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
SAVE_STEPS = ()          # 途中の LoRA は保存しない（最後は必ず保存する）
# 途中保存と再開: CKPT_EVERY 回の更新ごとに LoRA の重みと最適化の状態を Hugging Face の非公開リポジトリ CKPT_REPO の
# CKPT_TAG/stepN に置く（ランタイムが切れても続きから学習できる）。再開するときは RESUME_STEP に、置いてある一番新しい N を書く
CKPT_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft-ckpt"
CKPT_TAG = "hop2w02"
CKPT_EVERY = 50
RESUME_STEP = None
EPOCHS = 1               # hop2w02: 続きからなので1周
GRAD_ACCUM = 8           # 1問ずつ順伝播し、8問ごとに更新する
WARMUP_STEPS = 10
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
# hop2w02: 時間の見積もり。hop2w01 は T4 で 版3 の 1,042件×2周 = 2,084件分を約68分 → 1件 約2.0秒（入力は資料5件×600字まで・プロンプト1回）。
# 版4 の行も同じ形（資料5件×600字まで）なので、T4 は 1,800件（約60分）。L4 は T4 の 1.5倍ほどとみて 2,800件、A100 は全件。
# L4・A100 の件数は見込みで、実測していない。[train3.1] が表示する「学習全体の見込み」を見て、長すぎれば減らす
# （[train2.1] が混ぜてから先頭を取るので、版3 の行と足した行の割合はファイルと同じ。版3 の行は hop2w01 が学習済みで、書き方を保つ復習になる）
MAX_TRAIN = None if ("A100" in _GPU_NAME or "H100" in _GPU_NAME) else (2800 if "L4" in _GPU_NAME else 1800)
MAX_SEQ_TOKENS = 7000    # これより長い例は除く（[step7.1] の max_model_len 8192 より短く）
SEED = 42
OUT_DIR = "/content/sft_model"

if not HF_USER:
    raise ValueError("Hugging Face のトークン（Colab のシークレット HF_WRITE_TOKEN か HF_READ_TOKEN）が読めない")
random.seed(SEED); torch.manual_seed(SEED)
print("base:", BASE_MODEL, BASE_REVISION[:8], "/ data:", SFT_DATA_REPO, "/ out:", SFT_MODEL_REPO, "/ GPU:", torch.cuda.get_device_name(0), "/ 計算の型:", AMP_DTYPE)
