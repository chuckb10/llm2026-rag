# [train2.1 data]（SFT_PROMPT_REPEAT があればプロンプトをその回数並べる。sft09rep は 2）
# 学習データを取得し、推論のとき（[step7.2] の vLLM の chat）と同じチャットテンプレートで文字列にしてからトークンにする。
#   入力: <|im_start|>user\n{プロンプト}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
#   正解: {"answer":"…","chunk_id":…}<|im_end|>   ← 損失はこの部分だけで計算する
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
from collections import Counter

# Hugging Face に置けなかったときは、学習データ作成用ノートブックでダウンロードしたファイルを左のフォルダから /content に上げておく
_local = os.path.join("/content", SFT_DATA_FILE)
if os.path.exists(_local):
    _path = _local
    print("[data] /content に上げた学習データを使う:", _local)
else:
    _path = hf_hub_download(SFT_DATA_REPO, SFT_DATA_FILE, repo_type="dataset", revision=SFT_DATA_REVISION, token=HF_WRITE_TOKEN)
    print("[data] Hugging Face の学習データ（パスの snapshots/ の後がコミット）:", _path)
with open(_path, encoding="utf-8") as f:
    RAW = [json.loads(line) for line in f if line.strip()]
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
EOS = "<|im_end|>"

def encode(rec):
    # SFT_PROMPT_REPEAT 回並べる（提出用ノートブックの [step7.1] の rep2: answer_prompt_fixed の文字列 p を p + "\n\n" + p にする）
    _rep = int(globals().get("SFT_PROMPT_REPEAT", 1) or 1)
    content = "\n\n".join([rec["prompt"]] * _rep)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(rec["target"] + EOS, add_special_tokens=False)["input_ids"]
    return {"ids": p_ids + t_ids, "n_target": len(t_ids), "kind": rec.get("kind")}

t0 = time.time()
TRAIN = [encode(r) for r in RAW]
_too_long = sum(len(x["ids"]) > MAX_SEQ_TOKENS for x in TRAIN)
TRAIN = [x for x in TRAIN if len(x["ids"]) <= MAX_SEQ_TOKENS]
random.Random(SEED).shuffle(TRAIN)
if MAX_TRAIN:
    TRAIN = TRAIN[:MAX_TRAIN]
_lens = sorted(len(x["ids"]) for x in TRAIN)
print("[data] 学習 %d 件（長すぎて除外 %d）/ 型 %s / トークン数 中央値 %d・最大 %d・合計 %.2fM（%.0f s）" % (
    len(TRAIN), _too_long, dict(Counter(x["kind"] for x in TRAIN)), _lens[len(_lens) // 2], _lens[-1],
    sum(_lens) / 1e6, time.time() - t0))
print("[data] 正解の例:", tokenizer.decode(TRAIN[0]["ids"][-TRAIN[0]["n_target"]:]))