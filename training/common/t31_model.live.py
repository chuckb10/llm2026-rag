# [train3.1 model]
# 重みは float32 で読み込み、計算だけ AMP_DTYPE（T4 は float16、L4・A100 は bfloat16）。LoRA の重みも float32 で持つ。
# 損失は正解の部分のトークンだけで計算する（語彙が約25万あるので、全位置の出力を作るとメモリが足りない）。
# causal-conv1d が入っていないので、線形注意の畳み込みは torch の conv1d で計算される。cuDNN を使うと入力の長さごとに
# 実行計画をメモリ（RAM）に溜め込み（長さの違う例1問ごとに約11MB、2600問で20GB超）、RAM が尽きて学習が止まりかける。
# cuDNN を切ると増えなくなる（Colab で確認。速さはほぼ同じ）
torch.backends.cudnn.enabled = False
from transformers import AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

base_dir = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
model = AutoModelForImageTextToText.from_pretrained(base_dir, dtype=torch.float32).to("cuda")
model.config.use_cache = False
lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=LORA_TARGET_REGEX, bias="none")
model = get_peft_model(model, lora_cfg)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.print_trainable_parameters()
_n_lora = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
print("[model] LoRA を入れた層: %d / 型 %s" % (_n_lora, type(model.base_model.model).__name__))
# Qwen3.5-0.8B は24層（全注意6層×4 + 線形注意18層×3 + MLP 24層×3 = 150）。名前が変わって一部に当たらないと数が減る
if _n_lora != 150:
    raise RuntimeError("LoRA を入れた層の数が 150 でない: %d（LORA_TARGET_REGEX を確かめる）" % _n_lora)
model.train()   # gradient checkpointing は学習モードのときだけ効く（下の動作確認のメモリと時間も学習と同じ条件で測る）

def target_loss(x):
    ids = torch.tensor([x["ids"]], device="cuda")
    T = x["n_target"]
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        out = model(input_ids=ids, logits_to_keep=T + 1, use_cache=False)
    logits = out.logits[0, :-1].float()          # 正解の各トークンを予測する位置の出力
    labels = ids[0, -T:]
    return torch.nn.functional.cross_entropy(logits, labels)

# 動作確認: 一番長い例で順伝播と逆伝播の時間とメモリを測る
_x = max(TRAIN, key=lambda x: len(x["ids"]))
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
_l = target_loss(_x); _l.backward(); torch.cuda.synchronize()
_sec = time.time() - t0
model.zero_grad(set_to_none=True)
_tok_per_s = len(_x["ids"]) / _sec
_est = sum(len(x["ids"]) for x in TRAIN) * EPOCHS / _tok_per_s / 60
print("[model] 最長 %d トークン: loss %.3f / %.1f s / 最大メモリ %.1f GB / 学習全体の見込み 約 %.0f 分" % (
    len(_x["ids"]), _l.item(), _sec, torch.cuda.max_memory_allocated() / 1e9, _est))