# [train5.1 merge-upload]
# 学習した LoRA を元の重みに足し込み（マージし）、元のモデルと同じファイル構成・同じ重みの名前・同じ形で Hugging Face に置く。
# 元の safetensors を読み、LoRA を入れた線形層の重みだけを W + (B @ A) × scaling に置き換える。ほかのファイルはそのまま写す
# （README.md だけは、このモデルの説明に置き換える）。置いたコミットのハッシュを [step7.1] の GENERATOR の revision に書く。
# 書き換えた重みだけは float16 で保存する（元の bfloat16 に丸めると LoRA の小さな差分が消える。推論は float16 なので精度は落ちない）。
# MERGE_FROM: "lora_final" | "lora_step150" など（[train4.1] が保存したもの）。None なら学習していない重みをそのまま置く（往復の確認用）
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import HfApi
from peft.utils import load_peft_weights, set_peft_model_state_dict

MERGE_FROM = "lora_final"
MERGED_DIR = os.path.join(OUT_DIR, "merged")
shutil.rmtree(MERGED_DIR, ignore_errors=True)
os.makedirs(MERGED_DIR)

# ---- LoRA の差分を、元の重みの名前で集める ----
_deltas = {}
if MERGE_FROM:
    _res = set_peft_model_state_dict(model, load_peft_weights(os.path.join(OUT_DIR, MERGE_FROM)))
    _bad = list(_res.unexpected_keys) + [k for k in _res.missing_keys if "lora_" in k]
    if _bad:   # peft は名前が合わなくても黙って読み飛ばすので、ここで確かめる
        raise RuntimeError("%s の LoRA を読み込めなかった重みがある: %s" % (MERGE_FROM, _bad[:5]))
    for _name, _mod in model.named_modules():
        if hasattr(_mod, "lora_A") and "default" in _mod.lora_A:
            _A = _mod.lora_A["default"].weight.detach().float()
            _B = _mod.lora_B["default"].weight.detach().float()
            _deltas[_name.replace("base_model.model.", "", 1) + ".weight"] = ((_B @ _A) * _mod.scaling["default"]).cpu()

_src_files = []
for _root, _dirs, _files in os.walk(base_dir):
    for _fn in _files:
        _src_files.append(os.path.relpath(os.path.join(_root, _fn), base_dir))
_orig_keys = {}
for _rel in _src_files:
    if _rel.endswith(".safetensors"):
        with safe_open(os.path.join(base_dir, _rel), "pt") as f:
            for k in f.keys():
                _orig_keys[k] = _rel

# 学習時の名前（transformers が読み込んだ後の名前）を、元のファイルの名前に対応づける。
# 同じ名前がなければ、「layers.番号.以降」が一致し、画像側（visual）・mtp でない名前がちょうど1つのときだけ使う
_resolved = {}
for k, d in _deltas.items():
    if k in _orig_keys:
        _resolved[k] = d
        continue
    m = re.search(r"layers\.\d+\..+$", k)
    cands = [o for o in _orig_keys if m and o.endswith(m.group(0)) and "visual" not in o and "mtp" not in o]
    if len(cands) != 1:
        raise RuntimeError("LoRA の重み %s に対応する元の重みが一意に決まらない: %s" % (k, cands[:5]))
    _resolved[cands[0]] = d
print("[merge] LoRA を足し込む重み: %d（元のモデル: %d ファイル・重み %d 個）/ MERGE_FROM = %s" % (
    len(_resolved), len(_src_files), len(_orig_keys), MERGE_FROM))

MERGED_DTYPE = torch.float16
_changed, _errs = 0, []
for _rel in _src_files:
    _src, _dst = os.path.join(base_dir, _rel), os.path.join(MERGED_DIR, _rel)
    os.makedirs(os.path.dirname(_dst), exist_ok=True)
    if _rel.endswith(".safetensors"):
        _tensors = {}
        with safe_open(_src, "pt") as f:
            _meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in _resolved:
                    if tuple(t.shape) != tuple(_resolved[k].shape):
                        raise RuntimeError("形が違う: %s 元 %s / LoRA %s" % (k, tuple(t.shape), tuple(_resolved[k].shape)))
                    _new = (t.float() + _resolved[k]).to(MERGED_DTYPE)
                    _err = ((_new.float() - t.float()) - _resolved[k]).norm() / (_resolved[k].norm() + 1e-12)
                    _errs.append(float(_err))
                    t = _new
                    _changed += 1
                _tensors[k] = t.contiguous()
        save_file(_tensors, _dst, metadata=_meta)
    elif _rel != "README.md":
        shutil.copyfile(_src, _dst)
if _changed != len(_resolved):
    raise RuntimeError("足し込めた重みの数が合わない: %d / %d" % (_changed, len(_resolved)))
if _errs:
    print("[merge] 保存の丸めで失った LoRA の差分の割合: 平均 %.4f・最大 %.4f（%s で保存）" % (sum(_errs) / len(_errs), max(_errs), MERGED_DTYPE))

with open(os.path.join(MERGED_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write("---\nbase_model: %s\nlicense: apache-2.0\n---\n\n" % ("Qwen/Qwen3.5-0.8B" if BASE_MODEL.startswith(HF_USER + "/") else BASE_MODEL)
            + "# %s\n\n" % SFT_MODEL_REPO.split("/")[-1]
            + "%s（revision %s）を LoRA（r=%d, alpha=%d）で追加学習し、元の重みに足し込んだモデル。\n"
              "LLM講座2 2026 最終課題（日本語 Wikipedia の RAG）で、資料から短い答えと根拠のチャンクIDを JSON で出すために学習した。\n\n"
              "学習データ（すべて Google Colab 上で機械的に作成）:\n"
              "- cl-nagoya/auto-wiki-qa（CC BY-SA 4.0）\n- JSQuAD（JGLUE v1.3, CC BY-SA 4.0）\n"
              "- 講座が配布した日本語 Wikipedia のチャンク（CC BY-SA 4.0）から規則で作った問題\n"
              "- JEMHopQA（CC BY-SA 4.0）の train のうち、配布チャンクで根拠を確かめられる問題（sft04 から）\n"
              "- JEMHopQA（CC BY-SA 4.0）の train の導出を固定の型に機械的に当てはめた問題。根拠は配布チャンク（sft06〜sft08）\n" % (BASE_MODEL, BASE_REVISION, LORA_R, LORA_ALPHA))

_api = HfApi(token=HF_WRITE_TOKEN)
_api.create_repo(SFT_MODEL_REPO, private=MODEL_PRIVATE, exist_ok=True)
_commit = _api.upload_folder(folder_path=MERGED_DIR, repo_id=SFT_MODEL_REPO,
                             commit_message="merge %s (data %s)" % (MERGE_FROM or "no-train", SFT_DATA_FILE))
SFT_REVISION = _commit.oid
print("[merge] Hugging Face に置いた（非公開: %s）" % MODEL_PRIVATE)
print('  [step7.1] の GENERATOR に書く値: "model": "%s", "revision": "%s"' % (SFT_MODEL_REPO, SFT_REVISION))
