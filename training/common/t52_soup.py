# [train6.1 soup]（学習用ノートブックの一時セル。GPU は使わない。[train1.1] の Hugging Face のトークンの後に実行する）
# 回答のモデルの重みの平均（model soup）。同じ元のモデル（Qwen3.5-0.8B）から追加学習した開発モデル sft06・sft07・sft08 の
# 重みを、ファイルの構成はそのままに要素ごとに平均して、新しいコミットとして置く。データは使わない（学習ではなく重みの計算だけ）。
# 全モデルで同じ重み（LoRA を入れていない層）は、そのまま1つ目のものを使う。
import os, json, shutil, torch
from huggingface_hub import snapshot_download, HfApi
from safetensors import safe_open
from safetensors.torch import save_file

SOUP_REPO = HF_USER + "/qwen3.5-0.8b-rag-sft"
SOUP_FROM = [("sft06", "5d114299f67cf47fa1d0fcb49a61ad3fbe03e437"),
             ("sft07", "97d48e00704ac9d6343422b25e6b39d2d98e85d8"),
             ("sft08", globals().get("SFT_REVISION") if globals().get("CKPT_TAG") == "sft08" else None)]   # 直前の [train5.1]（sft08 のマージ）が置いた revision
SOUP_W = [1 / 3, 1 / 3, 1 / 3]
if not SOUP_FROM[-1][1]:
    raise RuntimeError("sft08 の revision が分からない（[train5.1] で sft08 をマージした直後に実行すること）")
SOUP_DIR = "/content/soup_model"

_dirs = [snapshot_download(SOUP_REPO, revision=r, token=HF_WRITE_TOKEN) for _, r in SOUP_FROM]
if os.path.exists(SOUP_DIR):
    shutil.rmtree(SOUP_DIR)
shutil.copytree(_dirs[0], SOUP_DIR, symlinks=False, ignore=shutil.ignore_patterns(".cache", "*.safetensors", "README.md"))
_files = sorted(f for f in os.listdir(_dirs[0]) if f.endswith(".safetensors"))
_n_same = _n_avg = 0
for fn in _files:   # メモリを抑えるため、重みは1つずつ読む
    hs = [safe_open(os.path.join(d, fn), framework="pt") for d in _dirs]
    keys = sorted(hs[0].keys())
    if any(sorted(h.keys()) != keys for h in hs[1:]):
        raise RuntimeError("重みの名前がモデルごとに違う: " + fn)
    out = {}
    for k in keys:
        vs = [h.get_tensor(k) for h in hs]
        if all(torch.equal(vs[0], v) for v in vs[1:]):
            out[k] = vs[0]
            _n_same += 1
        else:
            out[k] = sum(w * v.float() for w, v in zip(SOUP_W, vs)).to(vs[0].dtype)
            _n_avg += 1
        del vs
    save_file(out, os.path.join(SOUP_DIR, fn), metadata={"format": "pt"})
    del hs, out
print("[soup] 平均した重み %d・全モデルで同じ重み %d（%d ファイル）" % (_n_avg, _n_same, len(_files)))
with open(os.path.join(SOUP_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write("---\nbase_model: Qwen/Qwen3.5-0.8B\nlicense: apache-2.0\n---\n\n# %s\n\n" % SOUP_REPO.split("/")[-1]
            + "開発モデル %s の重みを、要素ごとに重み %s で平均したもの（model soup。追加の学習・データは使っていない）。\n"
              "それぞれのモデルの学習データは各 revision の README を参照（すべて Qwen/Qwen3.5-0.8B の LoRA を足し込んだもの）。\n"
            % (" / ".join("%s（revision %s）" % (n, r) for n, r in SOUP_FROM), [round(w, 4) for w in SOUP_W]))
_c = HfApi(token=HF_WRITE_TOKEN).upload_folder(folder_path=SOUP_DIR, repo_id=SOUP_REPO, commit_message="soup of %s" % "+".join(n for n, _ in SOUP_FROM))
SOUP_REVISION = _c.oid
print('[soup] Hugging Face に置いた。[step7.1] の GENERATOR に書く値: "model": "%s", "revision": "%s"' % (SOUP_REPO, SOUP_REVISION))
