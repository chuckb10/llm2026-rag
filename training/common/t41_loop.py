# [train4.1 train]
# 1問ずつ順伝播し、GRAD_ACCUM 問ごとに更新する。学習率は最初の WARMUP_STEPS 回で 0 から LR へ上げ、その後は直線で 0 へ下げる。
# float16（T4）では損失のスケーリング（GradScaler）を使う。bfloat16（L4・A100）では使わない。
# 途中の LoRA を SAVE_STEPS と最後に保存する（[train5.1] でどれをマージするか選べる）。
# CKPT_EVERY 回の更新ごとに、LoRA の重みと最適化の状態（AdamW・学習率の予定・損失のスケール）を Hugging Face の非公開リポジトリに置く。
# RESUME_STEP を書くと、その状態を読み込み、同じ並び順の続きの問題から学習を再開する。
import shutil
from huggingface_hub import HfApi, snapshot_download
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

def _ram_gb():   # このプロセスが使っている RAM（漏れがないかを見る）
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("RssAnon"):
                return int(l.split()[1]) / 1e6
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
N_UPDATES = max(1, math.ceil(len(TRAIN) * EPOCHS / GRAD_ACCUM))
_warm = min(WARMUP_STEPS, max(1, N_UPDATES // 10))
def _lr_factor(s):
    return (s + 1) / _warm if s < _warm else max(0.0, (N_UPDATES - s) / max(1, N_UPDATES - _warm))
sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_factor)
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
_order = []
for _e in range(EPOCHS):
    _order += random.Random(SEED + _e).sample(range(len(TRAIN)), len(TRAIN))

_ckpt_api = HfApi(token=HF_WRITE_TOKEN)
def save_ckpt(step, k_done):
    # LoRA の重み（adapter_model.safetensors）と最適化の状態（train_state.pt）を CKPT_REPO の CKPT_TAG/step{step} に置く。
    # 置けなくても学習は止めない（ローカルには残る）
    d = os.path.join(OUT_DIR, "ckpt_step%d" % step)
    model.save_pretrained(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "k_done": k_done, "n_updates": N_UPDATES, "n_train": len(TRAIN), "seed": SEED}, os.path.join(d, "train_state.pt"))
    try:
        _ckpt_api.create_repo(CKPT_REPO, private=True, exist_ok=True)
        # README.md は PEFT が書く説明で、元のモデルの場所がローカルのパスのため Hugging Face が受け付けない（2026-11-24 に失敗）。置かない
        _ckpt_api.upload_folder(folder_path=d, path_in_repo="%s/step%d" % (CKPT_TAG, step), repo_id=CKPT_REPO,
                                commit_message="%s step %d" % (CKPT_TAG, step), ignore_patterns=["README.md"])
        print("[ckpt] %d 回目の状態を %s の %s/step%d に置いた" % (step, CKPT_REPO, CKPT_TAG, step))
    except Exception as e:
        print("[ckpt] Hugging Face に置けなかった（%s: %s）。ローカルの %s は残っている" % (type(e).__name__, str(e)[:200], d))

_step, _k_start = 0, 0
if RESUME_STEP:
    _dir = snapshot_download(CKPT_REPO, allow_patterns=["%s/step%d/*" % (CKPT_TAG, RESUME_STEP)], token=HF_WRITE_TOKEN)
    _d = os.path.join(_dir, CKPT_TAG, "step%d" % RESUME_STEP)
    _st = torch.load(os.path.join(_d, "train_state.pt"), map_location="cuda", weights_only=False)
    if _st["n_train"] != len(TRAIN) or _st["n_updates"] != N_UPDATES or _st["seed"] != SEED:
        raise RuntimeError("再開する状態と今の学習データ・設定が違う（件数 %d / %d・更新回数 %d / %d）" % (
            _st["n_train"], len(TRAIN), _st["n_updates"], N_UPDATES))
    _res = set_peft_model_state_dict(model, load_file(os.path.join(_d, "adapter_model.safetensors"), device="cuda"))
    if getattr(_res, "unexpected_keys", None):
        raise RuntimeError("LoRA の重みの名前が合わない: %s" % _res.unexpected_keys[:3])
    opt.load_state_dict(_st["opt"]); sched.load_state_dict(_st["sched"]); scaler.load_state_dict(_st["scaler"])
    _step, _k_start = _st["step"], _st["k_done"]
    print("[train] %s/step%d から再開する: %d 回目の更新の後・%d 問目から" % (CKPT_TAG, RESUME_STEP, _step, _k_start))

model.train()
opt.zero_grad(set_to_none=True)
t0 = time.time()
_step0, _run_loss, _run_n, LOSS_LOG = _step, 0.0, 0, []
for _k in range(_k_start, len(_order)):
    _loss = target_loss(TRAIN[_order[_k]])
    if not torch.isfinite(_loss):
        raise RuntimeError("損失が有限でない（%d 問目）" % _k)
    scaler.scale(_loss / GRAD_ACCUM).backward()
    _run_loss += _loss.item(); _run_n += 1
    if (_k + 1) % GRAD_ACCUM == 0 or _k == len(_order) - 1:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        _step += 1
        LOSS_LOG.append((_step, _run_loss / _run_n))
        if _step % 10 == 0 or _step == N_UPDATES:
            _el = time.time() - t0
            print("[train] %d / %d 回 loss %.4f lr %.2e（%.1f 分経過・残り約 %.0f 分・RAM %.1f GB）" % (
                _step, N_UPDATES, _run_loss / _run_n, sched.get_last_lr()[0], _el / 60,
                _el / max(1, _step - _step0) * (N_UPDATES - _step) / 60, _ram_gb()))
        _run_loss, _run_n = 0.0, 0
        if _step in SAVE_STEPS:
            model.save_pretrained(os.path.join(OUT_DIR, "lora_step%d" % _step))
        if CKPT_EVERY and _step % CKPT_EVERY == 0 and _step < N_UPDATES:
            save_ckpt(_step, _k + 1)
model.save_pretrained(os.path.join(OUT_DIR, "lora_final"))
model.eval()
print("[train] 完了: %d 回の更新（この実行で %.1f 分）/ この実行の最初の loss %.4f → 最後の loss %.4f" % (
    _step, (time.time() - t0) / 60, LOSS_LOG[0][1], LOSS_LOG[-1][1]))
