# [train0.1 install]（学習用ノートブック）LoRA の学習に使うライブラリを入れる。ランタイムのバージョンは rag_dev と同じ 2026.07 を選ぶ。
# flash-linear-attention は Qwen3.5 の線形注意の計算を速くする（入らなくても、遅い計算で学習はできる）。
!pip install -q "peft==0.21.2"
!pip install -q "flash-linear-attention==0.6.0" || echo "flash-linear-attention は入らなかった（遅い計算で続ける）"
# Colab に最初から入っている torchao（0.10.0）は peft 0.21.2 が求める 0.16.0 より古く、LoRA を入れるところで ImportError になる。使わないので外す
!pip uninstall -y -q torchao
import torch, transformers, peft
print("torch", torch.__version__, "/ transformers", transformers.__version__, "/ peft", peft.__version__,
      "/ GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "なし")
try:
    import fla
    print("flash-linear-attention", fla.__version__)
except Exception as e:
    print("flash-linear-attention なし:", type(e).__name__)