"""Export a trained segmenter to ONNX (deploy with TensorRT / ONNX Runtime / Holoscan inference op).

    python -m scripts.export_onnx --ckpt models/tinyunet.pt --out models/tinyunet.onnx

In plain words: saves a copy of the trained AI model (the "segmenter", which marks lumps) in ONNX, a
common file format for moving a model between tools. TensorRT, ONNX Runtime and NVIDIA's Holoscan kit
are tools that can run such files. An optional step after training: the Python pipeline in this
project loads the .pt file, not this one.

Important for whoever runs the .onnx file: it expects a picture whose brightness has already been
levelled (src/ai/normalize.py), and it gives raw scores ("logits"), so apply a sigmoid to them to get
probabilities between 0 and 1.  A model trained with --classify has a second output, "class_logits"
(apply a softmax).  Needs: pip install onnx onnxscript
"""
import argparse

import torch

from src.ai.model import build_model


# A wrapper so that the export records both outputs of a model that has a classification head.
class _Both(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.forward_both(x)


# Two settings from the command line: which checkpoint (saved weights) to read, and where to write.
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="models/tinyunet.pt")
ap.add_argument("--out", default="models/tinyunet.onnx")
a = ap.parse_args()
# Build the network in "eval" (use, not train) mode and load the trained weights, which train.py saves
# under "state". map_location="cpu": works even if the model was trained on a GPU (graphics processor).
st = torch.load(a.ckpt, map_location="cpu", weights_only=True)
n_classes = st.get("n_classes", 0)
m = build_model(st.get("arch", "unet"), n_classes, st.get("base", 8)).eval()     # "base" = width
m.load_state_dict(st["state"])
net, outs = (_Both(m), ["logits", "class_logits"]) if n_classes else (m, ["logits"])
# The export needs an example input to record the calculation: an all-black tensor (array) of shape
# (1, 1, 256, 128) = (pictures, channels, rows, columns).
#   input_names / output_names: what the input and outputs are called in the file.
#   dynamic_axes: the number of pictures (axis 0) may vary; rows and columns stay 256 x 128.
#   opset_version: which version of the ONNX list of operations to use.
dyn = {"bmode": {0: "n"}} | {o: {0: "n"} for o in outs}
torch.onnx.export(net, torch.zeros(1, 1, 256, 128), a.out, input_names=["bmode"], output_names=outs,
                  dynamic_axes=dyn, opset_version=17,
                  verbose=False)   # its progress emojis crash a Windows console that is not UTF-8
print("exported", a.out, "outputs", outs)
