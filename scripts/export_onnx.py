"""Export the trained segmenter to ONNX (deploy with TensorRT / ONNX Runtime / Holoscan inference op).

    python -m scripts.export_onnx --ckpt models/tinyunet.pt --out models/tinyunet.onnx

In plain words: saves a copy of the trained AI model (the "segmenter", which marks lumps) in ONNX, a
common file format for moving a model between tools. TensorRT, ONNX Runtime and NVIDIA's Holoscan kit
are tools that can run such files. An optional step after training: the Python pipeline in this
project loads the .pt file, not this one.

Important for whoever runs the .onnx file: it expects a picture whose brightness has already been
levelled (src/ai/normalize.py), and it gives raw scores ("logits"), so apply a sigmoid to them to get
probabilities between 0 and 1.
"""
import argparse

import torch

from src.ai.model import TinyUNet

# Two settings from the command line: which checkpoint (saved weights) to read, and where to write.
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="models/tinyunet.pt")
ap.add_argument("--out", default="models/tinyunet.onnx")
a = ap.parse_args()
# Build the network in "eval" (use, not train) mode and load the trained weights, which train.py saves
# under "state". map_location="cpu": works even if the model was trained on a GPU (graphics processor).
ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
m = TinyUNet(base=ck.get("base", 8)).eval()             # "base" = network width; older files are 8
m.load_state_dict(ck["state"])
# The export needs an example input to record the calculation: an all-black tensor (array) of shape
# (1, 1, 256, 128) = (pictures, channels, rows, columns).
#   input_names / output_names: what the input and output are called in the file.
#   dynamic_axes: the number of pictures (axis 0) may vary; rows and columns stay 256 x 128.
#   opset_version: which version of the ONNX list of operations to use.
torch.onnx.export(m, torch.zeros(1, 1, 256, 128), a.out, input_names=["bmode"], output_names=["logits"],
                  dynamic_axes={"bmode": {0: "n"}, "logits": {0: "n"}}, opset_version=17,
                  verbose=False)   # its progress emojis crash a Windows console that is not UTF-8
print("exported", a.out)
