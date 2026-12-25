"""Using the trained model on a new picture. This is called "inference".

Where it sits: beamforming -> log compression -> enhancement -> THIS -> display. The pipeline's
inference station (operator) calls ``LesionDetector`` once for every frame (picture).

Words used here:
  * Model / U-Net: the AI network, whose adjustable numbers are called weights.
  * Checkpoint: the file holding the trained weights (models/tinyunet.pt).
  * Segmentation: deciding for every pixel whether it belongs to a lump (lesion).
  * Tensor: a PyTorch array that can live on the GPU (graphics processor).
  * Logits: the raw scores the network puts out. "Sigmoid" squashes any number into 0..1,
    so the scores can be read as probabilities.
"""
import numpy as np
import torch

from src.ai.model import build_model
from src.ai.normalize import normalize_bmode


class LesionDetector:
    """Wraps the trained U-Net.

    Calling it on a picture gives a probability map: for every pixel, how likely it is part of a lump.
    ``detections`` turns such a map into a list of separate lumps.
    """

    # ckpt = checkpoint file; device = "cpu", "cuda" (NVIDIA GPU) or "auto" (GPU if there is one);
    # half = use FP16 (16-bit numbers instead of 32-bit: less memory, sometimes faster);
    # min_area_px is stored, but note that detections() below has its own setting and does not read it.
    def __init__(self, ckpt="models/tinyunet.pt", device="auto", half=False, min_area_px=40):
        from src.beamforming.torch_das import get_device
        self.device = get_device(device)
        # Load the trained weights. weights_only=True: read only numbers and simple data, never run
        # code that might be hidden in the file.
        state = torch.load(ckpt, map_location=self.device, weights_only=True)
        # The file also says which design it is ("arch"), how wide ("base"; older files are 8) and
        # whether it has a classification head ("n_classes").
        n_classes = state.get("n_classes", 0)
        self.classes = list(state.get("classes", [])) if n_classes else []
        self.arch = state.get("arch", "unet")
        # Build an empty network like that, move it to the chosen device and switch to "eval" (use, not
        # train) mode, in which it behaves the same way for every picture.
        self.model = build_model(self.arch, n_classes, state.get("base", 8)).to(self.device).eval()
        # Training saves a dictionary with the weights under "state"; a file of bare weights works too.
        self.model.load_state_dict(state["state"] if "state" in state else state)
        # FP16 is only switched on when running on a GPU.
        self.half = half and self.device.type == "cuda"
        if self.half:
            self.model.half()
        self.min_area_px = min_area_px

    # Runs when the object is called like a function: prob = detector(img).
    # no_grad: skip the bookkeeping that is only needed for training (saves time and memory).
    @torch.no_grad()
    def __call__(self, img):
        # img: one B-mode (grey ultrasound) picture of shape (H, W) = (rows, columns), values 0..1.
        # Level its brightness as during training, then add two axes of length 1, for "how many
        # pictures" and "how many channels": (H, W) -> (1, 1, H, W), the shape the network expects.
        x = normalize_bmode(torch.as_tensor(img, dtype=torch.float32, device=self.device))[None, None]
        if self.half:
            x = x.half()
        # Network output is (1, 1, H, W) logits; sigmoid makes them probabilities; [0, 0] removes the two
        # extra axes, giving (H, W). .float() returns to 32-bit numbers. The result stays on the device.
        return torch.sigmoid(self.model(x))[0, 0].float()

    @torch.no_grad()
    def segment_and_classify(self, img):
        """(probability map, {class: probability}) - needs a checkpoint trained with --classify."""
        if not self.classes:
            return self(img), None
        x = normalize_bmode(torch.as_tensor(img, dtype=torch.float32, device=self.device))[None, None]
        if self.half:
            x = x.half()
        # One pass through the network gives both the mask scores and the class scores. softmax turns
        # the class scores into probabilities that add up to 1.
        seg, cl = self.model.forward_both(x)
        p = torch.softmax(cl.float(), 1)[0].tolist()
        return torch.sigmoid(seg)[0, 0].float(), dict(zip(self.classes, p))

    # "staticmethod": needs no model, so it works on any probability map.
    @staticmethod
    def detections(prob, thr=0.5, min_area_px=40):
        """Connected components -> list of dict(bbox, area, score).

        A connected component is a group of touching pixels; each group counts as one lump.
        """
        import cv2
        # A pixel counts as lump if its probability is above the threshold thr. m: (H, W) of 0 and 1.
        m = (prob > thr).cpu().numpy().astype(np.uint8)
        # Find the groups (connectivity=8: pixels touching at a corner also count as touching).
        #   n     = number of groups, counting the background as group 0
        #   lab   = (H, W) map saying which group each pixel belongs to
        #   stats = one row per group: left x, top y, width, height, area (number of pixels)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        p = prob.cpu().numpy()
        out = []
        # Start at 1 to skip the background.
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            # Very small groups are ignored as probable noise.
            if area >= min_area_px:
                # bbox = bounding box, the upright rectangle around the lump, in pixels;
                # score = average probability over the lump's own pixels (how sure the model is).
                out.append(dict(bbox=(int(x), int(y), int(w), int(h)), area=int(area),
                                score=float(p[lab == i].mean())))
        return out
