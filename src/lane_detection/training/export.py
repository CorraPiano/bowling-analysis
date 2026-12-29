"""Export the latest checkpoint to ONNX (next to lane_model.py)."""

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import net

torch.set_num_threads(2)
saved = torch.load(HERE / "weights" / "lanenet" / "checkpoint.pt", weights_only=True)
model = net.LaneNet()
model.load_state_dict(saved["model"])
model.eval()
out = HERE.parent / "lane_model.onnx"
torch.onnx.export(model, torch.zeros(1, 3, net.H, net.W), str(out), input_names=["image"], output_names=["maps"],
                  opset_version=17, dynamo=False)
print("exported step", saved["step"], "minutes", round(saved["minutes"], 1), out.stat().st_size // 1024, "KB")
