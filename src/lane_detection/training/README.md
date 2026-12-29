# Training of the lane network

The network (`../lane_model.onnx`, used by `../lane_model.py`) is trained only on synthetic
lanes rendered by `synth.py`: no real video or annotation is used.

Training needs `torch`, `timm` and `safetensors` (not needed to run the pipeline). Put the
ImageNet weights of the encoder,
https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k (`model.safetensors`, Apache-2.0),
in `weights/mobilenetv3_small_100/`, then from this folder:

```bash
python train.py 100   # minutes on CPU
python export.py      # overwrites ../lane_model.onnx
```

The current model was trained for about 100 minutes on a laptop CPU.
