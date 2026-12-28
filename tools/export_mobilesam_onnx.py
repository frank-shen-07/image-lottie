"""Turn the MobileSAM checkpoint into two ONNX files the engine can run with onnxruntime.

One-time step on a computer with PyTorch. The engine itself never imports torch.

    python tools/export_mobilesam_onnx.py --source path/to/MobileSAM --out models/mobilesam

--source is a checkout of https://github.com/ChaoningZhang/MobileSAM (Apache-2.0); its
weights/mobile_sam.pt (40.7 MB, 10.1M parameters) is used unless --checkpoint is given.
Writes encoder.onnx (picture -> 256x64x64 embedding), decoder.onnx (embedding + points
or a box -> masks at the picture's own size) and LICENSE-MobileSAM.txt. Then
``pip install -e ".[models]"`` to run them (the engine never imports torch).
"""

import argparse
import shutil
import sys
import warnings
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="MobileSAM checkout")
    ap.add_argument("--checkpoint", type=Path, help="default: <source>/weights/mobile_sam.pt")
    ap.add_argument("--out", type=Path, default=Path("models/mobilesam"))
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args(argv)

    import torch

    sys.path.insert(0, str(a.source))
    from mobile_sam import sam_model_registry
    from mobile_sam.utils.onnx import SamOnnxModel

    ckpt = a.checkpoint or a.source / "weights" / "mobile_sam.pt"
    sam = sam_model_registry["vit_t"](checkpoint=str(ckpt)).eval()
    a.out.mkdir(parents=True, exist_ok=True)

    class Encoder(torch.nn.Module):
        def __init__(self, sam):
            super().__init__()
            self.enc = sam.image_encoder

        def forward(self, x):  # x: 1x3x1024x1024, already normalised and padded
            return self.enc(x)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Encoder(sam), (torch.randn(1, 3, 1024, 1024),), str(a.out / "encoder.onnx"),
                          input_names=["image"], output_names=["image_embeddings"],
                          opset_version=a.opset, dynamo=False)
        dec = SamOnnxModel(model=sam, return_single_mask=False)
        dummy = {
            "image_embeddings": torch.randn(1, 256, 64, 64),
            "point_coords": torch.randint(0, 1024, (1, 5, 2), dtype=torch.float),
            "point_labels": torch.randint(0, 4, (1, 5), dtype=torch.float),
            "mask_input": torch.randn(1, 1, 256, 256),
            "has_mask_input": torch.tensor([1], dtype=torch.float),
            "orig_im_size": torch.tensor([1500, 2250], dtype=torch.float),
        }
        torch.onnx.export(dec, tuple(dummy.values()), str(a.out / "decoder.onnx"),
                          input_names=list(dummy), output_names=["masks", "iou_predictions", "low_res_masks"],
                          dynamic_axes={"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}},
                          opset_version=a.opset, dynamo=False)
    lic = a.source / "LICENSE"
    if lic.exists():
        shutil.copy(lic, a.out / "LICENSE-MobileSAM.txt")
    for f in sorted(a.out.iterdir()):
        print(f"{f}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
