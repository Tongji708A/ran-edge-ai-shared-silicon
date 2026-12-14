"""Export the two trained F64 ReLU demappers with FP16 and INT8 inference parameters."""
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent

def load_training():
    original = (ROOT / "train_neural_demapper_fast.py").read_text(encoding="utf-8")
    start = original.index("HDR_PATH = ")
    end = original.index("with open(HDR_PATH", start)
    source = original[:start] + 'HDR_PATH = os.path.join(os.path.dirname(__file__), "f64_3gpp_bg_tables.h")\n\n' + original[end:]
    source = source[:source.index('    print("\\n[EVAL]')]
    source = source.replace("def main():", "def train():") + "    return mlp_c, mlp_w\n"
    path = ROOT / "trainer_for_export.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, hashlib.sha256(original.encode()).hexdigest()

def array(name, dtype, values):
    values = values.reshape(-1)
    if dtype in ("uint16_t", "int8_t"):
        vals = [str(int(x)) for x in values]
    else:
        vals = [float(x).hex() + "f" for x in values]
    body = [", ".join(vals[i:i + 12]) for i in range(0, len(vals), 12)]
    return f"static const {dtype} {name}[{len(values)}] = {{\n    " + ",\n    ".join(body) + "\n};\n"

def main():
    torch.set_num_threads(4)
    module, source_hash = load_training()
    torch.backends.cuda.matmul.allow_tf32 = False
    compact, wide = module.train()
    output = Path("results")
    output.mkdir(exist_ok=True)
    text = "#pragma once\n#include <stdint.h>\n"
    models = {}
    for label, model in (("compact", compact), ("wide", wide)):
        models[label] = []
        for i, layer in enumerate(m for m in model.net if isinstance(m, torch.nn.Linear)):
            weight = layer.weight.detach().cpu().float()
            bias = layer.bias.detach().cpu().float()
            scale = weight.abs().amax(dim=1, keepdim=True) / 127.0 + 1e-8
            quant = torch.clamp(torch.round(weight / scale), -127, 127).to(torch.int8)
            prefix = f"{label}_{i}"
            text += array(prefix+"_w16", "uint16_t", weight.half().numpy().view(np.uint16))
            text += array(prefix+"_b16", "uint16_t", bias.half().numpy().view(np.uint16))
            text += array(prefix+"_w8", "int8_t", quant.numpy())
            text += array(prefix+"_sw", "float", scale.numpy())
            text += array(prefix+"_bias", "float", bias.numpy())
            models[label].append(dict(shape=list(weight.shape), bias=layer.out_features,
                                      weight_min=float(weight.min()), weight_max=float(weight.max())))
    header = output / "trained_weights.h"
    header.write_text(text, encoding="utf-8")
    torch.save(dict(compact=compact.cpu().state_dict(), wide=wide.cpu().state_dict()),
               output / "weights.pt")
    manifest = dict(host=platform.node(), torch=torch.__version__, device=str(module.DEVICE),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    training_seed=20261118, steps=1500, symbols_per_step=8192,
                    source_sha256_lf=source_hash, header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
                    architecture_activation="ReLU", models=models,
                    activation_scale="online per CB per layer, max(abs(x))/127 + 1e-8",
                    weight_scale="per output channel, max(abs(w))/127 + 1e-8",
                    int8_accumulator="int32; dequantization and bias in float32")
    (output / "trained_weights_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    main()
