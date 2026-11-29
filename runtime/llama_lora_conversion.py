"""Pinned, offline llama.cpp LoRA conversion compatibility (no adoption effect)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

REVISION = "bd4f514db14d87fded667787a7a963bfbaa98e89"
MANIFEST_SHA256 = "d58683e379b74ea9ddb0d8095fc17639416b1dd7468edc002cc8e41ddbbde870"

def verify_converter(root):
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("CONVERTER_DIRECTORY_INVALID")
    path = root / "source-manifest.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("CONVERTER_MANIFEST_INVALID")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("CONVERTER_MANIFEST_HASH_MISMATCH")
    manifest = json.loads(raw)
    if manifest.get("revision") != REVISION:
        raise ValueError("CONVERTER_REVISION_MISMATCH")
    actual = {}
    for item in root.rglob("*"):
        if item.is_symlink():
            raise ValueError("CONVERTER_SYMLINK")
        if item == path or item.is_dir():
            continue
        if not item.is_file():
            raise ValueError("CONVERTER_FILE_INVALID")
        actual[item.relative_to(root).as_posix()] = hashlib.sha256(item.read_bytes()).hexdigest()
    if actual != manifest["files"]:
        raise ValueError("CONVERTER_FILE_HASH_MISMATCH")
    return root.resolve()

def reorder_columns(tensor, dim, k, v, h, original, is_lora):
    # A column permutation P of B @ A is B @ (A @ P).
    # Keep the rank, B, alpha and every original target unchanged.
    if len(tensor.shape) == 2 and dim in (1, -1) and is_lora(tensor):
        a, b = tensor.get_lora_A_B()
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[-1] != k*v*h or a.shape[-2] != b.shape[-1]:
            raise ValueError("LORA_COLUMN_SHAPE_MISMATCH")
        return type(tensor)(original(a, 1, k, v, h), b)
    return original(tensor, dim, k, v, h)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    root = verify_converter(args.tools_dir)
    for path in (args.base/"config.json", args.adapter/"adapter_config.json",
                 args.adapter/"adapter_model.safetensors"):
        if not path.is_file() or path.is_symlink():
            raise ValueError("LOCAL_CONVERSION_INPUT_INVALID")
    if args.outfile.exists() or args.outfile.is_symlink() or not args.outfile.parent.is_dir():
        raise ValueError("CONVERSION_OUTPUT_INVALID")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root/"gguf-py"))
    from conversion.qwen import _LinearAttentionVReorderBase
    original = _LinearAttentionVReorderBase._reorder_v_heads
    script = root/"convert_lora_to_gguf.py"
    def is_lora(tensor):
        cls = type(tensor)
        module = sys.modules.get(cls.__module__)
        return (module is not None and getattr(module, "LoraTorchTensor", None) is cls
                and getattr(module, "__file__", None) is not None
                and Path(module.__file__).resolve() == script)
    def reorder(tensor, dim, k, v, h):
        return reorder_columns(tensor, dim, k, v, h, original, is_lora)
    _LinearAttentionVReorderBase._reorder_v_heads = staticmethod(reorder)
    sys.argv = [str(script), "--base", str(args.base), "--outfile", str(args.outfile),
                "--outtype", "f32", str(args.adapter)]
    runpy.run_path(str(script), run_name="__main__")


def verify_gguf_pairing(tools, candidate, base, peft, architecture):
    """Validate all low-rank pairs against the actual inference GGUF shapes."""
    root=verify_converter(tools)
    sys.path.insert(0,str(root/"gguf-py"))
    import gguf
    from safetensors import safe_open
    if not Path(gguf.__file__).resolve().is_relative_to(root/"gguf-py"):
        raise ValueError("CONVERTER_GGUF_SOURCE_MISMATCH")
    adapter=gguf.GGUFReader(candidate)
    original=gguf.GGUFReader(base)
    def field(reader,name):
        f=reader.get_field(name)
        if f is None:raise ValueError("RUNTIME_GGUF_METADATA_MISSING")
        return f.contents()
    if (field(adapter,"general.architecture")!=architecture or field(original,"general.architecture")!=architecture
        or field(adapter,"general.type")!="adapter" or field(adapter,"adapter.type")!="lora"):
        raise ValueError("RUNTIME_GGUF_ARCHITECTURE_MISMATCH")
    alpha=field(adapter,"adapter.lora.alpha")
    if not isinstance(alpha,(int,float)) or not 0<alpha<100000:raise ValueError("RUNTIME_GGUF_ALPHA_INVALID")
    shapes={t.name:tuple(int(i) for i in t.shape) for t in original.tensors}
    pairs={}
    for tensor in adapter.tensors:
        if tensor.name.endswith(".lora_a"):name,side=tensor.name[:-7],"a"
        elif tensor.name.endswith(".lora_b"):name,side=tensor.name[:-7],"b"
        else:raise ValueError("RUNTIME_GGUF_TENSOR_UNEXPECTED")
        if side in pairs.setdefault(name,{}):raise ValueError("RUNTIME_GGUF_TENSOR_DUPLICATE")
        pairs[name][side]=tuple(int(i) for i in tensor.shape)
    with safe_open(str(peft),framework="pt",device="cpu") as f:
        count=len(list(f.keys()))
    if not pairs or len(adapter.tensors)!=count or len(pairs)*2!=count:
        raise ValueError("RUNTIME_GGUF_TENSOR_COUNT_MISMATCH")
    for name,pair in pairs.items():
        if set(pair)!={"a","b"} or name not in shapes:
            raise ValueError("RUNTIME_GGUF_PAIR_MISSING")
        a,b,base_shape=pair["a"],pair["b"],shapes[name]
        if len(a)!=2 or len(b)!=2 or len(base_shape)!=2 or not (a[0]==base_shape[0] and a[1]==b[0] and b[1]==base_shape[1] and a[1]>0):
            raise ValueError("RUNTIME_GGUF_TENSOR_SHAPE_MISMATCH")
    return count

if __name__ == "__main__":
    main()
