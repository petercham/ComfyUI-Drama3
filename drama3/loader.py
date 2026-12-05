"""Load the converted Drama 3 files (`tools/convert.py`) as ComfyUI-managed models."""
import contextlib
import json
import logging
import os

import safetensors
import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from .codec import Drama3Codec
from .config import LINE_HEAD_IDS, LINE_HEAD_KEY, parse_config
from .model import Drama3Model, SecondGPU
from .offload import DTYPE_BY_SAFETENSORS, DiskBackedStore, ExpertStore, FieldMap, HostEmbedding, available_ram_bytes

TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fish", "tokenizer.json")
# The LM head rows of the newline and <|audio_separator|> of the first release, which its converted files leave out: a
# dialogue's take says them between its lines.
LINE_HEAD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fish", "line_head.safetensors")
# What each card keeps besides its share of the layers: the first card holds the embedding table, the second the
# head, the tower and the caches.
FIRST_RESERVE = 3 * 1024 ** 3
SECOND_RESERVE = 4 * 1024 ** 3


class _OpsConfig:
    """`pick_operations` reads `.quant_config` off a model config; quantized files select `mixed_precision_ops`,
    which also carries the `MoEExperts` bank."""

    def __init__(self, quant_config):
        self.quant_config = quant_config


class Drama3:
    """A loaded Drama 3: its patchers, where each part runs, the tokenizer, and the (ids, rows) of the line head."""

    def __init__(self, model, patcher, line_head, second=None, second_patcher=None, experts=None):
        from tokenizers import Tokenizer
        self.model = model
        self.patcher = patcher
        self.second = second
        self.second_patcher = second_patcher
        self.experts = experts
        self.tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
        self.line_head = (torch.tensor(LINE_HEAD_IDS), line_head)
        # how many separately generated lines are decoded in one batch (Drama 3 Speed Options): a line then hears its
        # speaker's latest take of the batch before, not the line before it
        self.lines_at_once = 1
        # the same seed gives the same take on every run: no experts are left to the CPU, whose arithmetic differs from
        # the kernels' in the last bits and whose share of a step depends on timing
        self.repeatable = False

    @property
    def config(self):
        return self.model.config

    def patchers(self):
        return [p for p in (self.patcher, self.second_patcher) if p is not None]

    def session(self, rows):
        """One generation's hold on the expert cache (experts in RAM): takes inside it share what earlier ones loaded.
        `rows`: the most rows, prompt and frames, a take inside it can reach."""
        if self.experts is None:
            return contextlib.nullcontext()
        return self.experts.session(self.patcher.load_device, self.patchers(), self.second is None, rows, not self.repeatable)

    def parts(self):
        """(layers, layer devices, final norm, audio head, tower): the head and tower run on the last device."""
        backbone = self.model.model
        first = self.patcher.load_device
        if self.second is None:
            layers = list(backbone.layers)
            return layers, [first] * len(layers), backbone.norm, self.model.audio_head, self.model.tower
        second = self.second_patcher.load_device
        layers = list(backbone.layers) + list(self.second.layers)
        devices = [first] * len(backbone.layers) + [second] * len(self.second.layers)
        return layers, devices, self.second.norm, self.second.audio_head, self.second.tower


def layer_bytes(layer):
    return sum(t.numel() * t.element_size() for t in layer.state_dict().values())


def auto_split(model, first_device, second_device):
    """The first layer index the second card runs: as many layers on the first card as its free memory allows,
    the rest on the second, which also holds the head and the tower."""
    sizes = [layer_bytes(layer) for layer in model.model.layers]
    tail = sum(t.numel() * t.element_size() for m in (model.audio_head, model.tower, model.model.norm) for t in m.state_dict().values())
    budget = comfy.model_management.get_total_memory(first_device) - FIRST_RESERVE - layer_bytes(model.model.embed_tokens)
    second_budget = comfy.model_management.get_total_memory(second_device) - SECOND_RESERVE - tail
    # balance the two cards' headroom
    best = None
    for first in range(1, len(sizes)):
        left = budget - sum(sizes[:first])
        right = second_budget - sum(sizes[first:])
        score = min(left, right)
        if best is None or score > best[0]:
            best = (score, first)
    if best[0] < 0:
        logging.warning("Drama 3: the model does not fit on both cards; ComfyUI will stream the rest of it")
    return best[1]


def read_safetensors_header(path):
    """The file's header JSON and the first byte of tensor data: byte ranges for the tiered store's FieldMaps."""
    with open(path, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(length))
    return header, length + 8


def expert_field_maps(header, data_begin, num_experts, format):
    """Per layer, per bank: (banks_spec, maps) for `add_disk`, read off the header alone. Keys follow tools/convert.py:
    quantized banks are `model.layers.N.mlp.experts.<bank>.{weight, weight_scale, comfy_quant, ...}`, FP8 ones are
    `...experts.{gate_up,down}_{weight,scale}`. Expert tensors are [E, ...]: the expert range is fixed-size and
    contiguous, which is the whole reason L3 addressing is one multiplication."""
    fp8 = format == "fp8"
    layers = {}
    for key, entry in header.items():
        if key == "__metadata__" or ".mlp.experts." not in key or not key.startswith("model.layers."):
            continue
        parts = key.split(".")
        layer, name = int(parts[2]), parts[5]
        if not fp8 and ".".join(parts[6:]) == "comfy_quant":
            continue  # per-bank JSON blob, not expert data
        if fp8:  # gate_up_weight / gate_up_scale / down_weight / down_scale, one name segment
            bank, suffix = ("gate_up_proj" if name.startswith("gate_up") else "down_proj"), name.split("_", 1)[1]
        else:  # <bank>.<weight|weight_scale|weight_s_rel|weight_s_channel|weight_codebook|comfy_quant>
            bank, suffix = name, ".".join(parts[6:])
        dtype = DTYPE_BY_SAFETENSORS[entry["dtype"]]
        shape = entry["shape"]
        begin, end = entry["data_offsets"]
        bank_maps = layers.setdefault(layer, {}).setdefault(bank, ({}, {}, {}))
        spec, maps, extra = bank_maps
        if shape and shape[0] == num_experts:  # one row-group per expert: L3-addressable
            field = {"weight": "_qdata", "weight_scale": "scale", "weight_s_rel": "scale", "weight_s_channel": "s_channel",
                     "gate_up_weight": "weight", "gate_up_scale": "scale", "down_weight": "weight",
                     "down_scale": "scale"}.get(suffix, suffix)
            rows, *rest = shape[1:]
            spec[field] = (rows, tuple(rest), dtype)
            maps[field] = FieldMap(data_begin + begin, data_begin + end, dtype, shape[1:])
        elif shape == [16]:
            extra["codebook"] = key  # the W4A8 table: one per bank, loaded whole
    return layers


def load_drama3(path, second_device=None, split=0, experts_in_ram=False, expert_cache_gb=0.0, pin_experts=True,
                experts_on_disk=False, ram_budget_gb=8.0):
    if experts_on_disk:
        return load_drama3_on_disk(path, second_device, split, expert_cache_gb, pin_experts, ram_budget_gb)
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    if not metadata or "drama3_config" not in metadata:
        raise ValueError(f"{os.path.basename(path)} is not a converted Drama 3 file (tools/convert.py model)")
    config = parse_config(json.loads(metadata["drama3_config"]))
    config.fp8_experts = metadata.get("drama3_format") == "fp8"
    line_head = state.pop(LINE_HEAD_KEY) if LINE_HEAD_KEY in state else comfy.utils.load_torch_file(LINE_HEAD_PATH)["weight"]
    quant_config = comfy.utils.detect_layer_quantization(state, "")
    dtype = torch.bfloat16
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    operations = comfy.ops.pick_operations(dtype, dtype, load_device=load_device, model_config=_OpsConfig(quant_config))
    model = Drama3Model(config, device=offload_device, dtype=dtype, operations=operations)
    comfy.model_management.archive_model_dtypes(model)
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    result = model.load_state_dict(state, strict=False, assign=patcher.is_dynamic())
    del state
    if result.unexpected_keys or result.missing_keys:
        raise ValueError(f"Drama 3 checkpoint keys: unexpected {result.unexpected_keys[:6]}, missing {result.missing_keys[:6]}")
    experts = None
    if experts_in_ram:
        experts = ExpertStore(int(expert_cache_gb * 1024 ** 3), pin_experts)
        for layer in model.model.layers:
            layer.mlp.experts = experts.add(layer.mlp.experts)
        model.model.embed_tokens = HostEmbedding(model.model.embed_tokens)
        model.evictable = []
        if pin_experts:
            logging.info("Drama 3: %d GB of experts pinned in host memory.",
                         sum(t.nbytes for banks in experts.banks for bank in banks for t in bank.fields.values()) // 1024 ** 3)
        else:
            logging.warning("Drama 3: experts unpinned, so the kernels cannot read them: decode copies each expert instead, and "
                            "voice_guidance and lines_at_once stay off.")
    if second_device is None:
        return Drama3(model, patcher, line_head, experts=experts)

    first = split or auto_split(model, load_device, second_device)
    second = SecondGPU(model, first)
    second_patcher = comfy.model_patcher.CoreModelPatcher(second, load_device=second_device, offload_device=offload_device)
    logging.info("Drama 3: layers 0-%d on %s, layers %d-%d, head and tower on %s", first - 1, load_device, first,
                 config.text.num_hidden_layers - 1, second_device)
    return Drama3(model, patcher, line_head, second, second_patcher, experts)


def load_drama3_on_disk(path, second_device, split, expert_cache_gb, pin_experts, ram_budget_gb):
    """`experts="on disk"` without ever routing the expert tensors through RAM: the header gives the L3 FieldMaps,
    only the non-expert tensors (~4 GB on the int8 file) are materialised, and the expert modules are replaced by
    the tiered store's stand-ins before the state dict is applied (docs 3, risk 5; ADR-001 consequence 2)."""
    header, data_begin = read_safetensors_header(path)
    metadata = header.get("__metadata__")
    if not metadata or "drama3_config" not in metadata:
        raise ValueError(f"{os.path.basename(path)} is not a converted Drama 3 file (tools/convert.py model)")
    config = parse_config(json.loads(metadata["drama3_config"]))
    format = metadata.get("drama3_format")
    config.fp8_experts = format == "fp8"
    num_experts = config.num_experts
    layers = expert_field_maps(header, data_begin, num_experts, format)
    if len(layers) != config.text.num_hidden_layers:
        raise ValueError(f"Drama 3: expected {config.text.num_hidden_layers} expert layers in the header, found {len(layers)}")
    expert_bytes = sum(f.expert_bytes for banks in layers.values() for _, maps, _ in banks.values() for f in maps.values())
    other_bytes = sum(e["data_offsets"][1] - e["data_offsets"][0] for k, e in header.items()
                      if k != "__metadata__" and ".mlp.experts." not in k)
    budget = int(ram_budget_gb * 1024 ** 3)
    margin = 2 * other_bytes  # the loader's own assign-copy transient of the non-expert parts (docs 4)
    avail = available_ram_bytes()
    if avail is not None and avail < budget + margin:
        raise ValueError(f"Drama 3: {ram_budget_gb} GB of expert hot set plus a {margin / 1024 ** 3:.1f} GB margin needs "
                         f"more free RAM than this machine has ({avail / 1024 ** 3:.1f} GB free); lower ram_budget_gb.")
    kind = {"int8_convrot": "int8", "w4a8": "w4", "w6a8": "w6"}.get(format)
    if kind is None:
        raise ValueError('Drama 3: experts="on disk" serves the int8 ConvRot, W4A8 and W6A8 files; an FP8 file needs '
                         '"in RAM" or "in VRAM" (its FP8Experts module allocates the whole bank at build, which is '
                         'the front-door spike this mode exists to avoid - docs 3 risk 6, decided at施工).')
    experts = DiskBackedStore(int(expert_cache_gb * 1024 ** 3), pin_experts, budget)
    layout = {"int8": "TensorWiseINT8Layout", "w4": "AsymW4A8Int8Layout", "w6": "AsymW4A8Int8Layout"}[kind]
    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        line_head = (handle.get_tensor(LINE_HEAD_KEY) if LINE_HEAD_KEY in header
                     else comfy.utils.load_torch_file(LINE_HEAD_PATH)["weight"])
        state = {k: handle.get_tensor(k) for k in header
                 if k != "__metadata__" and k != LINE_HEAD_KEY and ".mlp.experts." not in k}
        load_device = comfy.model_management.get_torch_device()
        offload_device = comfy.model_management.unet_offload_device()
        operations = comfy.ops.pick_operations(torch.bfloat16, torch.bfloat16, load_device=load_device,
                                               model_config=_OpsConfig({"mixed_ops": True}))
        model = Drama3Model(config, device=offload_device, dtype=torch.bfloat16, operations=operations)
        comfy.model_management.archive_model_dtypes(model)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
        for index, layer in enumerate(model.model.layers):
            banks = layers[index]
            banks_spec, maps, shared_keys = [], [], {}
            for name in ("gate_up_proj", "down_proj"):
                spec, bank_maps, extra = banks[name]
                banks_spec.append(spec)
                maps.append(bank_maps)
                for field, key in extra.items():
                    shared_keys[field] = handle.get_tensor(key)
            first = maps[0]["_qdata" if kind != "fp8" else "weight"]
            rows, cols = first.expert_shape[0], first.expert_shape[-1]
            params = expert_params(kind, layout, num_experts, rows, cols, banks_spec, shared_keys, torch.bfloat16)
            layer.mlp.experts = experts.add_disk(path, kind, num_experts, layout, params, dict(shared_keys), banks_spec, maps)
    result = model.load_state_dict(state, strict=False, assign=patcher.is_dynamic())
    del state
    if result.unexpected_keys or result.missing_keys:
        raise ValueError(f"Drama 3 checkpoint keys: unexpected {result.unexpected_keys[:6]}, missing {result.missing_keys[:6]}")
    model.model.embed_tokens = HostEmbedding(model.model.embed_tokens)
    model.evictable = []
    if not pin_experts:
        logging.warning("Drama 3: experts unpinned, so the kernels cannot read them: decode copies each expert from "
                        "the disk instead, and voice_guidance and lines_at_once stay off.")
    logging.info("Drama 3: experts on disk (%.1f GiB of expert data, %.2f MiB per expert), hot set %s GB pinned.",
                 expert_bytes * num_experts / 1024 ** 3, expert_bytes / len(layers) / num_experts / 1024 ** 2, ram_budget_gb)
    if second_device is None:
        return Drama3(model, patcher, line_head, experts=experts)
    first = split or auto_split(model, load_device, second_device)
    second = SecondGPU(model, first)
    second_patcher = comfy.model_patcher.CoreModelPatcher(second, load_device=second_device, offload_device=offload_device)
    logging.info("Drama 3: layers 0-%d on %s, layers %d-%d, head and tower on %s", first - 1, load_device, first,
                 config.text.num_hidden_layers - 1, second_device)
    return Drama3(model, patcher, line_head, second, second_patcher, experts)


def expert_params(kind, layout, num_experts, rows, cols, banks_spec, shared, dtype):
    """A `Params` template per layer bank: its tensor fields are replaced by the arena slices when a weight is
    rebuilt (`DiskBank.weight`), so the template only has to carry the scalars and the right shape. comfy_kitchen
    validates a Params against its own `orig_shape` in `__post_init__`, so the template carries one expert's shape
    and its fields' slices - the same shapes `weight` re-validates the rebuilt Params with."""
    import dataclasses
    from comfy_kitchen.tensor import get_layout_class
    cls = get_layout_class(layout)
    # `cols` is the bank field's column count in the file: sub-byte formats pack, so the logical K comfy_kitchen
    # validates against is wider - the same 8/bits ratio offload.py's kernel gate reads back
    cols = cols * 8 // {"int8": 8, "w4": 4, "w6": 6}[kind]
    orig = (rows, cols)
    tensors = {}
    for name, spec in banks_spec[0].items():
        if name == "codebook":
            continue
        field_dtype = spec[2]
        if kind in ("w4", "w6") and name == "scale" and field_dtype == torch.uint8:
            field_dtype = torch.float8_e4m3fn  # the group scales ride the file as bytes, the Params wants the fp8 view
        tensors[name] = torch.zeros(spec[0], *spec[1], dtype=field_dtype)
    fields = dict(orig_dtype=dtype, orig_shape=orig)
    if kind == "int8":
        fields.update(convrot=True, convrot_groupsize=256)
    elif kind in ("w4", "w6"):
        fields.update(group_size=16, convrot_groupsize=256)
    fields.update(tensors)
    if kind == "w4" and "codebook" in shared:
        fields["codebook"] = shared["codebook"]
    return cls.Params(**{f.name: fields[f.name] for f in dataclasses.fields(cls.Params) if f.name in fields})


class Codec:
    def __init__(self, model, patcher):
        self.model = model
        self.patcher = patcher


def load_codec(path):
    state = comfy.utils.load_torch_file(path)
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.vae_offload_device()
    model = Drama3Codec(dtype=torch.float32, device=offload_device, operations=comfy.ops.manual_cast)
    comfy.model_management.archive_model_dtypes(model)
    model.load_state_dict(state, strict=True)
    return Codec(model, comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device))
