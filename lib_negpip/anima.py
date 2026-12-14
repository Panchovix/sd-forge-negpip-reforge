# https://github.com/david419kr/sd-webui-negpip/blob/main/scripts/negpip.py

from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from backend.diffusion_engine.anima import Anima as AnimaEngine
    from backend.nn.anima import Anima
    from backend.text_processing.anima_engine import Qwen06Engine
    from modules.prompt_parser import SdConditioning

import torch
import torch.nn.functional as F

from lib_negpip import IS_NEO

if IS_NEO:
    from einops import rearrange

    from backend.nn.anima import SelfCrossAttention
    from backend.sampling import condition, sampling_function
    from modules import shared

ANIMA_ACTIVE_ATTR = "_negpip_anima_active"
ANIMA_INSTALLED_ATTR = "_negpip_anima_conds"
ANIMA_MASK_KEY = "c_negpip_anima_mask"
ANIMA_WRAPPER_KEY = "negpip_anima"
_ANIMA_COUNT_KEY = "_negpip_anima_count"


# ================================================================================ #
# Native reForge Anima support (ComfyUI backend, zero comfy/ monkey-patching)
# ================================================================================ #


def set_reforge_anima_active(p: Any, active: bool) -> None:
    if p is None:
        return
    if active:
        setattr(p, ANIMA_ACTIVE_ATTR, True)
    elif hasattr(p, "__dict__") and ANIMA_ACTIVE_ATTR in vars(p):
        delattr(p, ANIMA_ACTIVE_ATTR)
    elif hasattr(p, ANIMA_ACTIVE_ATTR):
        setattr(p, ANIMA_ACTIVE_ATTR, False)


def is_reforge_anima_active(p: Any) -> bool:
    return bool(getattr(p, ANIMA_ACTIVE_ATTR, False))


def _is_cond_entry(item: Any) -> bool:
    return (
        isinstance(item, (list, tuple))
        and len(item) == 2
        and torch.is_tensor(item[0])
        and isinstance(item[1], dict)
    )


def _transform_anima_extras(extras: dict, *, keep_count_tag: bool = False) -> tuple[dict, int]:
    import comfy.conds

    new_extras = dict(extras)
    mc = dict(new_extras.get("model_conds") or {})
    if ANIMA_MASK_KEY in mc:
        count = int(new_extras.get(_ANIMA_COUNT_KEY, 0))
        if not keep_count_tag:
            new_extras.pop(_ANIMA_COUNT_KEY, None)
        new_extras["model_conds"] = mc
        return new_extras, count

    w = extras.get("t5xxl_weights")
    count = 0
    if torch.is_tensor(w) and bool((w < 0).any().item()):
        count = int((w < 0).sum().item())
        new_extras["t5xxl_weights"] = w.abs()
        ones = torch.ones_like(w, dtype=torch.float32)
        mask = torch.where(w < 0, -ones, ones).reshape(1, -1, 1)
    else:
        seq_len = int(w.numel()) if torch.is_tensor(w) and w.numel() > 0 else 1
        mask = torch.ones((1, seq_len, 1), dtype=torch.float32)

    mc[ANIMA_MASK_KEY] = comfy.conds.CONDRegular(mask)
    new_extras["model_conds"] = mc
    if keep_count_tag and count > 0:
        new_extras[_ANIMA_COUNT_KEY] = count
    return new_extras, count


def _map_cond_tree(node: Any, fn) -> Any:
    if _is_cond_entry(node):
        return fn(node[0], node[1])
    if isinstance(node, tuple):
        return tuple(_map_cond_tree(child, fn) for child in node)
    if isinstance(node, list):
        return [_map_cond_tree(child, fn) for child in node]
    return node


def _transform_phase_conds(phase_name: str, cond_tree: Any) -> Any:
    seen_masks: set[int] = set()
    total_count = 0

    def _visit_entry(c_tensor: torch.Tensor, extras: dict) -> list:
        nonlocal total_count
        new_extras, count = _transform_anima_extras(extras, keep_count_tag=False)
        mask_cond = new_extras["model_conds"].get(ANIMA_MASK_KEY)
        mask_id = id(mask_cond)
        if mask_id not in seen_masks:
            seen_masks.add(mask_id)
            total_count += count
        return [c_tensor, new_extras]

    transformed = _map_cond_tree(cond_tree, _visit_entry)
    if total_count > 0:
        print(f"NegPiP Enable ({phase_name}: {total_count})")
    return transformed


@contextmanager
def _hooked_anima_clip(clip: Any):
    if clip is None or not hasattr(clip, "encode_from_tokens_scheduled"):
        yield
        return

    has_own = hasattr(clip, "__dict__") and "encode_from_tokens_scheduled" in vars(clip)
    saved = vars(clip)["encode_from_tokens_scheduled"] if has_own else None
    orig_encode = clip.encode_from_tokens_scheduled

    @wraps(orig_encode)
    def negpip_encode_scheduled(tokens, *args, **kwargs):
        encoded = orig_encode(tokens, *args, **kwargs)
        out = []
        for entry in encoded:
            if _is_cond_entry(entry):
                new_extras, _ = _transform_anima_extras(entry[1], keep_count_tag=True)
                out.append([entry[0], new_extras])
            else:
                out.append(entry)
        return out

    clip.encode_from_tokens_scheduled = negpip_encode_scheduled
    try:
        yield
    finally:
        if has_own:
            setattr(clip, "encode_from_tokens_scheduled", saved)
        elif hasattr(clip, "__dict__"):
            vars(clip).pop("encode_from_tokens_scheduled", None)
        else:
            clip.encode_from_tokens_scheduled = orig_encode


def wrap_reforge_anima_conds(original):
    @wraps(original)
    def conds(p, clip, *args, **kwargs):
        if not is_reforge_anima_active(p):
            return original(p, clip, *args, **kwargs)

        with _hooked_anima_clip(clip):
            result = original(p, clip, *args, **kwargs)

        pos, neg = result
        new_pos = _transform_phase_conds("Positive", pos)
        new_neg = _transform_phase_conds("Negative", neg)
        if isinstance(result, tuple):
            return (new_pos, new_neg)
        return [new_pos, new_neg]

    conds._negpip_anima = True
    return conds


def install_reforge_anima_conds() -> None:
    from modules_forge import native_pipeline

    if getattr(native_pipeline, ANIMA_INSTALLED_ATTR, None) is not None:
        return

    wrapper = wrap_reforge_anima_conds(native_pipeline.conds)
    native_pipeline.conds = wrapper
    setattr(native_pipeline, ANIMA_INSTALLED_ATTR, wrapper)


def align_anima_mask(mask: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
    m = mask if mask.ndim == 3 else mask.reshape(mask.shape[0], -1, 1)
    if m.shape[1] < v_in.shape[1]:
        m = F.pad(m, (0, 0, 0, v_in.shape[1] - m.shape[1]), value=1.0)
    elif m.shape[1] > v_in.shape[1]:
        m = m[:, : v_in.shape[1], :]

    if m.shape[0] != v_in.shape[0] and m.shape[0] > 0 and v_in.shape[0] % m.shape[0] == 0:
        m = m.repeat(v_in.shape[0] // m.shape[0], 1, 1)
    return m


def negpip_anima_wrapper(executor, *args, **kwargs):
    mask = kwargs.pop(ANIMA_MASK_KEY, None)
    if not torch.is_tensor(mask):
        return executor(*args, **kwargs)

    t_opts = dict(kwargs.get("transformer_options") or {})
    patches = dict(t_opts.get("patches") or {})
    attn2_list = list(patches.get("attn2_patch") or [])

    def anima_attn2_patch(q_in, k_in, v_in, pe=None, attn_mask=None, extra_options=None):
        m = align_anima_mask(mask, v_in)
        if m.shape[0] == v_in.shape[0]:
            v_in = v_in * m.to(device=v_in.device, dtype=v_in.dtype)
        return {"q": q_in, "k": k_in, "v": v_in}

    attn2_list.append(anima_attn2_patch)
    patches["attn2_patch"] = attn2_list
    t_opts["patches"] = patches
    kwargs["transformer_options"] = t_opts
    return executor(*args, **kwargs)


def hooked_anima_unet(unet: Any) -> Any:
    from comfy.patcher_extension import WrappersMP

    cloned = unet.clone()
    cloned.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, ANIMA_WRAPPER_KEY)
    cloned.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL, ANIMA_WRAPPER_KEY, negpip_anima_wrapper
    )
    return cloned


# ================================================================================ #
# Forge Neo Anima support (guarded behind IS_NEO)
# ================================================================================ #


def patch_anima_negpip(cls: "NegPiP", *, unpatch=False):
    if not IS_NEO:
        return

    if unpatch != cls._patched[1]:
        return

    cls._patched[1] = not cls._patched[1]

    model: "AnimaEngine" = shared.sd_model
    dit: "Anima" = model.forge_objects.unet.model.diffusion_model
    _hook_get_learned_conditioning(model, unpatch)
    _hook_dit_forward(dit, unpatch)
    _hook_forwards(unpatch)
    _hook_compile_conditions(unpatch)


def _hook_get_learned_conditioning(model: "AnimaEngine", remove: bool):
    if remove:
        if hasattr(model, "orig_forward"):
            model.get_learned_conditioning = model.orig_forward
            del model.orig_forward
        return

    model.orig_forward = model.get_learned_conditioning

    engine: "Qwen06Engine" = model.text_processing_engine_qwen

    @torch.inference_mode()
    @wraps(model.orig_forward)
    def negpip_learned_conditioning(prompt: "SdConditioning"):
        conds = model.orig_forward(prompt)
        assert isinstance(conds, list)
        assert len(prompt) == len(conds)

        crossattn = []
        negpip_mask = []
        _count = 0

        for line, cond in zip(prompt, conds):
            assert isinstance(cond, torch.Tensor)

            cond_data = cond.reshape(-1, cond.shape[-1])
            assert cond_data.ndim == 2

            mask = _build_negpip_mask(
                engine,
                line,
                cond_data.shape[0],
                cond_data.device,
                cond_data.dtype,
            )

            _count += int((mask < 0).sum())

            crossattn.append(cond_data * mask.unsqueeze(-1).to(cond_data))
            negpip_mask.append(mask.unsqueeze(-1).to(cond_data))

        if _count > 0:
            key = "Negative" if prompt.is_negative_prompt else "Positive"
            print(f"NegPiP Enable ({key}: {_count})")

        return {
            "crossattn": torch.stack(crossattn, dim=0),
            "c_negpip_mask": torch.stack(negpip_mask, dim=0),
        }

    model.get_learned_conditioning = negpip_learned_conditioning


def _build_negpip_mask(
    text_processing_engine: "Qwen06Engine",
    line: str,
    token_length: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
):
    chunk = text_processing_engine.t5_tokenizer.tokenize_with_weights(line)
    multipliers = list(map(lambda x: x[1], chunk[0]))

    if len(multipliers) == 0:
        return torch.ones(token_length, device=device, dtype=dtype)

    weights = torch.tensor(multipliers, device=device, dtype=dtype)
    ones = torch.ones_like(weights)
    mask = torch.where(weights < 0, -ones, ones)

    if mask.shape[0] < token_length:
        mask = F.pad(mask, (0, token_length - mask.shape[0]), value=1.0)
    elif mask.shape[0] > token_length:
        mask = mask[:token_length]

    return mask


def _hook_dit_forward(dit: "Anima", remove: bool):
    if remove:
        if hasattr(dit, "orig_forward"):
            if getattr(dit.forward, "_negpip", False):
                dit.forward = dit.orig_forward
            del dit.orig_forward
        return

    dit.orig_forward = dit.forward

    @torch.inference_mode()
    @wraps(dit.orig_forward)
    def negpip_forward(
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        transformer_options = kwargs.get("transformer_options", {})

        negpip_mask = kwargs.get("c_negpip_mask", None)
        if negpip_mask is None:
            negpip_mask = torch.ones(
                context.shape[0],
                context.shape[1],
                1,
                device=context.device,
                dtype=context.dtype,
            )

        transformer_options["negpip_mask"] = negpip_mask
        kwargs["transformer_options"] = transformer_options

        return dit.orig_forward(x, timesteps, context, padding_mask, **kwargs)

    negpip_forward._negpip = True
    dit.forward = negpip_forward


def _hook_forwards(remove: bool):
    if remove:
        if hasattr(SelfCrossAttention, "negpip_orig_forward"):
            if getattr(SelfCrossAttention.forward, "_negpip", False):
                SelfCrossAttention.forward = SelfCrossAttention.negpip_orig_forward
            del SelfCrossAttention.negpip_orig_forward
        return

    SelfCrossAttention.negpip_orig_forward = SelfCrossAttention.forward

    @torch.inference_mode()
    @wraps(SelfCrossAttention.negpip_orig_forward)
    def negpip_forward(
        self: "SelfCrossAttention",
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
    ):
        if self.is_SelfAttn:
            return self.negpip_orig_forward(x, context, rope_emb, transformer_options)

        negpip_mask: torch.Tensor = transformer_options.get("negpip_mask", None)

        q = self.q_proj(x)
        context_k = x if context is None else context
        context_v = context_k
        if negpip_mask is not None:
            assert negpip_mask.ndim == context_v.ndim
            if (batch := (x.size(0) // negpip_mask.size(0))) > 1:
                negpip_mask = negpip_mask.repeat(batch, 1, 1)
            context_v = context_v * negpip_mask.to(context_v)

        k = self.k_proj(context_k)
        v = self.v_proj(context_v)

        q, k, v = map(
            lambda t: rearrange(
                t, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim
            ),
            (q, k, v),
        )

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self.v_norm(v)

        if self.is_SelfAttn and rope_emb is not None:
            q = self.apply_rotary_pos_emb(q, rope_emb)
            k = self.apply_rotary_pos_emb(k, rope_emb)

        return self.compute_attention(q, k, v, transformer_options=transformer_options)

    negpip_forward._negpip = True
    SelfCrossAttention.forward = negpip_forward


def _hook_compile_conditions(remove: bool):
    if remove:
        if hasattr(condition, "orig_forward"):
            condition.compile_conditions = condition.orig_forward
            sampling_function.compile_conditions = condition.orig_forward
            del condition.orig_forward
        return

    condition.orig_forward = condition.compile_conditions

    @wraps(condition.orig_forward)
    def compile_conditions(cond):
        if cond is None:
            return None

        if isinstance(cond, dict) and "crossattn" in cond and "vector" not in cond:
            cross_attn = cond["crossattn"]
            model_conds = {"c_crossattn": condition.ConditionCrossAttn(cross_attn)}
            if "c_negpip_mask" in cond:
                model_conds["c_negpip_mask"] = condition.Condition(
                    cond["c_negpip_mask"]
                )
            return [dict(cross_attn=cross_attn, model_conds=model_conds)]

        return condition.orig_forward(cond)

    condition.compile_conditions = compile_conditions
    sampling_function.compile_conditions = compile_conditions
