from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

import torch

from lib_negpip import IS_NEO, IS_REFORGE
from modules import shared

if IS_NEO:
    from backend.attention import attention_function as optimized_attention
elif IS_REFORGE:
    from comfy.ldm.modules.attention import optimized_attention
else:
    from ldm_patched.ldm.modules.attention import optimized_attention


def _match_batch(conds: torch.Tensor, target_b: int) -> torch.Tensor:
    if conds.shape[0] == target_b:
        return conds
    if conds.shape[0] == 1:
        return conds.expand(target_b, -1, -1)
    if target_b < conds.shape[0]:
        return conds[:target_b]
    if target_b % conds.shape[0] == 0:
        return conds.repeat(target_b // conds.shape[0], 1, 1)
    repeats = (target_b + conds.shape[0] - 1) // conds.shape[0]
    return conds.repeat(repeats, 1, 1)[:target_b]


def _merge_regions(conds_list, tokens_list):
    if not conds_list or not tokens_list:
        return None, 0
    if len(conds_list) == 1:
        return conds_list[0], tokens_list[0]
    return torch.cat(conds_list, dim=1), sum(tokens_list)


def patch_sd_negpip(instance: "NegPiP", cls: "NegPiP", *, unpatch=False, sd_model=None):
    if unpatch != cls._patched[0]:
        return

    cls._patched[0] = not cls._patched[0]

    if unpatch:
        hooked = getattr(cls, "_hooked_sd_modules", None)
        if hooked:
            for module in hooked:
                _hook_forward(instance, module, True)
            cls._hooked_sd_modules = []
            return

    model = sd_model or getattr(instance, "_sd_model", None) or getattr(shared, "sd_model", None)
    if model is None:
        return

    unet = model.forge_objects.unet.model.diffusion_model
    hooked_modules = []
    for name, module in unet.named_modules():
        if "attn2" in name and module.__class__.__name__ == "CrossAttention":
            _hook_forward(instance, module, unpatch)
            if not unpatch:
                hooked_modules.append(module)
    cls._hooked_sd_modules = hooked_modules


# ================================================================================ #


def _hook_forward(cls: "NegPiP", module, remove: bool):
    if remove:
        if hasattr(module, "orig_forward"):
            module.forward = module.orig_forward
            del module.orig_forward
        return

    module.orig_forward = module.forward

    @torch.inference_mode()
    @wraps(module.orig_forward)
    def forward(x, context=None, value=None, mask=None, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options")
        cond_or_uncond = (
            transformer_options.get("cond_or_uncond")
            if isinstance(transformer_options, dict)
            else None
        )

        @torch.inference_mode()
        def sub_forward(x, context, value, mask, conds, c_tokens, unconds, uc_tokens):
            if context is None:
                return _main_forward(
                    cls, module, x, x, value, mask, 0, transformer_options=transformer_options
                )

            if (
                isinstance(cond_or_uncond, (list, tuple))
                and len(cond_or_uncond) >= 2
                and len(set(cond_or_uncond)) > 1
                and x.shape[0] == context.shape[0]
                and x.shape[0] % len(cond_or_uncond) == 0
            ):
                if len(cond_or_uncond) == 2:
                    rev_call = cond_or_uncond[0] == 1
                    is_paired = True
                else:
                    n_chunks = len(cond_or_uncond)
                    x_chunks = x.chunk(n_chunks)
                    ctx_chunks = context.chunk(n_chunks)
                    val_chunks = value.chunk(n_chunks) if value is not None else [None] * n_chunks
                    outs = []
                    for flag, ix, ictx, ival in zip(cond_or_uncond, x_chunks, ctx_chunks, val_chunks):
                        toks = 0
                        if flag == 0 and conds is not None:
                            mc = _match_batch(conds, ictx.shape[0])
                            ictx = torch.cat((ictx, mc), 1)
                            if ival is not None:
                                ival = torch.cat((ival, mc), 1)
                            toks = c_tokens
                        elif flag == 1 and unconds is not None:
                            mu = _match_batch(unconds, ictx.shape[0])
                            ictx = torch.cat((ictx, mu), 1)
                            if ival is not None:
                                ival = torch.cat((ival, mu), 1)
                            toks = uc_tokens
                        outs.append(
                            _main_forward(
                                cls,
                                module,
                                ix,
                                ictx,
                                ival,
                                mask,
                                toks,
                                transformer_options=transformer_options,
                            )
                        )
                    return torch.cat(outs, dim=0)
            elif cond_or_uncond is None:
                is_paired = (
                    cls.c_len == cls.uc_len
                    and x.shape[0] == context.shape[0]
                    and x.shape[0] % 2 == 0
                )
                rev_call = cls.rev
            else:
                is_paired = False
                rev_call = cls.rev

            if is_paired:
                if rev_call:
                    contn, contp = context.chunk(2)
                    ixn, ixp = x.chunk(2)
                    valn, valp = value.chunk(2) if value is not None else (None, None)
                else:
                    contp, contn = context.chunk(2)
                    ixp, ixn = x.chunk(2)
                    valp, valn = value.chunk(2) if value is not None else (None, None)

                if conds is not None:
                    conds = _match_batch(conds, contp.shape[0])
                    contp = torch.cat((contp, conds), 1)
                    if valp is not None:
                        valp = torch.cat((valp, conds), 1)
                if unconds is not None:
                    unconds = _match_batch(unconds, contn.shape[0])
                    contn = torch.cat((contn, unconds), 1)
                    if valn is not None:
                        valn = torch.cat((valn, unconds), 1)

                xp = _main_forward(
                    cls,
                    module,
                    ixp,
                    contp,
                    valp,
                    mask,
                    c_tokens if conds is not None else 0,
                    transformer_options=transformer_options,
                )
                xn = _main_forward(
                    cls,
                    module,
                    ixn,
                    contn,
                    valn,
                    mask,
                    uc_tokens if unconds is not None else 0,
                    transformer_options=transformer_options,
                )

                return torch.cat([xn, xp]) if rev_call else torch.cat([xp, xn])

            tokens = 0
            if isinstance(cond_or_uncond, (list, tuple)) and len(set(cond_or_uncond)) == 1:
                is_cond_call = cond_or_uncond[0] == 0
                is_uncond_call = cond_or_uncond[0] == 1
            else:
                is_cond_call = context.shape[1] == cls.c_len * 77
                is_uncond_call = not is_cond_call and context.shape[1] == cls.uc_len * 77

            if is_cond_call and conds is not None:
                conds = _match_batch(conds, context.shape[0])
                context = torch.cat([context, conds], 1)
                if value is not None:
                    value = torch.cat([value, conds], 1)
                tokens = c_tokens
            elif is_uncond_call and unconds is not None:
                unconds = _match_batch(unconds, context.shape[0])
                context = torch.cat([context, unconds], 1)
                if value is not None:
                    value = torch.cat([value, unconds], 1)
                tokens = uc_tokens

            return _main_forward(
                cls,
                module,
                x,
                context,
                value,
                mask,
                tokens,
                transformer_options=transformer_options,
            )

        merged_conds, merged_c_tokens = _merge_regions(cls.conds, cls.c_tokens)
        merged_unconds, merged_uc_tokens = _merge_regions(cls.unconds, cls.uc_tokens)
        return sub_forward(
            x,
            context,
            value,
            mask,
            merged_conds,
            merged_c_tokens,
            merged_unconds,
            merged_uc_tokens,
        )

    module.forward = forward


@torch.inference_mode()
def _main_forward(
    cls: "NegPiP",
    attn,
    x: torch.Tensor,
    ctx: torch.Tensor,
    value,
    mask,
    tokens: int,
    transformer_options=None,
):
    q = attn.to_q(x)
    ctx = ctx.to(x.dtype)
    k = attn.to_k(ctx)

    if value is not None:
        v = attn.to_v(value.to(x.dtype))
    else:
        v = attn.to_v(ctx)

    if cls.active and tokens:
        v = v.clone()
        v[:, -tokens:, :] = -v[:, -tokens:, :]

    if IS_REFORGE:
        extra_kwargs = {}
        if hasattr(attn, "attn_precision"):
            extra_kwargs["attn_precision"] = attn.attn_precision
        if hasattr(attn, "comfy_attention"):
            extra_kwargs["preferred_attention"] = attn.comfy_attention
        if transformer_options is not None:
            extra_kwargs["transformer_options"] = transformer_options
        out = optimized_attention(q, k, v, attn.heads, mask, **extra_kwargs)
    else:
        out = optimized_attention(q, k, v, attn.heads, mask)
    return attn.to_out(out)
