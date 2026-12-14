import atexit
import io
import os
import shlex
import sys
import tempfile
import types
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

env_reforge = os.environ.get("REFORGE_ROOT")
if env_reforge and env_reforge not in sys.path:
    sys.path.insert(0, env_reforge)
elif len(EXT_ROOT.parents) >= 2 and (EXT_ROOT.parents[1] / "modules_forge").is_dir():
    candidate = str(EXT_ROOT.parents[1])
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

_TMP_DATA_DIR = tempfile.TemporaryDirectory(prefix="negpip_reforge_test_")
atexit.register(_TMP_DATA_DIR.cleanup)
_UI_CFG_PATH = str(Path(_TMP_DATA_DIR.name) / "config.json")
os.environ.setdefault("IGNORE_CMD_ARGS_ERRORS", "1")
_extra_cli = (
    f"--cpu --skip-torch-cuda-test "
    f"--data-dir {shlex.quote(_TMP_DATA_DIR.name)} "
    f"--ui-settings-file {shlex.quote(_UI_CFG_PATH)}"
)
os.environ["COMMANDLINE_ARGS"] = (
    f"{os.environ['COMMANDLINE_ARGS']} {_extra_cli}".strip()
    if os.environ.get("COMMANDLINE_ARGS")
    else _extra_cli
)
if "--cpu" not in sys.argv:
    sys.argv.extend(["--cpu", "--data-dir", _TMP_DATA_DIR.name, "--ui-settings-file", _UI_CFG_PATH])

import torch
from torch import nn

import comfy.cli_args

comfy.cli_args.args.cpu = True


class TestNegPiPReforge(unittest.TestCase):
    def test_01_clean_import_no_backend_error_or_ldm_patched_warning(self):
        for mod_name in list(sys.modules):
            if mod_name == "lib_negpip" or mod_name.startswith(("lib_negpip.", "scripts.negpip")):
                sys.modules.pop(mod_name, None)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import lib_negpip
            import lib_negpip.anima
            import lib_negpip.sd
            import lib_negpip.utils
            import scripts.negpip

        self.assertFalse(lib_negpip.IS_NEO)
        self.assertTrue(lib_negpip.IS_REFORGE)
        self.assertNotIn("backend", sys.modules)

        ldm_warnings = [
            w for w in caught if "ldm_patched" in str(w.message) or "ldm_patched" in str(w.filename)
        ]
        self.assertEqual(
            ldm_warnings,
            [],
            f"Unexpected ldm_patched warnings during import: {[str(w.message) for w in ldm_warnings]}",
        )
        self.assertTrue(hasattr(scripts.negpip, "NegPiP"))

    def test_02_stand_down_on_other_native_families(self):
        from scripts.negpip import NegPiP

        script = NegPiP()
        for family_name in ("MOSSImage", "Krea2", "MiniMaxH3Image", "Ideogram4", "Flux"):
            family = types.SimpleNamespace(name=family_name, sampling_mode="native")
            unet_sentinel = object()
            forge_objects = types.SimpleNamespace(unet=unet_sentinel)
            sd_model = types.SimpleNamespace(family=family, forge_objects=forge_objects)
            p = types.SimpleNamespace(
                sd_model=sd_model,
                prompts=["a cat, (pillows:-1.0)"],
                negative_prompts=["blurry, (sharp:-0.5)"],
                hr_prompts=["a cat, (pillows:-1.0)"],
                hr_negative_prompts=["blurry, (sharp:-0.5)"],
                extra_generation_params={},
                cached_c=[1, 2, 3],
                cached_uc=[4, 5, 6],
            )

            script.process_batch(p)
            script.process_before_every_sampling(p)

            self.assertFalse(script.active, f"Script should not activate on {family_name}")
            self.assertFalse(getattr(p, "_negpip_anima_active", False))
            self.assertEqual(p.prompts, ["a cat, (pillows:-1.0)"])
            self.assertEqual(p.negative_prompts, ["blurry, (sharp:-0.5)"])
            self.assertEqual(p.hr_prompts, ["a cat, (pillows:-1.0)"])
            self.assertEqual(p.hr_negative_prompts, ["blurry, (sharp:-0.5)"])
            self.assertNotIn("NegPiP", p.extra_generation_params)
            self.assertIs(p.sd_model.forge_objects.unet, unet_sentinel)
            self.assertEqual(p.cached_c, [1, 2, 3])
            self.assertEqual(p.cached_uc, [4, 5, 6])

    def test_03_anima_conds_wrapper_and_real_cosmos_cross_attention_cpu(self):
        import comfy.conds
        import comfy.model_patcher
        import comfy.ops
        import comfy.patcher_extension
        from comfy.ldm.cosmos.predict2 import Attention
        from comfy.patcher_extension import WrappersMP
        from lib_negpip.anima import (
            ANIMA_INSTALLED_ATTR,
            ANIMA_MASK_KEY,
            ANIMA_WRAPPER_KEY,
            hooked_anima_unet,
            install_reforge_anima_conds,
            wrap_reforge_anima_conds,
        )
        from modules_forge import native_pipeline
        from scripts.negpip import NegPiP

        orig_np_conds = native_pipeline.conds
        orig_np_attr = getattr(native_pipeline, ANIMA_INSTALLED_ATTR, None)
        try:
            # 1. Verify NegPiP.process_batch activates Anima native path without stripping p.prompts
            script = NegPiP()

            class DummyDiffusionModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.attn = Attention(
                        query_dim=32,
                        context_dim=32,
                        n_heads=2,
                        head_dim=16,
                        device="cpu",
                        dtype=torch.float32,
                        operations=comfy.ops.manual_cast,
                    )
                    with torch.no_grad():
                        self.attn.q_proj.weight.copy_(torch.eye(32))
                        self.attn.k_proj.weight.copy_(torch.eye(32))
                        self.attn.v_proj.weight.copy_(torch.eye(32))
                        self.attn.output_proj.weight.copy_(torch.eye(32))
                        self.attn.q_norm.weight.fill_(1.0)
                        self.attn.k_norm.weight.fill_(1.0)

            class DummyBaseModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.diffusion_model = DummyDiffusionModel()

                def memory_required(self, input_shape, cond_shapes=None):
                    return 0

            base_model = DummyBaseModel()
            base_patcher = comfy.model_patcher.ModelPatcher(
                base_model,
                load_device=torch.device("cpu"),
                offload_device=torch.device("cpu"),
            )
            family = types.SimpleNamespace(name="Anima", sampling_mode="native")
            sd_model = types.SimpleNamespace(
                family=family,
                forge_objects=types.SimpleNamespace(unet=base_patcher),
            )
            p = types.SimpleNamespace(
                sd_model=sd_model,
                prompts=["1girl, (glasses:-1.5), smile"],
                negative_prompts=["lowres"],
                extra_generation_params={},
                cached_c=["stale_k", "stale_v", "stale_e"],
                cached_uc=["stale_uk", "stale_uv", "stale_ue"],
            )

            script.process_batch(p)
            # Idempotent install check on modules_forge.native_pipeline
            installed_fn = native_pipeline.conds
            install_reforge_anima_conds()
            self.assertIs(native_pipeline.conds, installed_fn)

            self.assertTrue(script.active)
            self.assertTrue(script.is_anima)
            self.assertTrue(getattr(p, "_negpip_anima_active", False))
            self.assertEqual(p.prompts, ["1girl, (glasses:-1.5), smile"])
            self.assertTrue(p.extra_generation_params.get("NegPiP"))
            self.assertEqual(p.cached_c, [None, None, None])
            self.assertEqual(p.cached_uc, [None, None, None])

            # 2. Test wrap_reforge_anima_conds on realistic nested native_pipeline.conds schedule,
            #    flat [c_tensor, extras] lists, and composition in BOTH orders with a sibling wrapper.
            raw_c = torch.ones((1, 3, 32), dtype=torch.float32)
            raw_uc = torch.ones((1, 3, 32), dtype=torch.float32)
            raw_pos_weights = torch.tensor([1.0, -1.5, 1.0], dtype=torch.float32)
            raw_neg_weights = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)

            def fake_native_conds(p_arg, clip_arg, prompt, negative, steps, variant=None):
                pos_sched = [[(steps, [[raw_c, {"t5xxl_weights": raw_pos_weights.clone()}]])]]
                neg_sched = [[(steps, [[raw_uc, {"t5xxl_weights": raw_neg_weights.clone()}]])]]
                return [pos_sched, neg_sched]

            sibling_calls = []

            def sibling_wrapper(orig):
                def _wrapped(p_arg, clip_arg, *a, **kw):
                    sibling_calls.append("called")
                    return orig(p_arg, clip_arg, *a, **kw)

                return _wrapped

            for composed_conds in (
                sibling_wrapper(wrap_reforge_anima_conds(fake_native_conds)),
                wrap_reforge_anima_conds(sibling_wrapper(fake_native_conds)),
            ):
                sibling_calls.clear()
                # Inactive p -> untouched pass-through
                p_inactive = types.SimpleNamespace(sd_model=sd_model)
                pos_inact, neg_inact = composed_conds(p_inactive, None, "a", "b", 20)
                self.assertTrue(
                    torch.equal(pos_inact[0][0][1][0][1]["t5xxl_weights"], raw_pos_weights)
                )
                self.assertNotIn("model_conds", pos_inact[0][0][1][0][1])

                # Active p -> transforms t5xxl_weights to abs() and attaches c_negpip_anima_mask
                buf = io.StringIO()
                with redirect_stdout(buf):
                    pos_out, neg_out = composed_conds(
                        p, None, p.prompts[0], p.negative_prompts[0], 20
                    )
                log_output = buf.getvalue()
                self.assertIn("NegPiP Enable (Positive: 1)", log_output)
                self.assertNotIn("Negative", log_output)
                self.assertEqual(len(sibling_calls), 2)

                pos_entry_c, pos_extras = pos_out[0][0][1][0]
                neg_entry_c, neg_extras = neg_out[0][0][1][0]
                self.assertIs(pos_entry_c, raw_c)
                self.assertIs(neg_entry_c, raw_uc)

                self.assertTrue(
                    torch.allclose(
                        pos_extras["t5xxl_weights"],
                        torch.tensor([1.0, 1.5, 1.0], dtype=torch.float32),
                    )
                )
                pos_mask_cond = pos_extras["model_conds"][ANIMA_MASK_KEY]
                neg_mask_cond = neg_extras["model_conds"][ANIMA_MASK_KEY]
                self.assertIsInstance(pos_mask_cond, comfy.conds.CONDRegular)
                self.assertIsInstance(neg_mask_cond, comfy.conds.CONDRegular)
                self.assertTrue(
                    torch.allclose(
                        pos_mask_cond.cond,
                        torch.tensor([[[1.0], [-1.0], [1.0]]], dtype=torch.float32),
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        neg_mask_cond.cond,
                        torch.tensor([[[1.0], [1.0], [1.0]]], dtype=torch.float32),
                    )
                )
                self.assertTrue(pos_mask_cond.can_concat(neg_mask_cond))

            # Also verify flat ([ [c, extras] ], [ [uc, extras] ]) & 2D Anima 3.8B v2 weights (1, L_t5)
            def fake_flat_v2_conds(p_arg, clip_arg):
                return (
                    [[raw_c, {"t5xxl_weights": raw_pos_weights.reshape(1, 3).clone()}]],
                    [[raw_uc, {"t5xxl_weights": raw_neg_weights.reshape(1, 3).clone()}]],
                )

            with redirect_stdout(io.StringIO()):
                flat_pos, flat_neg = wrap_reforge_anima_conds(fake_flat_v2_conds)(p, None)
            self.assertEqual(flat_pos[0][1]["t5xxl_weights"].shape, (1, 3))
            self.assertTrue(
                torch.allclose(
                    flat_pos[0][1]["t5xxl_weights"],
                    torch.tensor([[1.0, 1.5, 1.0]], dtype=torch.float32),
                )
            )
            self.assertEqual(
                flat_neg[0][1]["model_conds"][ANIMA_MASK_KEY].cond.shape, (1, 3, 1)
            )

            # 3. Verify process_before_every_sampling clones unet without mutating base_patcher
            script.process_before_every_sampling(p)
            wrapped_unet = p.sd_model.forge_objects.unet
            self.assertIsNot(wrapped_unet, base_patcher)
            self.assertEqual(
                len(base_patcher.get_wrappers(WrappersMP.DIFFUSION_MODEL, ANIMA_WRAPPER_KEY)),
                0,
            )
            self.assertEqual(
                len(wrapped_unet.get_wrappers(WrappersMP.DIFFUSION_MODEL, ANIMA_WRAPPER_KEY)),
                1,
            )

            # 4. Simulate preprocess_text_embeds (scales first L_t5=3 tokens by +|w|, pads to 512)
            #    plus Anima 3.8B Dual Semantic Connector extra tokens appended on right up to 580!
            abs_w = pos_extras["t5xxl_weights"].reshape(1, 3, 1)  # [1.0, 1.5, 1.0]
            t5_tokens = torch.ones((1, 3, 32), dtype=torch.float32) * abs_w
            pad_to_512 = torch.ones((1, 512 - 3, 32), dtype=torch.float32)
            qwen35_extra = torch.ones((1, 580 - 512, 32), dtype=torch.float32)
            context_580 = torch.cat([t5_tokens, pad_to_512, qwen35_extra], dim=1)
            self.assertEqual(context_580.shape, (1, 580, 32))

            # Test with B_v = 2 (verifying mask B_m=1 repeats cleanly to B_v=2)
            x_lat = torch.ones((2, 8, 32), dtype=torch.float32)
            context_580_b2 = context_580.repeat(2, 1, 1)
            captured_qkv_inputs = {}
            attn_mod = base_model.diffusion_model.attn
            orig_k_proj = attn_mod.k_proj.forward
            orig_v_proj = attn_mod.v_proj.forward

            def spy_k_proj(inp):
                captured_qkv_inputs["k_input"] = inp.detach().clone()
                return orig_k_proj(inp)

            def spy_v_proj(inp):
                captured_qkv_inputs["v_input"] = inp.detach().clone()
                return orig_v_proj(inp)

            attn_mod.k_proj.forward = spy_k_proj
            attn_mod.v_proj.forward = spy_v_proj
            try:
                t_opts = {"wrappers": wrapped_unet.wrappers}
                wrappers = comfy.patcher_extension.get_all_wrappers(
                    WrappersMP.DIFFUSION_MODEL, t_opts
                )

                def run_dit_step(x_in, ctx_in, **kw):
                    inner_opts = kw.get("transformer_options", {})
                    self.assertNotIn(ANIMA_MASK_KEY, kw)
                    return attn_mod(x_in, context=ctx_in, transformer_options=inner_opts)

                out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
                    run_dit_step,
                    base_model.diffusion_model,
                    wrappers,
                ).execute(
                    x_lat,
                    context_580_b2,
                    transformer_options=t_opts,
                    c_negpip_anima_mask=pos_mask_cond.cond,
                )
            finally:
                attn_mod.k_proj.forward = orig_k_proj
                attn_mod.v_proj.forward = orig_v_proj

            self.assertEqual(out.shape, (2, 8, 32))
            k_in = captured_qkv_inputs["k_input"]
            v_in = captured_qkv_inputs["v_input"]
            self.assertEqual(k_in.shape, (2, 580, 32))
            self.assertEqual(v_in.shape, (2, 580, 32))

            # Token 0: +1.0 on both k and v
            self.assertTrue(torch.allclose(k_in[:, 0, :], torch.full((2, 32), 1.0)))
            self.assertTrue(torch.allclose(v_in[:, 0, :], torch.full((2, 32), 1.0)))
            # Token 1 (glasses:-1.5): +1.5 on k_input, -1.5 on v_input!
            self.assertTrue(torch.allclose(k_in[:, 1, :], torch.full((2, 32), 1.5)))
            self.assertTrue(torch.allclose(v_in[:, 1, :], torch.full((2, 32), -1.5)))
            # Token 2: +1.0 on both k and v
            self.assertTrue(torch.allclose(k_in[:, 2, :], torch.full((2, 32), 1.0)))
            self.assertTrue(torch.allclose(v_in[:, 2, :], torch.full((2, 32), 1.0)))
            # Tokens beyond L_t5 (3..512 T5 pad region AND 512..580 Anima 3.8B Qwen3.5 tokens): +1.0 on both!
            self.assertTrue(torch.allclose(k_in[:, 3:, :], torch.ones((2, 577, 32))))
            self.assertTrue(torch.allclose(v_in[:, 3:, :], torch.ones((2, 577, 32))))

            # Postprocess cleans up active flag on p
            script.postprocess(p)
            self.assertFalse(getattr(p, "_negpip_anima_active", False))
            self.assertFalse(script.active)
            # Ensure hooked_anima_unet is idempotent when called twice
            rehooked = hooked_anima_unet(wrapped_unet)
            self.assertEqual(
                len(rehooked.get_wrappers(WrappersMP.DIFFUSION_MODEL, ANIMA_WRAPPER_KEY)),
                1,
            )
        finally:
            native_pipeline.conds = orig_np_conds
            if orig_np_attr is None:
                if hasattr(native_pipeline, ANIMA_INSTALLED_ATTR):
                    delattr(native_pipeline, ANIMA_INSTALLED_ATTR)
            else:
                setattr(native_pipeline, ANIMA_INSTALLED_ATTR, orig_np_attr)

    def test_04_sd_cross_attention_batch_alignment_and_value_sign_flip(self):
        import comfy.ops
        from comfy.ldm.modules.attention import CrossAttention
        import lib_negpip.sd as sd_mod
        from scripts.negpip import NegPiP

        torch.manual_seed(42)
        dim = 32
        heads = 2
        dim_head = 16

        class DummyUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn2 = CrossAttention(
                    query_dim=dim,
                    context_dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    dtype=torch.float32,
                    device="cpu",
                    operations=comfy.ops.manual_cast,
                )

        unet = DummyUNet()
        sd_model = types.SimpleNamespace(
            forge_objects=types.SimpleNamespace(
                unet=types.SimpleNamespace(
                    model=types.SimpleNamespace(diffusion_model=unet)
                )
            )
        )

        script = NegPiP()
        script.reset()
        script.active = True
        script._sd_model = sd_model
        script.is_xl = False
        script.batch_size = 2
        script.rev = True  # [uncond, cond]

        # Simulate _cond_dealer output for batch_size=2: shape (2, T, D)
        c_neg_tokens = 4
        uc_neg_tokens = 3
        neg_cond_tensor = torch.randn(1, c_neg_tokens, dim).repeat(2, 1, 1)
        neg_uncond_tensor = torch.randn(1, uc_neg_tokens, dim).repeat(2, 1, 1)
        script.conds = [neg_cond_tensor]
        script.c_tokens = [c_neg_tokens]
        script.unconds = [neg_uncond_tensor]
        script.uc_tokens = [uc_neg_tokens]

        sd_mod.patch_sd_negpip(script, NegPiP, sd_model=sd_model)
        try:
            recorded_calls = []
            orig_opt_attn = sd_mod.optimized_attention

            def spy_opt_attn(q, k, v, h, mask=None, **kw):
                recorded_calls.append(
                    {
                        "q": q.detach().clone(),
                        "k": k.detach().clone(),
                        "v": v.detach().clone(),
                    }
                )
                return orig_opt_attn(q, k, v, h, mask, **kw)

            sd_mod.optimized_attention = spy_opt_attn
            try:
                # Case A: Paired full batch (batch_size=2 -> x.shape[0] == 4, c_len == uc_len == 1)
                script.c_len = 1
                script.uc_len = 1
                recorded_calls.clear()
                x4 = torch.randn(4, 16, dim)
                ctx4 = torch.randn(4, 77, dim)
                out4 = unet.attn2(x4, context=ctx4)
                self.assertEqual(out4.shape, (4, 16, dim))
                self.assertEqual(len(recorded_calls), 2)

                expected_ctx_p = torch.cat([ctx4[2:], neg_cond_tensor], dim=1)
                expected_k_p = unet.attn2.to_k(expected_ctx_p)
                expected_v_p = unet.attn2.to_v(expected_ctx_p)
                expected_v_p[:, -c_neg_tokens:, :] = -expected_v_p[:, -c_neg_tokens:, :]

                expected_ctx_n = torch.cat([ctx4[:2], neg_uncond_tensor], dim=1)
                expected_k_n = unet.attn2.to_k(expected_ctx_n)
                expected_v_n = unet.attn2.to_v(expected_ctx_n)
                expected_v_n[:, -uc_neg_tokens:, :] = -expected_v_n[:, -uc_neg_tokens:, :]

                self.assertTrue(torch.allclose(recorded_calls[0]["k"], expected_k_p, atol=1e-6))
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], expected_v_p, atol=1e-6))
                self.assertTrue(torch.allclose(recorded_calls[1]["k"], expected_k_n, atol=1e-6))
                self.assertTrue(torch.allclose(recorded_calls[1]["v"], expected_v_n, atol=1e-6))

                # Case B: Paired under parallel_rows_calc_cond_batch (batch_size=2, B_row=1 -> x.shape[0] == 2)
                recorded_calls.clear()
                x2_row = torch.randn(2, 16, dim)
                ctx2_row = torch.randn(2, 77, dim)
                out2_row = unet.attn2(x2_row, context=ctx2_row)
                self.assertEqual(out2_row.shape, (2, 16, dim))
                self.assertEqual(len(recorded_calls), 2)

                expected_ctx_p1 = torch.cat([ctx2_row[1:], neg_cond_tensor[:1]], dim=1)
                expected_v_p1 = unet.attn2.to_v(expected_ctx_p1)
                expected_v_p1[:, -c_neg_tokens:, :] = -expected_v_p1[:, -c_neg_tokens:, :]

                expected_ctx_n1 = torch.cat([ctx2_row[:1], neg_uncond_tensor[:1]], dim=1)
                expected_v_n1 = unet.attn2.to_v(expected_ctx_n1)
                expected_v_n1[:, -uc_neg_tokens:, :] = -expected_v_n1[:, -uc_neg_tokens:, :]

                self.assertTrue(torch.allclose(recorded_calls[0]["v"], expected_v_p1, atol=1e-6))
                self.assertTrue(torch.allclose(recorded_calls[1]["v"], expected_v_n1, atol=1e-6))

                # Case C: Unpaired c_len != uc_len with x.shape[0] == 1 (under parallel_rows B_row=1)
                script.c_len = 2
                script.uc_len = 1
                recorded_calls.clear()
                x1_cond = torch.randn(1, 16, dim)
                ctx1_cond = torch.randn(1, 154, dim)
                out1_cond = unet.attn2(x1_cond, context=ctx1_cond)
                self.assertEqual(out1_cond.shape, (1, 16, dim))
                self.assertEqual(len(recorded_calls), 1)
                exp_ctx1_c = torch.cat([ctx1_cond, neg_cond_tensor[:1]], dim=1)
                exp_v1_c = unet.attn2.to_v(exp_ctx1_c)
                exp_v1_c[:, -c_neg_tokens:, :] = -exp_v1_c[:, -c_neg_tokens:, :]
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], exp_v1_c, atol=1e-6))

                recorded_calls.clear()
                x1_uncond = torch.randn(1, 16, dim)
                ctx1_uncond = torch.randn(1, 77, dim)
                out1_uncond = unet.attn2(x1_uncond, context=ctx1_uncond)
                self.assertEqual(out1_uncond.shape, (1, 16, dim))
                self.assertEqual(len(recorded_calls), 1)
                exp_ctx1_uc = torch.cat([ctx1_uncond, neg_uncond_tensor[:1]], dim=1)
                exp_v1_uc = unet.attn2.to_v(exp_ctx1_uc)
                exp_v1_uc[:, -uc_neg_tokens:, :] = -exp_v1_uc[:, -uc_neg_tokens:, :]
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], exp_v1_uc, atol=1e-6))

                # Case D: Unpaired c_len != uc_len with x.shape[0] == 2 (batch_size=2 full unpaired)
                recorded_calls.clear()
                x2_cond = torch.randn(2, 16, dim)
                ctx2_cond = torch.randn(2, 154, dim)
                out2_cond = unet.attn2(x2_cond, context=ctx2_cond)
                self.assertEqual(out2_cond.shape, (2, 16, dim))
                self.assertEqual(len(recorded_calls), 1)
                exp_ctx2_c = torch.cat([ctx2_cond, neg_cond_tensor], dim=1)
                exp_v2_c = unet.attn2.to_v(exp_ctx2_c)
                exp_v2_c[:, -c_neg_tokens:, :] = -exp_v2_c[:, -c_neg_tokens:, :]
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], exp_v2_c, atol=1e-6))

                recorded_calls.clear()
                x2_uncond = torch.randn(2, 16, dim)
                ctx2_uncond = torch.randn(2, 77, dim)
                out2_uncond = unet.attn2(x2_uncond, context=ctx2_uncond)
                self.assertEqual(out2_uncond.shape, (2, 16, dim))
                self.assertEqual(len(recorded_calls), 1)
                exp_ctx2_uc = torch.cat([ctx2_uncond, neg_uncond_tensor], dim=1)
                exp_v2_uc = unet.attn2.to_v(exp_ctx2_uc)
                exp_v2_uc[:, -uc_neg_tokens:, :] = -exp_v2_uc[:, -uc_neg_tokens:, :]
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], exp_v2_uc, atol=1e-6))

                # Case E: Paired via ComfyUI transformer_options["cond_or_uncond"] = [1, 0] even when c_len != uc_len
                recorded_calls.clear()
                x2_padded = torch.randn(2, 16, dim)
                ctx2_padded = torch.randn(2, 154, dim)
                out2_padded = unet.attn2(
                    x2_padded,
                    context=ctx2_padded,
                    transformer_options={"cond_or_uncond": [1, 0]},
                )
                self.assertEqual(out2_padded.shape, (2, 16, dim))
                self.assertEqual(len(recorded_calls), 2)

                # Case F: Multiple negative tags in one prompt (len(script.conds) == 2)
                extra_cond_tensor = torch.randn(1, 2, dim).repeat(2, 1, 1)
                script.conds = [neg_cond_tensor, extra_cond_tensor]
                script.c_tokens = [c_neg_tokens, 2]
                script.c_len = 1
                script.uc_len = 1
                recorded_calls.clear()
                out_multi = unet.attn2(x2_row, context=ctx2_row)
                self.assertEqual(out_multi.shape, (2, 16, dim))
                exp_ctx_multi = torch.cat(
                    [ctx2_row[1:], neg_cond_tensor[:1], extra_cond_tensor[:1]], dim=1
                )
                exp_v_multi = unet.attn2.to_v(exp_ctx_multi)
                exp_v_multi[:, -(c_neg_tokens + 2) :, :] = -exp_v_multi[
                    :, -(c_neg_tokens + 2) :, :
                ]
                self.assertTrue(torch.allclose(recorded_calls[0]["v"], exp_v_multi, atol=1e-6))
            finally:
                sd_mod.optimized_attention = orig_opt_attn
        finally:
            script.reset()
            self.assertFalse(hasattr(unet.attn2, "orig_forward"))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
