import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import torch
from lib_negpip import INCOMPATIBLE_EXTENSIONS, IS_NEO, IS_REFORGE
from lib_negpip.anima import (
    hooked_anima_unet,
    install_reforge_anima_conds,
    is_reforge_anima_active,
    patch_anima_negpip,
    set_reforge_anima_active,
)
from lib_negpip.sd import patch_sd_negpip
from lib_negpip.utils import NEG_PATTERN, any_negative, hr_dealer, reset_prompt_cache

from modules import scripts
from modules.prompt_parser import (
    SdConditioning,
    get_learned_conditioning,
    get_learned_conditioning_prompt_schedules,
)
from modules.script_callbacks import CFGDenoiserParams, on_cfg_denoiser


def _verify_ext(p: "StableDiffusionProcessing") -> bool:
    script_runner = getattr(p, "scripts", None)
    script_args = getattr(p, "script_args", None)
    if script_runner is None or script_args is None:
        return True

    for ext in getattr(script_runner, "scripts", ()):
        if ext.title() not in INCOMPATIBLE_EXTENSIONS:
            continue
        if ext.args_from < len(script_args) and script_args[ext.args_from] is True:
            return False

    return True


class NegPiP(scripts.Script):
    _patched: list[bool] = [False, False]
    _hooked_sd_modules: list = []

    def __init__(self):
        self.active: bool = False
        self._sd_model = None

        self.is_xl: bool = False
        self.is_anima: bool = False
        self.is_hr: bool = False

        self.tokenizer = None

        self.has_hr_p: bool = False
        self.has_hr_n: bool = False
        self.rev: bool = True
        self.batch_size: int = 1

        self.conds: list[torch.Tensor] | None = None
        self.c_len: int = 1
        self.c_tokens: list[int] | None = None
        self.conds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]] | None = None
        self.hr_conds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]] | None = None

        self.unconds: list[torch.Tensor] | None = None
        self.uc_len: int = 1
        self.uc_tokens: list[int] | None = None
        self.unconds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]] | None = None
        self.hr_unconds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]] | None = None

        on_cfg_denoiser(self.denoiser_callback)

    def reset(self):
        self.active = False
        self._sd_model = None

        self.is_xl = False
        self.is_anima = False
        self.is_hr = False

        self.tokenizer = None

        self.conds = None
        self.c_tokens = None
        self.conds_all = None
        self.hr_conds_all = None

        self.unconds = None
        self.uc_tokens = None
        self.unconds_all = None
        self.hr_unconds_all = None

        patch_sd_negpip(None, NegPiP, unpatch=True)
        patch_anima_negpip(NegPiP, unpatch=True)

    def title(self):
        return "NegPiP"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return None

    def process_batch(self, p: "StableDiffusionProcessing", *args, **kwargs):
        self.reset()
        set_reforge_anima_active(p, False)

        model = getattr(p, "sd_model", None)
        family = getattr(model, "family", None)
        if family is not None and getattr(family, "sampling_mode", None) == "native":
            if getattr(family, "name", None) == "Anima":
                if not any_negative(p):
                    return
                if not _verify_ext(p):
                    print("NegPiP Disabled")
                    return
                install_reforge_anima_conds()
                set_reforge_anima_active(p, True)
                self.is_anima = True
                reset_prompt_cache(p)
                p.extra_generation_params["NegPiP"] = True
                self.active = True
            return

        if not any_negative(p):
            return

        if not _verify_ext(p):
            print("NegPiP Disabled")
            return

        if IS_NEO and not p.sd_model.is_webui_legacy_model():
            self.is_anima = type(p.sd_model).__name__ == "Anima"
            if self.is_anima:
                patch_anima_negpip(NegPiP)
                reset_prompt_cache(p)
                p.extra_generation_params["NegPiP"] = True
                self.active = True
            return

        self._sd_model = p.sd_model
        self.is_xl = bool(getattr(p.sd_model, "is_sdxl", False))
        self.batch_size = p.batch_size
        self.has_hr_p, self.has_hr_n = hr_dealer(p)
        self.rev = True if IS_REFORGE else (p.sampler_name not in ("DDIM", "PLMS", "UniPC"))

        if IS_NEO:
            self.tokenizer = (
                p.sd_model.text_processing_engine_l.tokenize_line
                if self.is_xl
                else p.sd_model.text_processing_engine.tokenize_line
            )
        else:
            self.tokenizer = (
                p.sd_model.conditioner.embedders[0].tokenize_line
                if self.is_xl
                else p.sd_model.cond_stage_model.tokenize_line
            )

        nip = self._getScheduledNegPip(p.prompts, p.steps)
        pin = self._getScheduledNegPip(p.negative_prompts, p.steps)

        self.conds_all = self._calc_conds(p, nip)
        self.unconds_all = self._calc_conds(p, pin)

        hr_steps: int = getattr(p, "hr_second_pass_steps", 0) or p.steps

        if self.has_hr_p:
            hr_nip = self._getScheduledNegPip(p.hr_prompts, hr_steps)
            self.hr_conds_all = self._calc_conds(p, hr_nip)

        if self.has_hr_n:
            hr_pin = self._getScheduledNegPip(p.hr_negative_prompts, hr_steps)
            self.hr_unconds_all = self._calc_conds(p, hr_pin)

        def calcChunks(a: int, b: int) -> int:
            return a // b if a % b == 0 else a // b + 1

        self.c_len = max(1, calcChunks(self.tokenizer(p.prompts[0])[1], 75))
        self.uc_len = max(1, calcChunks(self.tokenizer(p.negative_prompts[0])[1], 75))

        self._update_step_conds(0)

        patch_sd_negpip(self, NegPiP, sd_model=p.sd_model)
        reset_prompt_cache(p)
        p.extra_generation_params["NegPiP"] = True
        self.active = True

        if len(self.conds_all[0][0][1]) > 0:
            pos_tokens = sum(t for _, t in self.conds_all[0][0][1])
            print(f"NegPiP Enable (Positive: {pos_tokens})")
        if len(self.unconds_all[0][0][1]) > 0:
            neg_tokens = sum(t for _, t in self.unconds_all[0][0][1])
            print(f"NegPiP Enable (Negative: {neg_tokens})")

    def process_before_every_sampling(self, p: "StableDiffusionProcessing", *args, **kwargs):
        if not is_reforge_anima_active(p):
            return
        objects = getattr(getattr(p, "sd_model", None), "forge_objects", None)
        if objects is None or getattr(objects, "unet", None) is None:
            return
        objects.unet = hooked_anima_unet(objects.unet)

    def postprocess(self, p: "StableDiffusionProcessing" = None, *args, **kwargs):
        set_reforge_anima_active(p, False)
        self.reset()

    def before_hr(self, *args, **kwargs):
        self.is_hr = True
        if self.active and not self.is_anima:
            self._update_step_conds(0)

    def _update_step_conds(self, sampling_step: int) -> None:
        conds_list = []
        tokens_list = []

        if self.is_hr and self.has_hr_p:
            conds_src = self.hr_conds_all
        else:
            conds_src = self.conds_all

        if conds_src is not None:
            for step, regions in conds_src[0]:
                if step >= sampling_step + 2:
                    for cond_t, tokens in regions:
                        conds_list.append(cond_t)
                        tokens_list.append(tokens)
                    break
            self.conds = conds_list
            self.c_tokens = tokens_list

        unconds_list = []
        uc_tokens_list = []

        if self.is_hr and self.has_hr_n:
            unconds_src = self.hr_unconds_all
        else:
            unconds_src = self.unconds_all

        if unconds_src is not None:
            for step, regions in unconds_src[0]:
                if step >= sampling_step + 2:
                    for uncond_t, uc_tokens in regions:
                        unconds_list.append(uncond_t)
                        uc_tokens_list.append(uc_tokens)
                    break
            self.unconds = unconds_list
            self.uc_tokens = uc_tokens_list

    def denoiser_callback(self, params: CFGDenoiserParams):
        if (not self.active) or self.is_anima:
            return
        self._update_step_conds(params.sampling_step)

    @staticmethod
    def _getScheduledNegPip(
        prompts: list[str], steps: int
    ) -> list[list[tuple[int, list[tuple[str, float]]]]]:
        """extract the prompts with negative weights"""

        output = []

        scheduled = get_learned_conditioning_prompt_schedules(prompts, steps)
        for i, batch_schedule in enumerate(scheduled):
            stepout = []

            for step, prompt in batch_schedule:
                neg_matches: list[str] = re.findall(NEG_PATTERN, prompt)
                neg_targets = []

                for minusmatch in neg_matches:
                    prompts[i] = prompts[i].replace(minusmatch, "")
                    neg_targets.append(minusmatch.strip("(").strip(")"))

                neg_targets: list[tuple[str, str]] = [
                    tuple(x.rsplit(":", 1)) for x in neg_targets
                ]
                text_weights: list[tuple[str, float]] = []

                for text, weight in neg_targets:
                    if text.strip() in ("BREAK", "AND", "ADDCOL", "ADDROW"):
                        continue
                    if (weight := float(weight)) < 0.0:
                        text_weights.append((text, weight))

                stepout.append((step, text_weights))

            output.append(stepout)

        return output

    def _cond_dealer(
        self, p: "StableDiffusionProcessing", target: tuple[str, float]
    ) -> tuple[torch.Tensor, int]:
        conds = []

        input = SdConditioning(
            [f"({target[0]}:{-target[1]})"],
            width=p.width,
            height=p.height,
        )

        cond = get_learned_conditioning(p.sd_model, input, p.steps)

        _, token_len = self.tokenizer(target[0])

        conds.append(
            cond[0][0].cond[1 : token_len + 2, :]
            if not self.is_xl
            else cond[0][0].cond["crossattn"][1 : token_len + 2, :]
        )

        conds = torch.cat(conds, 0).unsqueeze(0)
        return conds.repeat(self.batch_size, 1, 1), conds.shape[1]

    def _calc_conds(
        self,
        p: "StableDiffusionProcessing",
        targetlist: list[list[tuple[int, list[tuple[str, float]]]]],
    ) -> list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]:
        outconds = []
        for batch in targetlist:
            stepconds = []
            for step, regions in batch:
                regionconds = []
                for targets in regions:
                    conds, c_tokens = self._cond_dealer(p, targets)
                    regionconds.append((conds, c_tokens))
                stepconds.append((step, regionconds))
            outconds.append(stepconds)
        return outconds
