# SD Forge Negative Prompt in Prompt (reForge)

This is a **reForge (Gradio 6 + ComfyUI backend)** fork of [`sd-forge-negpip`](https://github.com/Haoming02/sd-forge-negpip), implementing **NegPiP** (Negative Prompt in Prompt) so you can assign negative emphasis weights inside the positive prompt field to suppress a concept, or inside the negative prompt field to enforce a concept.

Also remains compatible with Forge [Classic](https://github.com/Haoming02/sd-webui-forge-classic/tree/classic) and [Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo).

> [!IMPORTANT]
> ### Supported Architectures on reForge
> - **SD 1.5 / SD 2.x** (including `batch_size > 1` with `parallel_rows_calc_cond_batch`)
> - **SDXL** (including `batch_size > 1` with `parallel_rows_calc_cond_batch`)
> - **Anima (2B & 3.8B)** via reForge's native ComfyUI pipeline (including Anima 3.8B Dual Semantic Connector / CrossAdapter, with zero global monkey-patching of `comfy/` modules and full SageAttention speed)
>
> ### Side-by-Side Coexistence with `neo-krea2-negpip`
> This extension automatically stands down without modifying prompts or models on all other native DiT, video, and audio families (**Krea 2**, **MOSS-Image**, **MiniMax H3**, **Ideogram 4**, **Flux**, **SD3**, **Lumina 2**, **Qwen-Image**, **Wan**, **LTX**, **ACE-Step**, etc.), so it can be installed side-by-side with `neo-krea2-negpip` (which handles Krea 2, MOSS-Image, MiniMax H3, and Ideogram 4).

## How to Use

- Add `(foo:-1.0)` in the `positive prompt` to **remove** a concept
- Add `(bar:-1.0)` in the `negative prompt` to **enforce** a concept

## Examples

<table>
    <tr>
        <th>Base</th>
        <th><code>(aqua hair:-1.0)</code><br>in <b>Positive</b> Prompt</th>
        <th><code>(aqua hair:1.5)</code><br>in <b>Negative</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/off.webp" width=256></td>
        <td><img src="./img/negpip.webp" width=256></td>
        <td><img src="./img/neg.webp" width=256></td>
    </tr>
</table>

- **Full Prompts**

```
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```
