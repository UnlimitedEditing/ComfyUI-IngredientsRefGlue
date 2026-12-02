# ComfyUI-IngredientsRefGlue

One node, `UE_IngredientsRefPrep`, that lets the LTX-2.3 **Ingredients** IC-LoRA be driven like a
ref2va workflow: separate reference pictures plus a prompt that refers to them as `<Picture N>`.

It feeds [gregowahoo/comfyui-ingredients-sheet-builder](https://github.com/gregowahoo/comfyui-ingredients-sheet-builder)
(`IngredientsSheetBuilder`), which draws the black reference sheet and writes the trained prompt format
(`Reference sheet: desc; desc; location  Generated video: action`).

## Inputs
- `prompt`: declarations + action, e.g.
  `<Picture 1> (location): a cosy restaurant interior. <Picture 2> Marco: a chef in a white jacket. Marco walks through <Picture 1>.`
  Handles accepted: `<Picture N>`, `Picture N`, `<imageN>`, `@imageN`, `@N`. A declaration ends at its sentence end
  (or, when the prompt contains `Generated video:`, at the next declaration).
- `image1`..`image4`: local file name (ComfyUI input dir), absolute path or http(s) URL. Empty = unused.
- `init_image_url` / `init_image_filename`: used as picture 1 when `image1` is empty.
- `location_picture`: 0 auto, 1-4 that picture, -1 none.
- `width`, `height`: video size; 0 = 768x448; snapped to multiples of 32.

## Outputs
Location image/id/desc, up to 4 panel images/ids/descs, the action text with handles replaced, panel count,
sheet size (2x the video size) and video size, plus an info string (also printed to the log with the raw prompt).

Used by the Graydient workflow `ingredients-ref2va-ltx25`.
