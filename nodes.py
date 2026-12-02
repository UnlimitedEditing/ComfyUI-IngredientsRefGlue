"""UE_IngredientsRefPrep: turn separate reference pictures + a ref2va-style prompt into the
inputs of gregowahoo/comfyui-ingredients-sheet-builder (IngredientsSheetBuilder), so the
LTX-2.3 "ingredients" IC-LoRA can be driven like a ref2va workflow.

Prompt grammar (handles are case-insensitive, angle brackets optional):
    <Picture 1>: a cosy restaurant interior with wooden tables.
    <Picture 2> Chef Marco: a chef in a white jacket and tall hat.
    <Picture 3> (location): a rainy street at night.
    Chef Marco carries the plate from <Picture 2> through <Picture 1>, slow push-in.

  * A declaration is a handle, an optional name and/or "(location)" / "(prop)" role, a colon,
    then the description up to the end of that sentence (". " or ";" or a new line).
  * Everything that is not a declaration is the action ("Generated video:" part). Handles left in
    the action are replaced by the picture's name, or by the start of its description.
  * If the prompt contains "Generated video:", everything after it is the action and everything
    before it (minus "Reference sheet:") is declarations or, with no handles, a free description
    of a ready-made sheet passed as image1 (backwards compatible with animate-ingredients-ltx25).
  * Handle forms accepted: <Picture N>, Picture N, <imageN>, @imageN, @N  (N = 1..4).
"""
import io
import os
import re
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import folder_paths
except Exception:  # running outside ComfyUI (tests)
    folder_paths = None

MAX_PICS = 4
DEFAULT_W, DEFAULT_H = 768, 448
_H = r"(?:<\s*picture\s*([1-9])\s*>|<\s*image\s*([1-9])\s*>|@image\s*([1-9])\b|@([1-9])\b|\bpicture\s*([1-9])\b)"
HANDLE_RE = re.compile(_H, re.I)
DECL_RE = re.compile(_H + r"\s*([^:.;\n<@]{0,48}?)\s*:\s*", re.I)
GENVID_RE = re.compile(r"generated\s+video\s*:", re.I)
REFSHEET_RE = re.compile(r"^\s*reference\s+sheet\s*:\s*", re.I)
ROLE_RE = re.compile(r"\(\s*(location|setting|background|place|scene|prop|item|object|character|person)\s*\)|\b(location|setting|background)\b", re.I)
LOC_WORDS = re.compile(
    r"\b(interior|room|restaurant|cafe|café|bar|pub|kitchen|street|alley|city|town|village|beach|forest|woods|park|"
    r"garden|landscape|mountains?|desert|field|office|studio|house|home|bedroom|living\s*room|shop|store|market|"
    r"warehouse|hall|church|castle|stadium|classroom|library|hospital|station|airport|harbou?r|lake|river|ocean|sea|"
    r"skyline|rooftop|courtyard|corridor|hallway|lobby|location|setting|background|environment|scenery|scene)\b", re.I)
SENT_END = re.compile(r"(?:[.;!?](?=\s|$)|\n)")


def _num(m):
    return int(next(g for g in m.groups()[:5] if g))


def _clean(s):
    s = " ".join((s or "").split())
    return re.sub(r"\s+([,.;:!?])", r"\1", s).strip(" ;,")


def _short(desc):
    """Short reference for a picture inside the action text: 'the <head noun phrase>'."""
    s = re.split(r",|\(|;|\s(?:with|in|on|at|wearing|holding|and|from|that|which|who)\s", desc, 1)[0].strip()
    words = s.split()[:8]
    if words and words[0].lower() in ("a", "an", "the", "some"):
        words = words[1:]
    return ("the " + " ".join(words)) if words else ""


def parse_prompt(prompt):
    """Return (decls {n: {'name','desc','role'}}, action, free_ref_text)."""
    text = (prompt or "").replace("\r", "")
    head, action = None, None
    m = GENVID_RE.search(text)
    if m:
        head, action = text[:m.start()], text[m.end():]
        head = REFSHEET_RE.sub("", head)
    decls, rest_parts = {}, []
    src = head if head is not None else text
    pos = 0
    matches = list(DECL_RE.finditer(src))
    for i, dm in enumerate(matches):
        if dm.start() < pos:
            continue
        rest_parts.append(src[pos:dm.start()])
        n = _num(dm)
        label = dm.group(6) or ""
        body_start = dm.end()
        if head is not None:  # declarations run until the next declaration
            nxt = next((x.start() for x in matches[i + 1:] if x.start() >= body_start), len(src))
            body_end = nxt
        else:                 # declarations end at the end of their sentence
            se = SENT_END.search(src, body_start)
            body_end = se.end() if se else len(src)
        desc = _clean(src[body_start:body_end].rstrip(".;\n "))
        role = ""
        rm = ROLE_RE.search(label)
        if rm:
            role = (rm.group(1) or rm.group(2) or "").lower()
            label = ROLE_RE.sub("", label)
        name = _clean(label.strip(" -–—()"))
        if 1 <= n <= MAX_PICS:
            decls[n] = {"name": name, "desc": desc, "role": role}
        pos = body_end
    rest_parts.append(src[pos:])
    rest = _clean(" ".join(rest_parts).replace("<", " ").replace(">", " "))
    free_ref = ""
    if head is not None:
        free_ref = rest           # free text before "Generated video:" with no handles
        action = _clean(action.replace("<", " ").replace(">", " "))
    else:
        action = rest
    return decls, action, free_ref


def substitute_handles(action, decls):
    def rep(m):
        n = _num(m)
        d = decls.get(n)
        if not d:
            return "the element shown in the reference sheet"
        return d["name"] or _short(d["desc"]) or "the element shown in the reference sheet"
    return _clean(HANDLE_RE.sub(rep, action))


def _load_image(ref):
    ref = (ref or "").strip()
    if not ref:
        return None
    if re.match(r"^https?://", ref, re.I):
        req = urllib.request.Request(ref, headers={"User-Agent": "Mozilla/5.0 ComfyUI-IngredientsRefGlue"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        img = Image.open(io.BytesIO(data))
    else:
        path = ref
        if not os.path.isfile(path) and folder_paths is not None:
            try:
                path = folder_paths.get_annotated_filepath(ref)
            except Exception:
                path = os.path.join(folder_paths.get_input_directory(), ref)
        if not os.path.isfile(path):
            print(f"[IngredientsRefGlue] WARNING: image '{ref}' not found, skipped")
            return None
        img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (0, 0, 0))   # transparent -> black, matches the sheet background
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def _snap(v, default, mult=32, lo=256, hi=1536):
    v = int(v or 0)
    if v <= 0:
        v = default
    v = max(lo, min(hi, v))
    return max(mult, int(round(v / mult)) * mult)


class UE_IngredientsRefPrep:
    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "image1": ("STRING", {"default": ""}),
            "image2": ("STRING", {"default": ""}),
            "image3": ("STRING", {"default": ""}),
            "image4": ("STRING", {"default": ""}),
            "init_image_url": ("STRING", {"default": ""}),
            "init_image_filename": ("STRING", {"default": ""}),
            "location_picture": ("INT", {"default": 0, "min": -1, "max": MAX_PICS,
                                         "tooltip": "0 = auto (a '(location)' mark, else the first picture whose "
                                                    "description reads like a place), 1-4 = that picture, -1 = none"}),
            "width": ("INT", {"default": 0, "min": 0, "max": 4096}),
            "height": ("INT", {"default": 0, "min": 0, "max": 4096}),
        }
        return {"required": req}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING",
                    "IMAGE", "IMAGE", "IMAGE", "IMAGE",
                    "STRING", "STRING", "STRING", "STRING",
                    "STRING", "STRING", "STRING", "STRING",
                    "STRING", "INT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("location_image", "location_id", "location_desc",
                    "image_1", "image_2", "image_3", "image_4",
                    "id_1", "id_2", "id_3", "id_4",
                    "desc_1", "desc_2", "desc_3", "desc_4",
                    "action", "num_panels", "sheet_width", "sheet_height", "width", "height", "info")
    FUNCTION = "prep"
    CATEGORY = "Ingredients"

    def prep(self, prompt, image1, image2, image3, image4, init_image_url, init_image_filename,
             location_picture, width, height):
        print(f"[IngredientsRefGlue] raw prompt: {prompt!r}")
        refs = [image1, image2, image3, image4]
        if not (refs[0] or "").strip():
            refs[0] = (init_image_url or "").strip() or (init_image_filename or "").strip()
        imgs = {}
        for i, r in enumerate(refs, 1):
            t = _load_image(r)
            if t is not None:
                imgs[i] = t
        if not imgs:
            raise ValueError("No reference picture arrived. Attach at least one with /image1:URL (or a saved "
                             "image name), up to /image4.")
        decls, action, free_ref = parse_prompt(prompt)

        # pictures without a declaration still go on the sheet, just undescribed
        for n in imgs:
            decls.setdefault(n, {"name": "", "desc": "", "role": ""})
        # single picture + free description before "Generated video:" = a ready-made sheet
        if free_ref and len(imgs) == 1:
            only = next(iter(imgs))
            if not decls[only]["desc"]:
                decls[only]["desc"] = free_ref

        # pick the location picture
        loc = None
        lp = int(location_picture or 0)
        if lp > 0 and lp in imgs:
            loc = lp
        elif lp == 0:
            marked = [n for n in sorted(imgs) if decls[n]["role"] in ("location", "setting", "background", "place", "scene")]
            if marked:
                loc = marked[0]
            elif len(imgs) > 1:
                for n in sorted(imgs):
                    if decls[n]["role"] in ("prop", "item", "object", "character", "person"):
                        continue
                    if LOC_WORDS.search(decls[n]["desc"] or ""):
                        loc = n
                        break

        panels = [n for n in sorted(imgs) if n != loc]
        out_imgs, out_ids, out_descs = [None] * MAX_PICS, [""] * MAX_PICS, [""] * MAX_PICS
        for slot, n in enumerate(panels):
            out_imgs[slot] = imgs[n]
            out_ids[slot] = decls[n]["name"]
            out_descs[slot] = decls[n]["desc"]

        action_txt = substitute_handles(action, decls)
        if not action_txt:
            action_txt = "the elements from the reference sheet appear together in one natural, coherent shot with gentle motion"

        W = _snap(width, DEFAULT_W)
        H = _snap(height, DEFAULT_H)
        info = (f"pictures={sorted(imgs)} location={loc} panels={panels} size={W}x{H} "
                f"decls={ {n: (d['name'], d['desc'][:60], d['role']) for n, d in decls.items()} } action={action_txt!r}")
        print(f"[IngredientsRefGlue] {info}")
        return (imgs.get(loc) if loc else None,
                decls[loc]["name"] if loc else "", decls[loc]["desc"] if loc else "",
                *out_imgs, *out_ids, *out_descs,
                action_txt, max(1, len(panels)), W * 2, H * 2, W, H, info)


NODE_CLASS_MAPPINGS = {"UE_IngredientsRefPrep": UE_IngredientsRefPrep}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_IngredientsRefPrep": "Ingredients Ref Prep (UE glue)"}
