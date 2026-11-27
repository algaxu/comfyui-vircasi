"""Vircasi nodes for ComfyUI: tune a character precisely (sliders or words, a live 3D head) and get it as IMAGE batches.

Every node talks to the Vircasi API (https://vircasi.com/developers). Give your key in the node, or set the
VIRCASI_API_KEY environment variable before starting ComfyUI. Sculpting is free; every generated image is $0.05 (a start
face $0.10, face photos or a look $0.15), charged to your Vircasi credits when it is made. ComfyUI only runs a node again when its inputs
change, so re-queuing a workflow does not pay twice for the same images.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import torch
from PIL import Image

# The API address: Vircasi's, unless VIRCASI_API_BASE is set (e.g. a test server); not a node input, so workflows
# stay clean and shareable.
DEFAULT_BASE = os.environ.get("VIRCASI_API_BASE", "https://vircasi.com/v1")
COMMON_SLIDERS = ["face_fullness", "face_vline", "jaw_width", "chin_projection", "cheekbone_projection", "cheekbone_height",
                  "nose_width", "nose_bridge_height", "eye_size", "upper_lip"]
# Expressions for the Sculpt node (0..1 sliders, scaled by expression_strength). "Left"/"right" are the character's own.
EXPRESSIONS = {
    "None": {},
    "Smile (lips closed)": {"expr_happy_closed": 1.0},
    "Wide smile (lips closed)": {"expr_smile_wide_closed": 1.0},
    "Genuine smile (smiling eyes)": {"expr_happy_closed": 1.0, "expr_lower_lid_raise": 0.5},
    "Shy smile": {"expr_happy_closed": 0.6, "expr_lower_lid_raise": 0.4},
    "Smirk (left corner up)": {"expr_smile_left": 1.0},
    "Smirk (right corner up)": {"expr_smile_right": 1.0},
    "Raised left eyebrow": {"expr_brow_raise_left": 1.0},
    "Raised right eyebrow": {"expr_brow_raise_right": 1.0},
    "Surprise": {"expr_surprise": 1.0},
    "Angry": {"expr_brow_furrow": 1.0, "expr_lip_press": 0.6, "expr_snarl": 0.4},
    "Sad": {"expr_brow_inner_raise": 1.0, "expr_mouth_corners_down": 0.8},
    "Worried": {"expr_brow_inner_raise": 1.0, "expr_lip_press": 0.5},
    "Squint": {"expr_squint": 1.0},
    "Disgust": {"expr_disgust": 1.0},
    "Pout (pucker)": {"expr_pucker": 1.0},
    "Wink (left eye)": {"expr_wink_left": 1.0},
    "Wink (right eye)": {"expr_wink_right": 1.0},
    "Happy (mouth open)": {"expr_happy": 1.0},
    "Wide smile (mouth open)": {"expr_smile_wide": 1.0},
    "Mouth to the left": {"expr_mouth_left": 1.0},
    "Mouth to the right": {"expr_mouth_right": 1.0},
}
LOOKS = ["east_asian", "south_asian", "black", "white", "latino", "middle_eastern"]
# Hairstyles and hair colours as dropdowns (from GET /v1/hairstyles, shipped with the nodes: hairstyles.json).
_HS = json.loads(open(os.path.join(os.path.dirname(__file__), "hairstyles.json")).read())
HAIRSTYLES = {f"{h['label']} ({h['gender']})": h["id"] for h in _HS["hairstyles"]}
HAIR_COLORS = {(c["label"] if c["id"] else "Natural"): c["id"] for c in _HS["hair_colors"]}
CATEGORY = "Vircasi"


class VircasiError(RuntimeError):
    pass


def _key(api_key: str) -> str:
    k = (api_key or os.environ.get("VIRCASI_API_KEY", "")).strip()
    if not k:
        raise VircasiError("Vircasi: no API key. Sign up free at https://vircasi.com (new accounts get $3 of credits; "
                           "sculpting is always free), make a key at https://vircasi.com/studio/api-keys, then paste it "
                           "into a character node or start ComfyUI with VIRCASI_API_KEY set.")
    return k


def _req(base: str, key: str, method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(base.rstrip("/") + path, data=data, method=method,
                               headers={"Authorization": f"Bearer {key}", "content-type": "application/json",
                                        "user-agent": "comfyui-vircasi/1.1"})
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read()).get("detail")
        except Exception:
            d = e.reason
        err = d.get("error") if isinstance(d, dict) else None
        if err == "not_enough_credits":
            raise VircasiError(f"Vircasi: out of credits (this needs ${d.get('needed_usd')}, you have "
                               f"${d.get('balance_usd')}). Top up at https://vircasi.com/studio/account. "
                               "Sculpting and 3D renders stay free.")
        if err == "daily_cap_reached":
            raise VircasiError(f"Vircasi: this key's daily spending cap (${d.get('daily_cap_usd')}) is reached. Try again "
                               "tomorrow, or make a key with a higher cap at https://vircasi.com/studio/api-keys")
        if e.code == 401:
            raise VircasiError("Vircasi: the API key was not accepted (revoked or mistyped). Make a new one at "
                               "https://vircasi.com/studio/api-keys")
        msg = d.get("message") or err if isinstance(d, dict) else d
        raise VircasiError(f"Vircasi API {e.code}: {msg}")


def _wait(base: str, key: str, job: dict, timeout: float = 420) -> dict:
    t0 = time.time()
    while job.get("status") == "running":
        if time.time() - t0 > timeout:
            raise VircasiError(f"Vircasi job {job['id']} is taking too long; check it later with its id.")
        time.sleep(3)
        job = _req(base, key, "GET", f"/jobs/{job['id']}")
    if job["status"] != "done":
        raise VircasiError(f"Vircasi: {job.get('error') or 'the job failed'} (not charged)")
    return job["result"]


def _image(url: str) -> torch.Tensor:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"user-agent": "comfyui-vircasi/1.1"}), timeout=60) as r:
        im = Image.open(io.BytesIO(r.read())).convert("RGB")
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)[None]


def _batch(urls: dict, order=("front", "45", "90")) -> torch.Tensor:
    imgs = [_image(urls[a]) for a in order if urls.get(a)]
    if not imgs:
        raise VircasiError("Vircasi: no images came back")
    h, w = imgs[0].shape[1:3]
    return torch.cat([i if i.shape[1:3] == (h, w) else torch.nn.functional.interpolate(
        i.permute(0, 3, 1, 2), size=(h, w), mode="bilinear").permute(0, 2, 3, 1) for i in imgs])


def _conn(character: dict) -> tuple[str, str, str]:
    return character["base"], character["key"], character["id"]


_KEY = ("STRING", {"default": "", "tooltip": "Vircasi API key (vk_live_...); empty = VIRCASI_API_KEY"})


class VircasiLibraryCharacter:
    """A character from a library face (free; its 3D head is ready)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"face_id": ("STRING", {"default": "", "tooltip": "a library face id (GET /v1/faces), e.g. gal_0118b203fb"})},
                "optional": {"api_key": _KEY}}
    RETURN_TYPES = ("VIRCASI_CHARACTER", "IMAGE")
    RETURN_NAMES = ("character", "start_face")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, face_id, api_key=""):
        base_url = DEFAULT_BASE
        key = _key(api_key)
        ch = _req(base_url, key, "POST", "/characters", {"face_id": face_id.strip()})["character"]
        return ({"base": base_url, "key": key, "id": ch["id"]}, _image(ch["start_photos"]["face_front"]))


class VircasiGenerateCharacter:
    """A new start face from your choices ($0.10, about a minute with its 3D head)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gender": (["female", "male"],), "age": ("INT", {"default": 25, "min": 18, "max": 90}),
                             "look": (LOOKS,), "hairstyle": (["Any"] + list(HAIRSTYLES), {"tooltip": "the hairstyle of the start face"}),
                             "hair_color": (list(HAIR_COLORS), {"tooltip": "the hair colour of the start face"}),
                             "description": ("STRING", {"default": "", "multiline": True})},
                "optional": {"api_key": _KEY}}
    RETURN_TYPES = ("VIRCASI_CHARACTER", "IMAGE")
    RETURN_NAMES = ("character", "start_face")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, gender, age, look, hairstyle, hair_color, description, api_key=""):
        base_url = DEFAULT_BASE
        key = _key(api_key)
        hs = HAIRSTYLES.get(hairstyle, hairstyle if hairstyle not in ("Any", "") else None)
        hc = HAIR_COLORS.get(hair_color)
        gen = {"gender": gender, "age": age, "look": look, "description": description,
               **({"hairstyle": hs} if hs else {}), **({"hair_color": hc} if hc else {})}
        res = _wait(base_url, key, _req(base_url, key, "POST", "/characters", {"generate": gen})["job"])
        ch = res["character"]
        return ({"base": base_url, "key": key, "id": ch["id"]}, _image(ch["start_photos"]["face_front"]))


class VircasiSculpt:
    """Shape the 3D head (free): the common sliders here, an expression, any others as JSON, or the change in words.
    Returns renders. Open-mouth expressions show no teeth on the 3D head."""
    @classmethod
    def INPUT_TYPES(cls):
        sliders = {n: ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}) for n in COMMON_SLIDERS}
        return {"required": {"character": ("VIRCASI_CHARACTER",), **sliders},
                "optional": {"more_sliders_json": ("STRING", {"default": "{}", "multiline": True, "tooltip": "other sliders, e.g. {\"brow_height\": 0.5}"}),
                             "expression": (list(EXPRESSIONS), {"default": "None", "tooltip": "a facial expression on the 3D head"}),
                             "expression_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0.3 slight, 0.6 clear, 1.0 strong"}),
                             "text": ("STRING", {"default": "", "multiline": True, "tooltip": "or describe the change in words, e.g. 'a soft smile and fuller lips'"}),
                             "angles": (["front, 45, 90", "front, 45", "front"],)}}
    RETURN_TYPES = ("VIRCASI_CHARACTER", "IMAGE", "STRING")
    RETURN_NAMES = ("character", "renders", "sliders")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, character, more_sliders_json="{}", text="", angles="front, 45, 90", expression="None",
            expression_strength=0.6, **values):
        base, key, cid = _conn(character)
        sliders = {n: float(values[n]) for n in COMMON_SLIDERS if n in values}
        sliders.update({k: round(v * float(expression_strength), 3) for k, v in EXPRESSIONS.get(expression, {}).items()})
        try:
            sliders.update({k: float(v) for k, v in json.loads(more_sliders_json or "{}").items()})
        except (ValueError, AttributeError):
            raise VircasiError("Vircasi: more_sliders_json must be a JSON object of slider: number")
        body = {"sliders": sliders, "mode": "replace", "angles": [a.strip() for a in angles.split(",")]}
        if text.strip():
            body = {"text": text.strip(), "angles": body["angles"]}
            _req(base, key, "POST", f"/characters/{cid}/sculpt", {"sliders": sliders, "mode": "replace", "angles": ["front"]})
        r = _req(base, key, "POST", f"/characters/{cid}/sculpt", body)
        return (character, _batch(r["renders"]), json.dumps(r["sliders"]))


class VircasiFacePhotos:
    """Realistic photos of the sculpted head at front, 45 and 90 degrees ($0.15)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"character": ("VIRCASI_CHARACTER",), "glasses": (["none", "thin_metal", "black_rect", "round"],)},
                "optional": {"sculpted": ("IMAGE", {"tooltip": "connect Sculpt's renders so this runs after it"})}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("photos", "front", "45", "90")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, character, glasses, sculpted=None):
        base, key, cid = _conn(character)
        res = _wait(base, key, _req(base, key, "POST", f"/characters/{cid}/photos", {"glasses": glasses})["job"])
        b = _batch(res["photos"])
        return (b, b[0:1], b[1:2] if len(b) > 1 else b[0:1], b[2:3] if len(b) > 2 else b[0:1])


class VircasiLook:
    """The character in a full-body look at 3 angles ($0.15): a ready-made look id or a role in your words."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"character": ("VIRCASI_CHARACTER",),
                             "body_type": ("STRING", {"default": "average", "tooltip": "GET /v1/body-types, e.g. slim, average, lean_athletic"}),
                             "role": ("STRING", {"default": "a 1980s Hong Kong detective", "multiline": True}),
                             "look_id": ("STRING", {"default": "", "tooltip": "a ready-made look (GET /v1/looks); used instead of role"})},
                "optional": {"face_photos": ("IMAGE", {"tooltip": "connect Face Photos so this runs after it"})}}
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("look", "title")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, character, body_type, role, look_id, face_photos=None):
        base, key, cid = _conn(character)
        body = {"body_type": body_type.strip(), **({"look_id": look_id.strip()} if look_id.strip() else {"role": role.strip()})}
        res = _wait(base, key, _req(base, key, "POST", f"/characters/{cid}/looks", body)["job"])
        return (_batch(res["look"]["photos"]), res["look"].get("title") or "")


NODE_CLASS_MAPPINGS = {
    "VircasiLibraryCharacter": VircasiLibraryCharacter,
    "VircasiGenerateCharacter": VircasiGenerateCharacter,
    "VircasiSculpt": VircasiSculpt,
    "VircasiFacePhotos": VircasiFacePhotos,
    "VircasiLook": VircasiLook,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VircasiLibraryCharacter": "Vircasi · Library character",
    "VircasiGenerateCharacter": "Vircasi · Generate character",
    "VircasiSculpt": "Vircasi · Sculpt 3D head",
    "VircasiFacePhotos": "Vircasi · Face photos 0/45/90",
    "VircasiLook": "Vircasi · Full-body look",
}
