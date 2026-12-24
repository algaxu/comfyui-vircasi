# Vircasi nodes for ComfyUI

Tune a character precisely instead of rerolling prompts: start from a face, change it with sliders or in plain words,
and see the 3D head update in seconds (free). Make photos only when the face is right: front, 45° and 90°, and
full-body looks in any role, as ordinary `IMAGE` batches for the rest of your workflow.

| Node | What it does | Price |
|---|---|---|
| Library character | A character from a ready-made adult face (id from `GET /v1/faces`) | free |
| Generate character | A new start face: gender, age, ethnicity, hairstyle (front and side picture of the chosen style), description (about a minute, 3D head included) | $0.10 |
| Sculpt 3D head | Sliders (10 common ones as widgets, any others as JSON), an expression (smile, smirk, raised eyebrow, angry, wink...) with a strength, or the change in words; outputs renders at 0/45/90 | free |
| Face photos | Realistic photos of the sculpted head at front, 45° and 90° | $0.15 |
| Full-body look | A ready-made look id or a role in your words, at 3 angles | $0.15 |

## Install

In ComfyUI-Manager search for **Vircasi** and install, or run `comfy node install vircasi`, or copy this folder
into `ComfyUI/custom_nodes/comfyui-vircasi`. Restart ComfyUI. No extra Python packages are needed.

## Try it without a key

`Library character` and `Sculpt 3D head` work with no account and no key: leave `api_key` empty (a daily trial limit
per network; describing changes in words, new faces, photos and looks need a key). Trial characters are kept for 2 days.

## Your key and credits

1. Sign in at [vircasi.com](https://vircasi.com) and open [API keys](https://vircasi.com/studio/api-keys) to make a key.
2. Top up credits on your [account page](https://vircasi.com/studio/account) (card payment by Stripe).
3. Paste the key into a character node's `api_key` (the other nodes take it from there). ComfyUI saves it in the
   workflow, so clear it before you share one.

The nodes call only `https://vircasi.com/v1` (a fixed address) and download images only from `https://vircasi.com/`;
they read no environment variables and no files outside their own folder.

New accounts get **$3 of free credits** (no card needed). Sculpting and 3D renders are always free; every delivered
image is $0.05 from your credits, and failed images are refunded.

See it in action: https://vircasi.com/comfyui

## A typical graph

Open **Templates** and pick `vircasi_tune_to_photos` (in the Vircasi section) for a ready graph (library face, sculpt with a smile,
face photos, a full-body look).

`Library character` (or `Generate character`) → `Sculpt 3D head` → `Face photos` → `Full-body look`

Connect Sculpt's `renders` into Face photos' optional `sculpted` input (and Face photos into Full-body look) so they
run in that order. Tip: mute Face photos while you tune (Ctrl+M), so only the free 3D head runs; unmute it when the
face is right. ComfyUI only runs a node again when its inputs change, so re-queuing does not pay twice.

Smiles are the 3D smile, the same as the studio's Smile presets (smile, polite, tight-lipped, shy, laugh, big laugh):
a laugh shows teeth on the 3D head, and `expression_strength` scales it (1.0 = the full preset). You can also set the
`smile`, `smile_eyes` and `smile_lines` sliders through `more_sliders_json`.

Fictional adults only; the [content policy](https://vircasi.com/content-policy) applies. API reference:
https://vircasi.com/developers
