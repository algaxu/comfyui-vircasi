// Vircasi · Generate character: shows the chosen hairstyle's front and side card (a grey mannequin head) under the
// hairstyle dropdown, as in the studio's start page. The card URLs come with the node definition
// (INPUT_TYPES hairstyle option "vircasi_cards": dropdown label -> {front, side}); the images load from vircasi.com.
import { app } from "../../scripts/app.js";

const NODE = "VircasiGenerateCharacter";
const HEIGHT = 140;

app.registerExtension({
  name: "vircasi.hairstylePreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const cards = nodeData.input?.required?.hairstyle?.[1]?.vircasi_cards ?? {};

    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      // Shown as "ethnicity"; the input keeps its name "look", so saved workflows still load.
      const look = this.widgets?.find((w) => w.name === "look");
      if (look) look.label = "ethnicity";
      const widget = this.widgets?.find((w) => w.name === "hairstyle");
      if (!widget || typeof this.addDOMWidget !== "function") return r;   // older frontends: dropdown only

      const box = document.createElement("div");
      box.style.cssText = "display:flex;gap:6px;align-items:center;justify-content:center;height:100%;"
        + "font:12px sans-serif;color:#999;overflow:hidden";
      const imgs = ["front", "side"].map((view) => {
        const img = document.createElement("img");
        img.alt = `hairstyle ${view}`;
        img.style.cssText = "height:100%;max-height:" + HEIGHT + "px;aspect-ratio:1;object-fit:contain;"
          + "border-radius:6px;background:#f2f2f2";
        img.onerror = () => { img.style.visibility = "hidden"; };
        img.onload = () => { img.style.visibility = "visible"; };
        box.appendChild(img);
        return img;
      });
      const note = document.createElement("span");
      note.textContent = "Any hairstyle";
      box.appendChild(note);

      const preview = this.addDOMWidget("hairstyle_preview", "vircasi_preview", box, {
        serialize: false, hideOnZoom: false, getMinHeight: () => HEIGHT, getMaxHeight: () => HEIGHT,
      });
      preview.computeSize = (width) => [width, HEIGHT];

      const show = () => {
        const c = cards[widget.value];
        imgs.forEach((img, i) => {
          const url = c?.[i ? "side" : "front"];
          img.style.display = url ? "" : "none";
          if (url && img.src !== url) img.src = url;
        });
        note.style.display = c ? "none" : "";
        app.graph?.setDirtyCanvas?.(true, false);
      };
      const callback = widget.callback;
      widget.callback = function () {
        const out = callback?.apply(this, arguments);
        show();
        return out;
      };
      // A saved workflow sets the value after creation.
      const configure = this.onConfigure;
      this.onConfigure = function () {
        const out = configure?.apply(this, arguments);
        show();
        return out;
      };
      show();
      this.setSize?.([Math.max(this.size[0], 320), this.computeSize()[1]]);
      return r;
    };
  },
});
