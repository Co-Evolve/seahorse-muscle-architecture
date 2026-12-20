// Pop-out 3D view (popout.html): the 3D view of the playground in its own browser window, so it
// can go on a second monitor. The main window keeps owning the simulation; this window only draws
// it. On load it registers with the main window (window.opener.__tendonDesigner.popout), which then
// pushes simulations, the tendon highlight and view options into this window's Viewer3D.
// Closing this window, or "Back to the main window", docks the 3D view again.

import { h, icon, segmented } from "./ui.js";

const $ = (id) => document.getElementById(id);

function message(text) {
  $("popout-msg").append(h("div", { class: "banner banner-warning", role: "status" }, h("div", { class: "banner-text" }, h("strong", {}, text))));
}

async function main() {
  let host = null;
  try { host = window.opener?.__tendonDesigner?.popout || null; } catch { host = null; } // cross-origin opener
  if (!host) {
    message("This window shows the 3D view of the Seahorse muscle playground. Open it with the “Open in a new window” button over the 3D view.");
    return;
  }
  let Viewer3D;
  try { ({ Viewer3D } = await import("./render3d.js")); } catch (e) {
    message(`The 3D view could not load here (${e.message}). Close this window to use the 3D view in the main window.`);
    return;
  }
  const viewer = new Viewer3D($("viewer3d"), host.viewerOptions());

  const cam = segmented([{ value: "side", label: "Side" }, { value: "front", label: "Front" }, { value: "top", label: "Top" }], null,
    (v) => { try { viewer.fitCamera(v); } catch (e) { console.error(e); } cam.setValue(null); }, { label: "Camera", small: true });
  cam.classList.add("cam-switch");
  const back = h("button", { class: "btn btn-small cam-switch popout-back", onClick: () => window.close() }, icon("close", 14), "Back to the main window");
  $("viewport-status").append(cam, back);

  host.attach({ window, viewer, setTheme: (t) => { if (t === "light" || t === "dark") document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme; } });
  window.addEventListener("pagehide", () => { try { host.detach(window); } catch { /* main window already gone */ } });

  const frame = () => {
    try {
      if (window.opener?.closed !== false) { window.close(); return; }
      host.drive(); // keeps the simulation running while the main window is minimised or in a background tab
      viewer.update();
    } catch (e) { console.error(e); }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch((e) => { console.error(e); message(`Something went wrong: ${e.message}`); });
