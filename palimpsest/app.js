/* SPDX-License-Identifier: AGPL-3.0-only */
// What every page of the server shares: the header with the navigation, expert mode, the theme,
// and small helpers (esc, say, post). Loaded in each page's <head>, so expert mode and the theme
// are set before the page is drawn; the header is put in once the page is read.
//
// Expert mode, off by default and remembered in this browser, shows what is for finding faults
// and fine tuning (elements with the class "expert"): the journal, the seed's fonts, rhythm,
// learning and history, the experimental and developer settings.
(() => {
  const PAGES = [["/", "Play"], ["/seed", "Seed"], ["/settings", "Settings"], ["/help", "Help"], ["/journal", "Journal", true]];
  const THEMES = ["system", "light", "dark"];
  const root = document.documentElement;
  const read = (k, fallback) => { try { return localStorage.getItem(k) ?? fallback; } catch (e) { return fallback; } };
  const keep = (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} };

  function theme(t) {
    if (t === "system") root.removeAttribute("data-theme"); else root.dataset.theme = t;
    keep("palimpsest-theme", t);
    const b = document.getElementById("app-theme");
    if (b) b.textContent = t === "system" ? "theme: auto" : `theme: ${t}`;
  }

  function expert(on) {
    root.dataset.expert = on ? "on" : "off";
    keep("palimpsest-expert", on ? "on" : "off");
    const b = document.getElementById("app-expert");
    if (b) {
      b.textContent = `Expert mode: ${on ? "ON" : "OFF"}`;
      b.classList.toggle("expert-on", on);
      b.setAttribute("aria-pressed", on);
    }
    window.dispatchEvent(new CustomEvent("expert", {detail: on}));
  }

  const asked = new URLSearchParams(location.search).get("theme");
  const t = THEMES.includes(asked) ? asked : read("palimpsest-theme", "system");
  theme(THEMES.includes(t) ? t : "system");
  root.dataset.expert = read("palimpsest-expert", "off") === "on" ? "on" : "off";

  window.App = {
    expert: () => root.dataset.expert === "on",
    setExpert: expert,
  };
  window.esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  window.say = (text, error) => {
    let el = document.getElementById("toast");
    if (!el) { el = document.createElement("div"); el.id = "toast"; document.body.append(el); }
    el.textContent = text;
    el.className = error ? "err" : "";
    el.hidden = false;
    clearTimeout(say.t);
    say.t = setTimeout(() => el.hidden = true, 3000);
  };
  window.post = async (url, body) => {
    const res = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    return res.json();
  };

  document.addEventListener("DOMContentLoaded", () => {
    const here = "/" + location.pathname.split("/")[1];
    const header = document.createElement("header");
    header.className = "app";
    header.innerHTML = `<a class="brand" href="/">Palimpsest</a>
      <nav>${PAGES.map(([href, name, ex]) => `<a href="${href}" class="${href === here ? "on" : ""} ${ex ? "expert" : ""}">${name}</a>`).join("")}</nav>
      <button id="app-expert" title="Shows the journal, the seed's fine tuning and the experimental and developer settings">Expert mode</button>
      <button id="app-theme" title="Light, dark or as the system">theme</button>`;
    document.body.prepend(header);
    document.getElementById("app-expert").onclick = () => expert(!App.expert());
    document.getElementById("app-theme").onclick = () => {
      const now = root.dataset.theme || "system";
      theme(THEMES[(THEMES.indexOf(now) + 1) % THEMES.length]);
    };
    theme(root.dataset.theme || "system");
    expert(App.expert());
  });
})();
