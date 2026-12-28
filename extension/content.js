(() => {
  const MIN_DIM = 240;
  const LOOKAHEAD_PX = 3200;
  const INFLIGHT = new WeakMap();
  const BLOB_CACHE = new Map();
  let active = false;

  function isCandidate(img) {
    const w = img.naturalWidth || img.clientWidth || img.width || 0;
    const h = img.naturalHeight || img.clientHeight || img.height || 0;
    if (w === 0 && h === 0) return true; // not yet laid out; evaluate on load
    return Math.max(w, h) >= MIN_DIM && Math.min(w, h) >= 140;
  }

  function revealClean(img) {
    img.dataset.nm = "done";
  }

  function skipSmall(img) {
    img.dataset.nm = "skip";
  }

  function b64ToBlobUrl(b64, mime) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], { type: mime || "image/jpeg" }));
  }

  async function blobUrlToB64(url) {
    const res = await fetch(url);
    const buf = await res.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  async function scanImage(img) {
    if (!active) {
      revealClean(img);
      return;
    }
    const src = img.currentSrc || img.src;
    if (!src || src.startsWith("data:") || img.dataset.nmAppliedSrc === src) {
      revealClean(img);
      return;
    }
    if (img.complete && !isCandidate(img)) {
      skipSmall(img);
      return;
    }
    if (BLOB_CACHE.has(src)) {
      const cached = BLOB_CACHE.get(src);
      if (cached !== "clean") {
        img.dataset.nmOrigSrc = src;
        img.dataset.nmAppliedSrc = cached;
        img.src = cached;
      }
      revealClean(img);
      return;
    }
    if (INFLIGHT.get(img) === src) return;
    INFLIGHT.set(img, src);

    try {
      let resp;
      if (src.startsWith("file://")) {
        resp = await chrome.runtime.sendMessage({ type: "SCAN_FILE", url: src });
      } else if (src.startsWith("blob:")) {
        const b64 = await blobUrlToB64(src);
        resp = await chrome.runtime.sendMessage({ type: "SCAN_BYTES", b64 });
      } else if (src.startsWith("http://") || src.startsWith("https://")) {
        resp = await chrome.runtime.sendMessage({ type: "SCAN_URL", url: src });
      } else {
        revealClean(img);
        return;
      }

      if (!resp || resp.status === "offline" || resp.status === "disabled") {
        revealClean(img);
        return;
      }
      if (resp.status === "blurred" && resp.b64) {
        const blobUrl = b64ToBlobUrl(resp.b64, resp.mime);
        BLOB_CACHE.set(src, blobUrl);
        if ((img.currentSrc || img.src) === src) {
          img.dataset.nmOrigSrc = src;
          img.dataset.nmAppliedSrc = blobUrl;
          img.src = blobUrl;
        }
        revealClean(img);
      } else {
        BLOB_CACHE.set(src, "clean");
        revealClean(img);
      }
    } catch {
      revealClean(img);
    }
  }

  // Lookahead IntersectionObserver: pre-scans pages ~3200px ahead of scroll for <1ms reveal.
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          io.unobserve(e.target);
          scanImage(e.target);
        }
      }
    },
    { rootMargin: `${LOOKAHEAD_PX}px 0px ${LOOKAHEAD_PX}px 0px` }
  );

  function watchImg(img) {
    if (!active) return;
    if (img.dataset.nm === "done" && img.dataset.nmAppliedSrc === (img.currentSrc || img.src)) return;
    if (img.complete && img.naturalWidth > 0 && !isCandidate(img)) {
      skipSmall(img);
      return;
    }
    img.addEventListener(
      "load",
      () => {
        if (img.dataset.nmAppliedSrc === (img.currentSrc || img.src)) return;
        if (!isCandidate(img)) {
          skipSmall(img);
        } else {
          io.observe(img);
        }
      },
      { passive: true }
    );
    io.observe(img);
  }

  function scanTree(root) {
    if (!root) return;
    if (root.tagName === "IMG") {
      watchImg(root);
      return;
    }
    if (root.querySelectorAll) {
      root.querySelectorAll("img").forEach(watchImg);
    }
  }

  const mo = new MutationObserver((mutations) => {
    if (!active) return;
    for (const m of mutations) {
      if (m.type === "attributes" && m.target.tagName === "IMG" && m.attributeName === "src") {
        const img = m.target;
        if (img.dataset.nmAppliedSrc !== img.src) {
          delete img.dataset.nm;
          watchImg(img);
        }
      } else {
        for (const node of m.addedNodes) {
          if (node.nodeType === 1) scanTree(node);
        }
      }
    }
  });

  async function boot() {
    const state = await chrome.runtime.sendMessage({ type: "GET_STATE" }).catch(() => null);
    if (!state || !state.enabled || !state.health || !state.health.ok) {
      active = false;
      document.documentElement.removeAttribute("data-nm-active");
      return;
    }
    active = true;
    document.documentElement.setAttribute("data-nm-active", "1");
    mo.observe(document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src"],
    });
    if (document.body) scanTree(document.body);
    document.addEventListener("DOMContentLoaded", () => scanTree(document.body), { once: true });
  }

  // Immediately shield until boot() confirms daemon status (<5ms)
  document.documentElement.setAttribute("data-nm-active", "1");
  boot();
})();
