const DAEMON_URL = "http://127.0.0.1:7788";

async function getEnabled() {
  const { enabled } = await chrome.storage.local.get({ enabled: true });
  return Boolean(enabled);
}

async function checkHealth() {
  try {
    const res = await fetch(`${DAEMON_URL}/health`, { cache: "no-store" });
    if (!res.ok) return { ok: false };
    return await res.json();
  } catch {
    return { ok: false };
  }
}

function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToUint8Array(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function parseDaemonResponse(res) {
  const ms = Number(res.headers.get("X-Manga-Total-Ms") || "0");
  const cache = res.headers.get("X-Manga-Cache") || "miss";
  if (res.status === 204) {
    return { status: "clean", ms, cache };
  }
  if (res.status === 200) {
    const buf = await res.arrayBuffer();
    const regions = Number(res.headers.get("X-Manga-Regions") || "0");
    return {
      status: "blurred",
      mime: res.headers.get("Content-Type") || "image/jpeg",
      b64: arrayBufferToBase64(buf),
      regions,
      ms,
      cache,
    };
  }
  return { status: "error", code: res.status };
}

async function scanFileUrl(fileUrl) {
  const res = await fetch(`${DAEMON_URL}/blur-file`, {
    method: "POST",
    headers: { "Content-Type": "text/plain" },
    body: fileUrl,
  });
  return parseDaemonResponse(res);
}

async function scanRemoteUrl(url) {
  const imgRes = await fetch(url, { credentials: "include" });
  if (!imgRes.ok) return { status: "error", code: imgRes.status };
  const buf = await imgRes.arrayBuffer();
  const res = await fetch(`${DAEMON_URL}/blur`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: buf,
  });
  return parseDaemonResponse(res);
}

async function scanRawBytes(b64) {
  const bytes = base64ToUint8Array(b64);
  const res = await fetch(`${DAEMON_URL}/blur`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: bytes,
  });
  return parseDaemonResponse(res);
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === "GET_STATE") {
        const [enabled, health] = await Promise.all([getEnabled(), checkHealth()]);
        sendResponse({ enabled, health });
        return;
      }
      if (msg.type === "SET_ENABLED") {
        await chrome.storage.local.set({ enabled: Boolean(msg.enabled) });
        sendResponse({ ok: true });
        return;
      }
      if (!(await getEnabled())) {
        sendResponse({ status: "disabled" });
        return;
      }
      if (msg.type === "SCAN_FILE") {
        sendResponse(await scanFileUrl(msg.url));
      } else if (msg.type === "SCAN_URL") {
        sendResponse(await scanRemoteUrl(msg.url));
      } else if (msg.type === "SCAN_BYTES") {
        sendResponse(await scanRawBytes(msg.b64));
      } else {
        sendResponse({ status: "error", detail: "unknown message" });
      }
    } catch (err) {
      sendResponse({ status: "offline", detail: String(err) });
    }
  })();
  return true;
});
