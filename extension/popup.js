async function refresh() {
  const statusEl = document.getElementById("status");
  const statsEl = document.getElementById("stats");
  const btn = document.getElementById("toggle");

  const { enabled, health } = await chrome.runtime.sendMessage({ type: "GET_STATE" });
  btn.textContent = enabled ? "Protection ON (click to pause)" : "Protection PAUSED (click to enable)";
  btn.className = enabled ? "btn-on" : "btn-off";
  btn.onclick = async () => {
    await chrome.runtime.sendMessage({ type: "SET_ENABLED", enabled: !enabled });
    refresh();
  };

  if (health && health.ok) {
    statusEl.textContent = "Blood Live";
    statusEl.className = "pill ok";
    statsEl.textContent = `Scanned: ${health.requests} | Blurred: ${health.blurred} | Clean: ${health.clean} | Cache hits: ${health.cache_hits}`;
  } else {
    statusEl.textContent = "Daemon Off";
    statusEl.className = "pill off";
    statsEl.textContent = "Run ./noramlmanga serve to start live blurring.";
  }
}

refresh();
