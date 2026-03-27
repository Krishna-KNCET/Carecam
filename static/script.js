const totalDetectionsEl = document.getElementById("total-detections");
const abnormalEventsEl = document.getElementById("abnormal-events");
const alertsSentEl = document.getElementById("alerts-sent");
const modeBadgeEl = document.getElementById("mode-badge");
const alertBoxEl = document.getElementById("alert-box");
const toastEl = document.getElementById("toast");

const modeButtons = document.querySelectorAll(".mode-btn");

let lastAlertIdSeen = 0;
let currentMode = "combined";

function showToast(message) {
  toastEl.textContent = message;
  toastEl.classList.add("show");
  setTimeout(() => {
    toastEl.classList.remove("show");
  }, 4000);
}

function updateModeUI(mode) {
  currentMode = mode;
  modeBadgeEl.textContent = mode.toUpperCase();
  
  modeButtons.forEach((btn) => {
    if (btn.dataset.mode === mode) {
      btn.classList.add("active");
    } else {
      btn.classList.remove("active");
    }
  });
}

function displayAlert(message, timestamp) {
  alertBoxEl.classList.add("active");
  alertBoxEl.innerHTML = `
    <div class="alert-box__content">
      <div class="alert-icon">🚨</div>
      <div class="alert-text">
        <div class="alert-message">${message}</div>
        <div class="alert-time">${new Date(timestamp).toLocaleString()}</div>
      </div>
    </div>
  `;
  showToast(message);
}

async function setMode(mode) {
  try {
    const res = await fetch(`/set_mode/${mode}`, { method: "POST" });
    if (!res.ok) return;

    const data = await res.json();
    updateModeUI(data.mode);
    console.log(`[MODE] Switched to ${data.mode}`);
  } catch (err) {
    showToast("Failed to switch mode");
    console.error(err);
  }
}

async function fetchStats() {
  try {
    const res = await fetch("/stats", { cache: "no-store" });
    if (!res.ok) return;

    const data = await res.json();
    totalDetectionsEl.textContent = data.total_detections ?? 0;
    abnormalEventsEl.textContent = data.abnormal_events ?? 0;
    alertsSentEl.textContent = data.alerts_sent ?? 0;
  } catch (_err) {
    // Silently continue polling
  }
}

async function fetchState() {
  try {
    const res = await fetch("/state", { cache: "no-store" });
    if (!res.ok) return;

    const data = await res.json();

    // Update mode display
    updateModeUI(data.mode);

    // Check for new alerts
    const latestId = data.latest_alert_id ?? 0;
    const latestMsg = data.latest_alert_message || "";
    const latestTime = data.latest_alert_time || "";

    if (latestId > lastAlertIdSeen && latestMsg) {
      lastAlertIdSeen = latestId;
      displayAlert(latestMsg, latestTime);

      // Browser notification
      if ("Notification" in window) {
        if (Notification.permission === "granted") {
          new Notification("CareCam AI Alert", {
            body: latestMsg,
            icon: "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><circle cx='50' cy='50' r='45' fill='%23ff3333'/><text x='50' y='60' font-size='50' fill='white' text-anchor='middle'>!</text></svg>"
          });
        } else if (Notification.permission === "default") {
          Notification.requestPermission().then((permission) => {
            if (permission === "granted") {
              new Notification("CareCam AI Alert", { body: latestMsg });
            }
          });
        }
      }
    }
  } catch (_err) {
    // Silently continue polling
  }
}

// Event listeners for mode buttons
modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    setMode(btn.dataset.mode);
  });
});

// Initialize
fetchStats();
fetchState();
setInterval(fetchStats, 2000);
setInterval(fetchState, 2000);

// Request notification permission on load
if ("Notification" in window && Notification.permission === "default") {
  Notification.requestPermission();
}
