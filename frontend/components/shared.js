const API = "http://localhost:8000";

const getToken = ()  => localStorage.getItem("token");
const getRole  = ()  => localStorage.getItem("role");
const getUser  = ()  => JSON.parse(localStorage.getItem("user") || "{}");
const saveAuth = (d) => {
  localStorage.setItem("token", d.token);
  localStorage.setItem("role",  d.role);
  localStorage.setItem("user",  JSON.stringify({id:d.id, name:d.name, role:d.role}));
};
const logout = () => {
  localStorage.clear();
  window.location.href = "../pages/login.html";
};

function requireAuth(expectedRole) {
  const token = getToken(), role = getRole();
  if (!token) { window.location.href = "login.html"; return false; }
  if (expectedRole && role !== expectedRole) {
    window.location.href = role === "doctor"
      ? "doctor-dashboard.html" : "patient-dashboard.html";
    return false;
  }
  return true;
}

async function api(method, path, body = null) {
  const opts = {
    method,
    headers: {
      "Content-Type": "application/json",
      ...(getToken() ? { "Authorization": "Bearer " + getToken() } : {})
    }
  };
  if (body) opts.body = JSON.stringify(body);
  const res  = await fetch(API + path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

function toast(msg, type = "info") {
  let el = document.getElementById("toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "toast";
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.style.background = type === "error" ? "#dc2626"
                       : type === "success" ? "#16a34a" : "#1e293b";
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => el.style.display = "none", 3000);
}

function levelColor(level) {
  return { LOW:"#16a34a", MODERATE:"#d97706", ELEVATED:"#f97316", HIGH:"#dc2626" }[level] || "#64748b";
}

function patientNav(active) {
  const user  = getUser();
  const links = [
    ["patient-dashboard.html", "Dashboard"],
    ["reminders.html",         "Reminders"],
    ["games.html",             "Brain Games"],
    ["emergency.html",         "Emergency"],
    ["chatbot.html",           "Assistant"],
    ["ml-model.html",          "ML Model"],
  ];
  return `<nav>
    <span class="brand">MindCare</span>
    <div class="nav-links">
      ${links.map(([p,l]) => `<a href="${p}" class="${active===p?'active':''}">${l}</a>`).join("")}
      <span style="color:var(--muted);font-size:.85rem">${user.name || ""}</span>
      <button onclick="logout()">Logout</button>
    </div>
  </nav>`;
}

function doctorNav(active) {
  const user  = getUser();
  const links = [
    ["doctor-dashboard.html", "Patients"],
    ["doctor-profile.html",   "My Code"],
    ["ml-model.html",         "ML Model"],
  ];
  return `<nav>
    <span class="brand">MindCare</span>
    <div class="nav-links">
      ${links.map(([p,l]) => `<a href="${p}" class="${active===p?'active':''}">${l}</a>`).join("")}
      <span style="color:var(--muted);font-size:.85rem">Dr. ${user.name || ""}</span>
      <button onclick="logout()">Logout</button>
    </div>
  </nav>`;
}



class FeatureTracker {
  constructor() {
    this.keyCount = 0; this.startTime = null; this.idleSeconds = 0;
    this.lastActivity = Date.now(); this.navHistory = [];
    this.tasksDone = 0; this.tasksAbandoned = 0; this.activeTasks = {};
    this._bind();
    setInterval(() => {
      if (Date.now() - this.lastActivity > 5000) this.idleSeconds++;
    }, 1000);
  }
  _bind() {
    document.addEventListener("keydown", e => {
      this.lastActivity = Date.now();
      if (!this.startTime) this.startTime = Date.now();
      if (e.key.length === 1) this.keyCount++;
    });
    ["mousemove","click","touchstart"].forEach(ev =>
      document.addEventListener(ev, () => this.lastActivity = Date.now()));
  }
  logNav(page)          { this.navHistory.push({ page, ts: Date.now() }); }
  taskStart(id)         { this.activeTasks[id] = { ts: Date.now() }; }
  taskEnd(id, done=true){ if (this.activeTasks[id]) {
    done ? this.tasksDone++ : this.tasksAbandoned++;
    delete this.activeTasks[id]; } }
  collect(sessionStart) {
    const elapsed = (Date.now() - sessionStart) / 1000;
    const typingSpeed = this.startTime
      ? this.keyCount / ((Date.now() - this.startTime) / 1000) : null;
    const total  = this.tasksDone + this.tasksAbandoned;
    const win5   = Date.now() - 5 * 60 * 1000;
    const recent = this.navHistory.filter(n => n.ts > win5);
    const counts = {};
    recent.forEach(n => counts[n.page] = (counts[n.page] || 0) + 1);
    const repNav = Object.values(counts).filter(c => c > 1).reduce((s,c) => s+(c-1), 0);
    return {
      avg_typing_speed:         typingSpeed,
      idle_ratio:               elapsed > 0 ? Math.min(this.idleSeconds / elapsed, 0.95) : null,
      task_switch_rate:         this.navHistory.length,
      task_abandonment_rate:    total > 0 ? this.tasksAbandoned / total : null,
      repetitive_nav_count:     repNav,
      response_latency_ms:      null,
      mouse_touch_speed:        null,
      session_time_consistency: this._timeConsistency(),
      path_complexity_ratio:    null,
      longitudinal_drift_z:     null
    };
  }
  _timeConsistency() {
    const key  = "session_hours";
    const hist = JSON.parse(localStorage.getItem(key) || "[]");
    const hour = new Date().getHours() + new Date().getMinutes() / 60;
    hist.push(hour);
    if (hist.length > 30) hist.shift();
    localStorage.setItem(key, JSON.stringify(hist));
    if (hist.length < 3) return null;
    const mean = hist.reduce((a,b) => a+b) / hist.length;
    return Math.sqrt(hist.reduce((s,h) => s + (h-mean)**2, 0) / hist.length);
  }
}
window.tracker      = new FeatureTracker();
window._sessionStart = Date.now();