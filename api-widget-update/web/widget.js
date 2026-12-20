/*
 * Ghaf Grove clinic assistant: embeddable chat widget.
 *
 * Add to any website with one line:
 *   <script src="https://YOUR-API-ADDRESS/widget.js" defer></script>
 *
 * Optional attributes on the script tag:
 *   data-api="https://..."   API address (defaults to where widget.js is served from)
 *   data-open="true"         open the chat automatically
 *
 * Everything lives inside a Shadow DOM, so the host website's CSS can't break
 * the widget and the widget's CSS can't affect the host website.
 */
(function () {
  "use strict";
  if (window.__ghafGroveWidget) return; // never load twice
  window.__ghafGroveWidget = true;

  var script = document.currentScript;
  var API = ((script && script.dataset.api) || (script ? new URL(script.src).origin : "")).replace(/\/$/, "");
  var AUTO_OPEN = script && script.dataset.open === "true";
  var STORE_KEY = "ghafgrove-chat";

  // ---- Remember the conversation while the tab is open (if storage works) ----
  var state = { conversationId: null, history: [], pending: null };
  try {
    var saved = JSON.parse(sessionStorage.getItem(STORE_KEY) || "null");
    if (saved) state = saved;
  } catch (e) { /* storage blocked: keep in memory only */ }
  function save() {
    try { sessionStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (e) {}
  }

  // ---- Styles ----
  var css = `
    :host { all: initial; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", Tahoma, Arial, sans-serif; }
    .launcher { position: fixed; bottom: 20px; right: 20px; width: 58px; height: 58px; border-radius: 50%;
      background: #0F6E56; color: #fff; border: none; cursor: pointer; box-shadow: 0 4px 14px rgba(0,0,0,.2);
      display: flex; align-items: center; justify-content: center; z-index: 2147483000; }
    .launcher:hover { background: #085041; }
    .launcher svg { width: 28px; height: 28px; }
    .panel { position: fixed; bottom: 90px; right: 20px; width: 370px; height: 560px; max-height: calc(100vh - 110px);
      background: #fff; border-radius: 14px; box-shadow: 0 8px 30px rgba(0,0,0,.18); display: none;
      flex-direction: column; overflow: hidden; z-index: 2147483000; color: #1f2933; }
    .panel.open { display: flex; }
    @media (max-width: 480px) { .panel { right: 8px; left: 8px; width: auto; bottom: 84px; height: calc(100vh - 100px); } }
    .header { background: #0F6E56; color: #fff; padding: 14px 16px; display: flex; align-items: center; gap: 10px; }
    .header .title { font-size: 15px; font-weight: 600; }
    .header .sub { font-size: 12px; opacity: .85; }
    .header .close { margin-left: auto; background: none; border: none; color: #fff; font-size: 22px; cursor: pointer; line-height: 1; }
    .messages { flex: 1; overflow-y: auto; padding: 14px; background: #f6f8f7; display: flex; flex-direction: column; gap: 10px; }
    .msg { max-width: 85%; padding: 9px 12px; border-radius: 12px; font-size: 14px; line-height: 1.5; word-wrap: break-word; }
    .msg.bot { background: #fff; border: 1px solid #e3e8e6; align-self: flex-start; }
    .msg.user { background: #0F6E56; color: #fff; align-self: flex-end; }
    .msg.emergency { border: 2px solid #A32D2D; background: #FCEBEB; color: #501313; }
    .call998 { display: inline-block; margin-top: 8px; background: #A32D2D; color: #fff; padding: 6px 12px;
      border-radius: 8px; text-decoration: none; font-weight: 600; }
    .booking { background: #fff; border: 1px solid #9FE1CB; border-radius: 12px; padding: 12px; font-size: 13px; align-self: stretch; }
    .booking .row { display: flex; gap: 6px; margin: 2px 0; }
    .booking .label { color: #5f6b66; min-width: 70px; }
    .booking .actions { display: flex; gap: 8px; margin-top: 10px; }
    .booking button { flex: 1; padding: 8px; border-radius: 8px; border: none; cursor: pointer; font-size: 13px; font-weight: 600; }
    .booking .yes { background: #0F6E56; color: #fff; }
    .booking .no { background: #eef1f0; color: #1f2933; }
    .typing { align-self: flex-start; background: #fff; border: 1px solid #e3e8e6; border-radius: 12px; padding: 10px 14px; }
    .typing span { display: inline-block; width: 6px; height: 6px; margin: 0 2px; background: #9aa5a1; border-radius: 50%;
      animation: blink 1.2s infinite; }
    .typing span:nth-child(2) { animation-delay: .2s; } .typing span:nth-child(3) { animation-delay: .4s; }
    @keyframes blink { 0%, 80%, 100% { opacity: .3; } 40% { opacity: 1; } }
    .composer { display: flex; gap: 8px; padding: 10px; border-top: 1px solid #e3e8e6; background: #fff; }
    .composer textarea { flex: 1; resize: none; border: 1px solid #cfd8d4; border-radius: 10px; padding: 9px 10px;
      font-size: 14px; height: 42px; max-height: 100px; outline: none; }
    .composer textarea:focus { border-color: #0F6E56; }
    .composer button { background: #0F6E56; color: #fff; border: none; border-radius: 10px; padding: 0 14px; cursor: pointer; font-weight: 600; }
    .composer button:disabled, .composer textarea:disabled { opacity: .5; cursor: not-allowed; }
    .footer { font-size: 11px; color: #7b8783; text-align: center; padding: 0 0 8px; background: #fff; }
  `;

  // ---- Build the DOM inside a shadow root ----
  var host = document.createElement("div");
  host.id = "ghafgrove-chat-widget";
  document.body.appendChild(host);
  var root = host.attachShadow({ mode: "open" });
  root.innerHTML =
    "<style>" + css + "</style>" +
    '<button class="launcher" aria-label="Open chat / فتح المحادثة">' +
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg></button>' +
    '<div class="panel" role="dialog" aria-label="Clinic assistant">' +
    '  <div class="header"><div><div class="title">Ghaf Grove assistant</div>' +
    '  <div class="sub">English · العربية</div></div>' +
    '  <button class="close" aria-label="Close">×</button></div>' +
    '  <div class="messages" aria-live="polite"></div>' +
    '  <div class="composer"><textarea dir="auto" placeholder="Type your question… / اكتب سؤالك…" aria-label="Message"></textarea>' +
    '  <button class="send">Send</button></div>' +
    '  <div class="footer">Demo assistant · fictional clinic · Emergencies: call 998</div>' +
    "</div>";

  var launcher = root.querySelector(".launcher");
  var panel = root.querySelector(".panel");
  var messages = root.querySelector(".messages");
  var input = root.querySelector("textarea");
  var sendBtn = root.querySelector(".send");

  // ---- Safe rendering: escape HTML, then allow **bold**, bullets and line breaks ----
  function render(text) {
    var esc = String(text)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    // Each line picks its own direction, so mixed Arabic/English replies read correctly.
    return esc
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/^\s*[-*]\s+/gm, "• ")
      .split("\n")
      .map(function (line) { return line.trim() ? '<div dir="auto">' + line + "</div>" : "<br>"; })
      .join("");
  }

  function scroll() { messages.scrollTop = messages.scrollHeight; }

  function addMessage(role, text, opts) {
    opts = opts || {};
    var div = document.createElement("div");
    div.className = "msg " + role + (opts.emergency ? " emergency" : "");
    div.setAttribute("dir", "auto");
    div.innerHTML = render(text);
    if (opts.emergency) {
      var a = document.createElement("a");
      a.className = "call998"; a.href = "tel:998"; a.dir = "ltr";
      a.innerHTML = 'Call 998 · <bdi dir="rtl">اتصل بـ 998</bdi>';
      div.appendChild(a);
    }
    messages.appendChild(div); scroll();
    if (!opts.replay) { state.history.push({ role: role, text: text, emergency: !!opts.emergency }); save(); }
  }

  function showBooking(b) {
    var card = document.createElement("div");
    card.className = "booking"; card.setAttribute("dir", "auto");
    var rows = [["When", b.when], ["Doctor", b.doctor], ["Department", b.department],
                ["Name", b.patient_name], ["Phone", b.phone], ["Reason", b.reason]];
    var html = "<strong>Confirm booking · تأكيد الحجز</strong>";
    rows.forEach(function (r) {
      if (r[1]) html += '<div class="row"><span class="label">' + r[0] + '</span><span dir="auto">' +
        render(r[1]).replace(/<\/?div[^>]*>/g, "") + "</span></div>";
    });
    html += '<div class="actions"><button class="yes" dir="ltr">Confirm · <bdi dir="rtl">تأكيد</bdi></button>' +
            '<button class="no" dir="ltr">Cancel · <bdi dir="rtl">إلغاء</bdi></button></div>';
    card.innerHTML = html;
    card.querySelector(".yes").onclick = function () { card.remove(); confirmBooking(true); };
    card.querySelector(".no").onclick = function () { card.remove(); confirmBooking(false); };
    messages.appendChild(card); scroll();
  }

  var typingEl = null;
  function setBusy(busy) {
    input.disabled = busy || !!state.pending; sendBtn.disabled = busy || !!state.pending;
    if (busy && !typingEl) {
      typingEl = document.createElement("div"); typingEl.className = "typing";
      typingEl.innerHTML = "<span></span><span></span><span></span>";
      messages.appendChild(typingEl); scroll();
    } else if (!busy && typingEl) { typingEl.remove(); typingEl = null; }
  }

  // ---- Talking to the API ----
  function call(path, body) {
    return fetch(API + path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    }).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok) throw new Error(data.detail || "Something went wrong. Please try again.");
        return data;
      });
    });
  }

  function handle(data) {
    state.conversationId = data.conversation_id;
    addMessage("bot", data.reply, { emergency: data.emergency });
    state.pending = data.pending_booking || null; save();
    if (state.pending) showBooking(state.pending);
  }

  function fail(err) {
    var msg = (err && err.message && err.message !== "Failed to fetch") ? err.message
      : "Sorry, I can't connect right now. Please call +971 2 555 0140. In an emergency, call 998.";
    addMessage("bot", msg);
  }

  function send() {
    var text = input.value.trim();
    if (!text || input.disabled) return;
    input.value = "";
    addMessage("user", text);
    setBusy(true);
    call("/chat", { message: text, conversation_id: state.conversationId })
      .then(handle).catch(fail).then(function () { setBusy(false); input.focus(); });
  }

  function confirmBooking(approve) {
    addMessage("user", approve ? "Confirm booking ✓" : "Cancel booking");
    state.pending = null; save();
    setBusy(true);
    call("/chat/confirm", { conversation_id: state.conversationId, approve: approve })
      .then(handle).catch(fail).then(function () { setBusy(false); });
  }

  // ---- Wiring ----
  function open() {
    panel.classList.add("open");
    if (!state.history.length) {
      addMessage("bot", "Hello! I can answer questions about Ghaf Grove Family Clinic or help you book an appointment.\n" +
                        "مرحبًا! يمكنني الإجابة عن أسئلتك حول العيادة أو مساعدتك في حجز موعد.");
    }
    input.focus();
  }
  launcher.onclick = function () { panel.classList.contains("open") ? panel.classList.remove("open") : open(); };
  root.querySelector(".close").onclick = function () { panel.classList.remove("open"); };
  sendBtn.onclick = send;
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });

  // Restore the conversation after a page reload
  state.history.forEach(function (m) { addMessage(m.role, m.text, { emergency: m.emergency, replay: true }); });
  if (state.pending) showBooking(state.pending);
  setBusy(false);
  if (AUTO_OPEN) open();
})();
