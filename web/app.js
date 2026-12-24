const log = document.getElementById("chat-log");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const maxTokens = document.getElementById("max-tokens");
const maxTokensOut = document.getElementById("max-tokens-out");
const temperature = document.getElementById("temperature");
const temperatureOut = document.getElementById("temperature-out");

maxTokens.oninput = () => (maxTokensOut.textContent = maxTokens.value);
temperature.oninput = () => (temperatureOut.textContent = temperature.value);

let context = "";
let chatHistory = [];
let mode = "genius";
const teachForm = document.getElementById("teach-form");
const chatForm = document.getElementById("chat-form");
const teachQ = document.getElementById("teach-q");
const teachA = document.getElementById("teach-a");
const teachCount = document.getElementById("teach-count");
const modeHint = document.getElementById("mode-hint");

const HINTS = {
  genius: 'Modo gênio (padrão): cada pergunta busca na internet, passa pelo Qwen e depois pelos filtros do Matheus GPT. Pode levar até 45 segundos. Para código, escreva o começo de um código, como <code>def somar(</code>.',
  chat: 'Modo rápido: responde em poucos segundos com o que já foi ensinado e com a Wikipédia. Para código, escreva o começo de um código, como <code>def somar(</code>.',
  teach: 'Modo Ensinar: escreva uma pergunta e a resposta certa. O par fica salvo e entra nas próximas respostas.',
};

function refreshTeachCount() {
  fetch("/api/teach")
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (d && mode === "teach") teachCount.textContent = "Pares ensinados por você: " + d.count;
    })
    .catch(() => {});
}

function setMode(next) {
  mode = next;
  document.getElementById("mode-genius").classList.toggle("active", next === "genius");
  document.getElementById("mode-chat").classList.toggle("active", next === "chat");
  document.getElementById("mode-teach").classList.toggle("active", next === "teach");
  chatForm.hidden = next === "teach";
  teachForm.hidden = next !== "teach";
  teachCount.textContent = "";
  modeHint.innerHTML = HINTS[next];
  if (next === "teach") refreshTeachCount();
  (next === "teach" ? teachQ : input).focus();
}

document.getElementById("mode-genius").onclick = () => setMode("genius");
document.getElementById("mode-chat").onclick = () => setMode("chat");
document.getElementById("mode-teach").onclick = () => setMode("teach");

function addMessage(who, text, cls) {
  const wrap = document.createElement("div");
  wrap.className = "msg " + cls;
  const span = document.createElement("span");
  span.className = "who";
  span.textContent = who;
  const pre = document.createElement("pre");
  pre.textContent = text;
  wrap.append(span, pre);
  log.append(wrap);
  log.scrollTop = log.scrollHeight;
  return pre;
}

function looksLikeCode(s) {
  const p = s.trim();
  if (!p) return false;
  if (/^(def|class|import|from|async|for|while|if|elif|else|try|with|return)\b/.test(p)) return true;
  if (/^[#@]/.test(p)) return true;
  if (/[(\[{:=,]\s*$/.test(p)) return true;
  const lines = p.split("\n");
  if (lines.length > 1 && /^( {2,}|\t)/m.test(lines.slice(1).join("\n"))) return true;
  return false;
}

// Lê a resposta em pedaços (streaming) e mostra o texto aparecendo.
async function streamAnswer(body, pre) {
  const res = await fetch("/api/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) throw new Error("stream indisponível");
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let full = "";
  let done = false;
  while (!done) {
    const step = await reader.read();
    if (step.done) break;
    buf += dec.decode(step.value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of chunk.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        let ev;
        try {
          ev = JSON.parse(payload);
        } catch {
          continue;
        }
        if (ev.error) throw new Error(ev.error);
        if (ev.delta) {
          full += ev.delta;
          pre.textContent = full;
          log.scrollTop = log.scrollHeight;
        } else if (ev.text) {
          full += ev.text;
          pre.textContent = full;
        } else if (ev.done) {
          done = true;
        }
      }
    }
  }
  return full;
}

async function send() {
  const prompt = input.value;
  if (!prompt.trim()) return;
  addMessage("Você", prompt, "user");
  input.value = "";
  sendBtn.disabled = true;
  const pre = addMessage("Matheus GPT", "…", "bot");
  const isCode = looksLikeCode(prompt);
  const fullPrompt = isCode ? (context + prompt).slice(-128) : prompt;
  const body = {
    prompt: fullPrompt,
    mode: isCode ? "code" : (mode === "genius" ? "genius" : "chat"),
    history: isCode ? [] : chatHistory.slice(-4),
    max_tokens: Number(maxTokens.value),
    temperature: Number(temperature.value),
  };
  try {
    let reply = "";
    if (isCode) {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "erro");
      reply = data.text || "(vazio)";
      pre.textContent = reply;
    } else {
      try {
        reply = await streamAnswer(body, pre);
      } catch (err) {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "erro");
        reply = data.text || "(vazio)";
        pre.textContent = reply;
      }
    }
    if (isCode) {
      context = (fullPrompt + reply).slice(-128);
    } else {
      chatHistory.push({ role: "user", content: prompt }, { role: "assistant", content: reply || "" });
      chatHistory = chatHistory.slice(-4);
    }
  } catch (err) {
    pre.textContent = "Erro: " + err.message;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

async function sendTeach() {
  const q = teachQ.value.trim();
  const a = teachA.value.trim();
  if (!q || !a) return;
  addMessage("Você ensinou", "Pergunta: " + q + "\nResposta: " + a, "user");
  teachQ.value = "";
  teachA.value = "";
  const btn = document.getElementById("teach-btn");
  btn.disabled = true;
  const pre = addMessage("Matheus GPT", "Aprendendo…", "bot");
  try {
    const res = await fetch("/api/teach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, answer: a }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "erro");
    pre.textContent = "Aprendi! Se você perguntar \"" + q + "\" no modo Conversar, eu respondo: " + a;
    teachCount.textContent = "Pares ensinados por você: " + data.count;
  } catch (err) {
    pre.textContent = "Erro: " + err.message;
  } finally {
    btn.disabled = false;
    teachQ.focus();
  }
}

form.onsubmit = (e) => {
  e.preventDefault();
  if (mode === "teach") sendTeach();
  else send();
};
teachForm.onsubmit = (e) => {
  e.preventDefault();
  sendTeach();
};
[teachQ, teachA].forEach((el) =>
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendTeach();
    }
  })
);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});
clearBtn.onclick = () => {
  log.innerHTML = "";
  context = "";
  chatHistory = [];
  addMessage("Matheus GPT", 'Olá! Pode conversar comigo em português ou escrever o início de um código.', "bot");
};

function refreshStatus() {
  fetch("/api/status")
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (!d) return;
      const eng = document.getElementById("engine-name");
      if (eng) eng.textContent = d.engine || "—";
      const bk = document.getElementById("backend-name");
      if (bk && d.backend) bk.textContent = d.backend;
      document.getElementById("l-taught-count").textContent = d.taught_count ?? 0;
      const sc = document.getElementById("l-studied-count");
      if (sc) sc.textContent = d.studied_count ?? 0;
      const list = document.getElementById("learn-list");
      if ((d.taught || []).length) {
        list.innerHTML = "";
        d.taught.slice().reverse().forEach((b) => {
          const li = document.createElement("li");
          li.textContent = b.replace(/\n/g, "  ->  ");
          list.append(li);
        });
      }
    })
    .catch(() => {});
}
refreshStatus();
setInterval(refreshStatus, 5000);

teachForm.addEventListener("submit", () => setTimeout(refreshStatus, 400));

fetch("/api/model")
  .then((r) => (r.ok ? r.json() : null))
  .then((m) => {
    if (!m) return;
    if (m.base_model) {
      document.getElementById("s-params").textContent = "494 milhões";
      document.getElementById("s-layers").textContent = "24";
      document.getElementById("s-ctx").textContent = "32 mil";
      document.getElementById("s-loss").textContent = "838 mil";
    }
  })
  .catch(() => {});
