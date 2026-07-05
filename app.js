/* ─────────────────────────────────────────────────────────
   Cross-Lingual Sentiment Analysis Demo
   Connected to real XLM-R model via Flask API
   ───────────────────────────────────────────────────────── */

const API_URL    = "http://localhost:5000/predict"; // Local Flask server
const TIMEOUT_MS = 15000;

/* ── Example sentences ──────────────────────────────────── */
const EXAMPLES = {
  en: [
    "The doctor was incredibly kind and the treatment worked perfectly.",
    "I waited for hours and nobody helped me. Terrible experience.",
    "The appointment was okay, nothing special.",
    "I feel so much better after the surgery. Thank you!",
    "The hospital was dirty and the staff was rude."
  ],
  bn: [
    "ডাক্তার খুব সদয় ছিলেন এবং চিকিৎসা নিখুঁতভাবে কাজ করেছে।",
    "আমি ঘণ্টার পর ঘণ্টা অপেক্ষা করেছি, কেউ সাহায্য করেনি।",
    "অ্যাপয়েন্টমেন্ট ঠিকঠাক ছিল, বিশেষ কিছু না।",
    "অস্ত্রোপচারের পর আমি অনেক ভালো অনুভব করছি।",
    "হাসপাতালটি নোংরা ছিল এবং কর্মীরা অভদ্র ছিল।",
    "ami khub khushi",
    "amar din ta kharap",
    "hospital er service onek bhalo chilo",
    "ami onek osontushto"
  ]
};

/* ── State ──────────────────────────────────────────────── */
let currentLang = "en";
let abortController = null;

/* ── DOM refs ───────────────────────────────────────────── */
const textInput        = document.getElementById("text-input");
const inputLabel       = document.getElementById("input-label");
const examplesRow      = document.getElementById("examples-row");
const analyzeBtn       = document.getElementById("analyze-btn");
const scriptWarning    = document.getElementById("script-warning");
const errorBox         = document.getElementById("error-box");
const errorMsg         = document.getElementById("error-msg");
const resultArea       = document.getElementById("result-area");
const sentimentBadge   = document.getElementById("sentiment-badge");
const modelUsed        = document.getElementById("model-used");
const explanationBlock = document.getElementById("explanation-block");
const posBar = document.getElementById("pos-bar");
const negBar = document.getElementById("neg-bar");
const neuBar = document.getElementById("neu-bar");
const posVal = document.getElementById("pos-val");
const negVal = document.getElementById("neg-val");
const neuVal = document.getElementById("neu-val");

/* ── Helpers ────────────────────────────────────────────── */
function isRomanisedBengali(text) {
  const hasBengaliScript = /[\u0980-\u09FF]/.test(text);
  const hasLatin         = /[a-zA-Z]/.test(text);
  return currentLang === "bn" && !hasBengaliScript && hasLatin && text.trim().length > 0;
}

function resetPipeline() {
  ["pipe-input", "pipe-model", "pipe-output"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.remove("active");
  });
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorBox.style.display = "flex";
  resetPipeline();
}

function hideError() {
  errorBox.style.display = "none";
}

function resetBtn() {
  analyzeBtn.disabled = false;
  analyzeBtn.innerHTML = '<i class="ti ti-sparkles"></i> Analyse sentiment';
}

/* ── Language switch ─────────────────────────────────────── */
function setLang(lang) {
  currentLang = lang;
  document.getElementById("btn-en").classList.toggle("active", lang === "en");
  document.getElementById("btn-bn").classList.toggle("active", lang === "bn");
  inputLabel.textContent = lang === "en"
    ? "Enter English text"
    : "বাংলা টেক্সট লিখুন (Bengali script or Romanised)";
  textInput.placeholder = lang === "en"
    ? "Type something to analyse sentiment..."
    : "বাংলায় লিখুন বা Romanised Bengali লিখুন...";
  textInput.value = "";
  scriptWarning.style.display = "none";
  resultArea.style.display    = "none";
  hideError();
  renderExamples();
}

/* ── Example chips ──────────────────────────────────────── */
function renderExamples() {
  examplesRow.innerHTML = "";
  EXAMPLES[currentLang].forEach(ex => {
    const chip = document.createElement("span");
    chip.className   = "example-chip";
    chip.textContent = ex.length > 42 ? ex.slice(0, 40) + "…" : ex;
    chip.title       = ex;
    chip.onclick     = () => {
      textInput.value = ex;
      if (isRomanisedBengali(ex)) {
        scriptWarning.style.display = "flex";
        scriptWarning.innerHTML =
          '<i class="ti ti-info-circle"></i> Romanised Bengali detected — the model will still analyse it.';
      } else {
        scriptWarning.style.display = "none";
      }
      hideError();
    };
    examplesRow.appendChild(chip);
  });
}

/* ── Input handler ──────────────────────────────────────── */
function onTextInput(value) {
  if (isRomanisedBengali(value)) {
    scriptWarning.style.display = "flex";
    scriptWarning.innerHTML =
      '<i class="ti ti-info-circle"></i> Romanised Bengali detected — the model will still analyse it using cross-lingual transfer.';
  } else {
    scriptWarning.style.display = "none";
  }
}

/* ── Main analyse function ───────────────────────────────── */
async function analyse() {
  const text = textInput.value.trim();
  if (!text) return;

  if (abortController) abortController.abort();
  abortController = new AbortController();

  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span class="spinner"></span> Analysing...';
  resultArea.style.display = "none";
  hideError();
  resetPipeline();

  setTimeout(() => document.getElementById("pipe-input").classList.add("active"), 100);
  setTimeout(() => {
    document.getElementById("pipe-input").classList.remove("active");
    document.getElementById("pipe-model").classList.add("active");
  }, 600);

  const timeoutId = setTimeout(() => {
    abortController.abort();
    showError("Request timed out. Make sure the Flask server is running: python server.py");
    resetBtn();
  }, TIMEOUT_MS);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      signal: abortController.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error || `Server error ${response.status}`);
    }

    const result = await response.json();

    setTimeout(() => {
      document.getElementById("pipe-model").classList.remove("active");
      document.getElementById("pipe-output").classList.add("active");
    }, 400);

    setTimeout(() => {
      renderResult(result);
      resetBtn();
    }, 800);

  } catch (err) {
    clearTimeout(timeoutId);
    if (err.name === "AbortError") return;
    if (err.message.includes("fetch") || err.message.includes("Failed")) {
      showError("Cannot connect to Flask server. Run: python server.py in your terminal.");
    } else {
      showError(err.message || "Could not complete analysis. Please try again.");
    }
    resetBtn();
  }
}

/* ── Render result ──────────────────────────────────────── */
function renderResult(result) {
  const icons = {
    positive: "ti-mood-happy",
    negative: "ti-mood-sad",
    neutral:  "ti-mood-neutral"
  };
  const sentiment = result.sentiment || "neutral";
  const label = sentiment.charAt(0).toUpperCase() + sentiment.slice(1);
  sentimentBadge.className = `sentiment-badge sentiment-${sentiment}`;
  sentimentBadge.innerHTML = `<i class="ti ${icons[sentiment] || "ti-mood-neutral"}"></i> ${label}`;

  const pos = Math.round(result.confidence?.positive || 0);
  const neg = Math.round(result.confidence?.negative || 0);
  const neu = Math.round(result.confidence?.neutral  || 0);

  posVal.textContent = pos + "%";
  negVal.textContent = neg + "%";
  neuVal.textContent = neu + "%";

  posBar.style.width = "0%";
  negBar.style.width = "0%";
  neuBar.style.width = "0%";

  requestAnimationFrame(() => {
    setTimeout(() => {
      posBar.style.width = pos + "%";
      negBar.style.width = neg + "%";
      neuBar.style.width = neu + "%";
    }, 60);
  });

  modelUsed.textContent        = `${result.model} · ${result.transfer_type}`;
  explanationBlock.textContent = result.explanation;
  resultArea.style.display     = "block";
  resultArea.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ── Init ───────────────────────────────────────────────── */
renderExamples();