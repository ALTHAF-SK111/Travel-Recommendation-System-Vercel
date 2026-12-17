/* Destinex AI Travel Assistant — Floating Widget, Sarvam STT, Sarvam TTS & Navigation */

document.addEventListener("DOMContentLoaded", () => {
  initDestinexChatbot();
});

function initDestinexChatbot() {
  const root = document.getElementById("destinexChatbotRoot");
  const panel = document.getElementById("dxChatPanel");
  const launcher = document.getElementById("dxChatLauncher");
  const closeBtn = document.getElementById("dxChatCloseBtn");
  const minBtn = document.getElementById("dxChatMinBtn");
  const clearBtn = document.getElementById("dxChatClearBtn");
  const voiceToggleBtn = document.getElementById("dxChatVoiceToggle");
  const langSelect = document.getElementById("dxChatLang");
  const configBadge = document.getElementById("dxChatConfigBadge");
  const messagesBox = document.getElementById("dxChatMessages");
  const welcomeBox = document.getElementById("dxChatWelcome");
  const typingRow = document.getElementById("dxChatTyping");
  const errorBox = document.getElementById("dxChatError");
  const form = document.getElementById("dxChatForm");
  const inputRow = document.getElementById("dxInputRow");
  const input = document.getElementById("dxChatInput");
  const micBtn = document.getElementById("dxChatMicBtn");
  const sendBtn = document.getElementById("dxChatSendBtn");
  const sendIcon = sendBtn?.querySelector(".dx-send-icon");
  const sendSpinner = sendBtn?.querySelector(".dx-send-spinner");
  const charCount = document.getElementById("dxChatCharCount");
  const starterBtns = [...document.querySelectorAll(".dx-starter-chip")];

  // Voice recording (STT) elements
  const voiceBar = document.getElementById("dxVoiceBar");
  const recDot = document.getElementById("dxRecDot");
  const voiceStatusText = document.getElementById("dxVoiceStatusText");
  const voiceTimer = document.getElementById("dxVoiceTimer");
  const voiceWave = document.getElementById("dxVoiceWave");
  const voiceCancelBtn = document.getElementById("dxVoiceCancelBtn");
  const voiceStopBtn = document.getElementById("dxVoiceStopBtn");
  const stopIcon = voiceStopBtn?.querySelector(".dx-stop-icon");
  const voiceSpinner = voiceStopBtn?.querySelector(".dx-voice-spinner");

  // Voice playback (TTS) elements
  const speakingBar = document.getElementById("dxSpeakingBar");
  const speakingSpinner = document.getElementById("dxSpeakingSpinner");
  const eqBars = document.getElementById("dxEqBars");
  const speakingStatus = document.getElementById("dxSpeakingStatus");
  const speakPauseBtn = document.getElementById("dxSpeakPauseBtn");
  const speakStopBtn = document.getElementById("dxSpeakStopBtn");

  if (!root || !panel || !launcher || !messagesBox || !form || !input || !sendBtn) return;

  const historyUrl = root.dataset.historyUrl || "/api/chatbot/history";
  const messageUrl = root.dataset.messageUrl || "/api/chatbot/message";
  const transcribeUrl = root.dataset.transcribeUrl || "/api/chatbot/transcribe";
  const ttsUrl = root.dataset.ttsUrl || "/api/chatbot/tts";
  const clearUrl = root.dataset.clearUrl || "/api/chatbot/clear";

  const STATE_KEY = "destinex_chatbot_open";
  const LANG_KEY = "destinex_chatbot_lang";
  const VOICE_KEY = "destinex_chatbot_voice_enabled";
  const MAX_RECORD_SECONDS = 29;

  let csrfToken = "";
  let historyLoaded = false;
  let isSending = false;
  let maxInputChars = 1000;
  let usedVoiceForNextSend = false;

  // Voice response toggle state (default ON)
  let voiceEnabled = sessionStorage.getItem(VOICE_KEY) !== "0";

  // Voice capture (STT) state
  let isRecording = false;
  let isTranscribing = false;
  let cancelRecordingRequested = false;
  let mediaStream = null;
  let mediaRecorder = null;
  let audioChunks = [];
  let recordedMime = "audio/webm";
  let audioCtx = null;
  let analyser = null;
  let waveRafId = 0;
  let timerIntervalId = 0;
  let recordStartedAt = 0;

  // Voice playback (TTS) state & temporary in-memory replay cache
  let ttsGenerationId = 0;
  let activeAbortController = null;
  let currentAudio = null;
  let currentAudioPaused = false;
  let activeBubbleState = null;
  const audioSegmentCache = new Map(); // cacheKey -> Promise<string blobUrl>
  const createdBlobUrls = [];

  const savedLang = sessionStorage.getItem(LANG_KEY);
  if (savedLang && langSelect && [...langSelect.options].some((o) => o.value === savedLang)) {
    langSelect.value = savedLang;
  }

  langSelect?.addEventListener("change", () => {
    sessionStorage.setItem(LANG_KEY, langSelect.value);
  });

  function syncVoiceToggleUi() {
    if (!voiceToggleBtn) return;
    voiceToggleBtn.setAttribute("aria-pressed", String(voiceEnabled));
    voiceToggleBtn.title = voiceEnabled
      ? "Voice responses ON (click to mute)"
      : "Voice responses OFF (click to enable)";
    const onIcon = voiceToggleBtn.querySelector(".dx-vol-on");
    const offIcon = voiceToggleBtn.querySelector(".dx-vol-off");
    if (onIcon && offIcon) {
      onIcon.hidden = !voiceEnabled;
      offIcon.hidden = voiceEnabled;
    }
  }

  syncVoiceToggleUi();

  voiceToggleBtn?.addEventListener("click", () => {
    voiceEnabled = !voiceEnabled;
    sessionStorage.setItem(VOICE_KEY, voiceEnabled ? "1" : "0");
    syncVoiceToggleUi();
    if (!voiceEnabled) {
      stopAllSpeech();
    }
  });

  function formatTimestamp(isoString) {
    if (!isoString) {
      return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) {
      return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    return parsed.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function formatDuration(totalSeconds) {
    const secs = Math.max(0, Math.floor(totalSeconds));
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function appendInlineBold(parent, text) {
    const parts = String(text).split(/(\*\*[^*]+\*\*)/g);
    for (const part of parts) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        parent.appendChild(strong);
      } else if (part) {
        parent.appendChild(document.createTextNode(part));
      }
    }
  }

  function renderSafeMessageContent(container, text, isAssistant) {
    if (!isAssistant) {
      const p = document.createElement("p");
      p.textContent = text;
      container.appendChild(p);
      return;
    }

    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    let currentList = null;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        currentList = null;
        continue;
      }

      const bulletMatch = line.match(/^([-*•]|\d+[.)])\s+(.+)$/);
      if (bulletMatch) {
        if (!currentList) {
          currentList = document.createElement("ul");
          container.appendChild(currentList);
        }
        const li = document.createElement("li");
        appendInlineBold(li, bulletMatch[2]);
        currentList.appendChild(li);
      } else {
        currentList = null;
        const p = document.createElement("p");
        appendInlineBold(p, line);
        container.appendChild(p);
      }
    }

    if (!container.childNodes.length) {
      const p = document.createElement("p");
      p.textContent = text;
      container.appendChild(p);
    }
  }

  // Split long assistant replies along sentence boundaries for fast first-sentence voice start
  function splitSpeechSegments(rawText) {
    const cleaned = String(rawText || "")
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/https?:\/\/\S+|www\.\S+/gi, "")
      .replace(/\s+/g, " ")
      .trim();
    if (!cleaned) return [];

    const sentences = cleaned.split(/(?<=[.!?।॥])\s+/);
    const segments = [];
    let current = "";
    const MAX_CHUNK = 420;

    for (const s of sentences) {
      const piece = s.trim();
      if (!piece) continue;
      if (!current) {
        current = piece;
      } else if (current.length + piece.length + 1 <= MAX_CHUNK) {
        current = `${current} ${piece}`;
      } else {
        segments.push(current);
        current = piece;
      }
    }
    if (current) segments.push(current);
    return segments.length ? segments : [cleaned.slice(0, 1200)];
  }

  function base64ToBlobUrl(b64Data, mimeType) {
    const binStr = atob(b64Data);
    const len = binStr.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      bytes[i] = binStr.charCodeAt(i);
    }
    const blob = new Blob([bytes], { type: mimeType || "audio/mpeg" });
    const url = URL.createObjectURL(blob);
    createdBlobUrls.push(url);
    return url;
  }

  function createSpeakSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "12");
    svg.setAttribute("height", "12");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.1");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    poly.setAttribute("points", "11 5 6 9 2 9 2 15 6 15 11 19 11 5");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M15.54 8.46a5 5 0 0 1 0 7.07");
    svg.appendChild(poly);
    svg.appendChild(path);
    return svg;
  }

  function createPauseSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "11");
    svg.setAttribute("height", "11");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "currentColor");
    const r1 = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r1.setAttribute("x", "6");
    r1.setAttribute("y", "5");
    r1.setAttribute("width", "4");
    r1.setAttribute("height", "14");
    r1.setAttribute("rx", "1");
    const r2 = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r2.setAttribute("x", "14");
    r2.setAttribute("y", "5");
    r2.setAttribute("width", "4");
    r2.setAttribute("height", "14");
    r2.setAttribute("rx", "1");
    svg.appendChild(r1);
    svg.appendChild(r2);
    return svg;
  }

  function createPlaySvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "11");
    svg.setAttribute("height", "11");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "currentColor");
    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    poly.setAttribute("points", "6 4 20 12 6 20 6 4");
    svg.appendChild(poly);
    return svg;
  }

  function createStopSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "10");
    svg.setAttribute("height", "10");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "currentColor");
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r.setAttribute("x", "5");
    r.setAttribute("y", "5");
    r.setAttribute("width", "14");
    r.setAttribute("height", "14");
    r.setAttribute("rx", "2");
    svg.appendChild(r);
    return svg;
  }

  function createReplaySvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "11");
    svg.setAttribute("height", "11");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.1");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    const p1 = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p1.setAttribute("d", "M3 12a9 9 0 1 0 3-6.7L3 8");
    const p2 = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p2.setAttribute("d", "M3 3v5h5");
    svg.appendChild(p1);
    svg.appendChild(p2);
    return svg;
  }

  function setSpeakingBarState(mode, labelText) {
    // mode: "hidden" | "loading" | "playing" | "paused"
    if (!speakingBar) return;
    if (mode === "hidden") {
      speakingBar.hidden = true;
      return;
    }
    speakingBar.hidden = false;
    if (speakingStatus) {
      speakingStatus.textContent = labelText || (mode === "loading" ? "Generating voice..." : mode === "paused" ? "Voice paused" : "Speaking...");
    }
    if (speakingSpinner && eqBars) {
      speakingSpinner.hidden = mode !== "loading";
      eqBars.hidden = mode === "loading";
      eqBars.classList.toggle("is-paused", mode === "paused");
    }
    if (speakPauseBtn) {
      speakPauseBtn.hidden = mode === "loading";
      speakPauseBtn.textContent = mode === "paused" ? "Resume" : "Pause";
    }
  }

  function setBubbleAudioState(bubbleState, mode) {
    if (!bubbleState) return;
    const { wrapper, speakBtn, stopBtn, replayBtn } = bubbleState;
    wrapper.classList.toggle("is-speaking", mode === "playing" || mode === "loading");
    speakBtn.classList.toggle("is-active", mode === "playing" || mode === "paused");
    speakBtn.replaceChildren();

    if (mode === "loading") {
      const sp = document.createElement("span");
      sp.className = "dx-msg-mini-spin";
      sp.setAttribute("aria-hidden", "true");
      speakBtn.appendChild(sp);
      speakBtn.title = "Generating voice...";
      speakBtn.setAttribute("aria-label", "Generating voice audio");
      stopBtn.hidden = false;
    } else if (mode === "playing") {
      speakBtn.appendChild(createPauseSvg());
      speakBtn.title = "Pause voice";
      speakBtn.setAttribute("aria-label", "Pause voice response");
      stopBtn.hidden = false;
    } else if (mode === "paused") {
      speakBtn.appendChild(createPlaySvg());
      speakBtn.title = "Resume voice";
      speakBtn.setAttribute("aria-label", "Resume voice response");
      stopBtn.hidden = false;
    } else {
      speakBtn.appendChild(createSpeakSvg());
      speakBtn.title = "Listen to response";
      speakBtn.setAttribute("aria-label", "Listen to response");
      stopBtn.hidden = true;
    }

    if (bubbleState.hasAudio) {
      replayBtn.hidden = false;
    }
  }

  function stopAllSpeech() {
    ttsGenerationId += 1;
    if (activeAbortController) {
      try {
        activeAbortController.abort();
      } catch (_e) {
        // Ignore abort errors
      }
      activeAbortController = null;
    }
    if (currentAudio) {
      try {
        currentAudio.pause();
        currentAudio.src = "";
      } catch (_e) {
        // Ignore audio cleanup errors
      }
      currentAudio = null;
    }
    currentAudioPaused = false;
    if (activeBubbleState) {
      setBubbleAudioState(activeBubbleState, "idle");
      activeBubbleState = null;
    }
    setSpeakingBarState("hidden");
  }

  function togglePauseResume() {
    if (!currentAudio) return;
    if (currentAudioPaused) {
      currentAudioPaused = false;
      currentAudio.play().catch(() => {});
      setSpeakingBarState("playing", "Speaking...");
      if (activeBubbleState) setBubbleAudioState(activeBubbleState, "playing");
    } else {
      currentAudioPaused = true;
      currentAudio.pause();
      setSpeakingBarState("paused", "Voice paused");
      if (activeBubbleState) setBubbleAudioState(activeBubbleState, "paused");
    }
  }

  async function fetchSegmentAudioUrl(segmentText, langHint, signal) {
    const cacheKey = `${langHint}|${segmentText}`;
    if (audioSegmentCache.has(cacheKey)) {
      return audioSegmentCache.get(cacheKey);
    }

    if (!csrfToken) {
      await ensureSessionLoaded();
    }

    const promise = (async () => {
      const res = await fetch(ttsUrl, {
        method: "POST",
        credentials: "same-origin",
        signal,
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken,
          Accept: "application/json",
        },
        body: JSON.stringify({
          text: segmentText,
          language_hint: langHint,
        }),
      });

      let data = null;
      try {
        data = await res.json();
      } catch (_e) {
        data = null;
      }

      if (!res.ok || !data || !data.ok || !data.audio_base64) {
        const msg = (data && data.error) || "Voice playback unavailable.";
        throw new Error(msg);
      }

      return base64ToBlobUrl(data.audio_base64, data.content_type || "audio/mpeg");
    })();

    audioSegmentCache.set(cacheKey, promise);
    try {
      return await promise;
    } catch (err) {
      audioSegmentCache.delete(cacheKey);
      throw err;
    }
  }

  async function speakAssistantMessage(bubbleState, text, { isAuto = false } = {}) {
    if (!text || !text.trim()) return false;

    // If user clicked the currently active bubble's Play/Pause toggle
    if (activeBubbleState === bubbleState && currentAudio) {
      togglePauseResume();
      return true;
    }

    stopAllSpeech();
    const myGen = ttsGenerationId;
    activeAbortController = new AbortController();
    const signal = activeAbortController.signal;
    const langHint = langSelect ? langSelect.value : "auto";
    const segments = splitSpeechSegments(text);
    if (!segments.length) return false;

    activeBubbleState = bubbleState;
    setBubbleAudioState(bubbleState, "loading");
    setSpeakingBarState("loading", "Preparing voice...");

    try {
      let nextPromise = fetchSegmentAudioUrl(segments[0], langHint, signal);

      for (let i = 0; i < segments.length; i++) {
        if (ttsGenerationId !== myGen || signal.aborted) return false;

        const blobUrl = await nextPromise;
        if (ttsGenerationId !== myGen || signal.aborted) return false;

        // Prefetch the next sentence segment while playing the current one
        if (i + 1 < segments.length) {
          nextPromise = fetchSegmentAudioUrl(segments[i + 1], langHint, signal).catch(() => null);
        }

        bubbleState.hasAudio = true;
        setBubbleAudioState(bubbleState, "playing");
        setSpeakingBarState("playing", "Speaking...");

        const audio = new Audio(blobUrl);
        currentAudio = audio;
        currentAudioPaused = false;

        await new Promise((resolve, reject) => {
          audio.addEventListener("ended", () => resolve(), { once: true });
          audio.addEventListener("error", () => reject(new Error("Audio playback failed.")), { once: true });
          const playPromise = audio.play();
          if (playPromise && typeof playPromise.then === "function") {
            playPromise.catch((playErr) => reject(playErr));
          }
        });
      }

      if (ttsGenerationId === myGen) {
        currentAudio = null;
        currentAudioPaused = false;
        setBubbleAudioState(bubbleState, "idle");
        activeBubbleState = null;
        setSpeakingBarState("hidden");
      }
      return true;
    } catch (err) {
      if (ttsGenerationId !== myGen || err?.name === "AbortError") {
        return false;
      }
      currentAudio = null;
      currentAudioPaused = false;
      setBubbleAudioState(bubbleState, "idle");
      activeBubbleState = null;
      setSpeakingBarState("hidden");

      if (err?.name === "NotAllowedError") {
        // Browser autoplay blocked before gesture: guide cleanly to manual Play button
        if (!isAuto) {
          showError("Audio playback was blocked by your browser. Tap the speaker icon again.");
        }
        return false;
      }

      if (!isAuto && err?.message) {
        showError(err.message);
      }
      return false;
    }
  }

  function appendMessageBubble(role, content, timestampIso, navMeta = null) {
    const isAssistant = role === "assistant";
    const wrapper = document.createElement("article");
    wrapper.className = `dx-msg ${isAssistant ? "dx-msg-bot" : "dx-msg-user"}`;

    const bubble = document.createElement("div");
    bubble.className = "dx-msg-bubble";
    renderSafeMessageContent(bubble, content, isAssistant);

    if (isAssistant && navMeta && navMeta.label) {
      const navPill = document.createElement("div");
      navPill.className = "dx-nav-pill";
      navPill.textContent = `Opening ${navMeta.label}...`;
      bubble.appendChild(navPill);
    }

    wrapper.appendChild(bubble);

    if (isAssistant) {
      const metaRow = document.createElement("div");
      metaRow.className = "dx-msg-meta-row";

      const timeEl = document.createElement("time");
      timeEl.className = "dx-msg-time";
      timeEl.textContent = formatTimestamp(timestampIso);

      const audioActions = document.createElement("div");
      audioActions.className = "dx-msg-audio-actions";

      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "dx-msg-audio-btn";
      speakBtn.title = "Listen to response";
      speakBtn.setAttribute("aria-label", "Listen to response");
      speakBtn.appendChild(createSpeakSvg());

      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "dx-msg-audio-btn";
      stopBtn.title = "Stop speaking";
      stopBtn.setAttribute("aria-label", "Stop speaking");
      stopBtn.hidden = true;
      stopBtn.appendChild(createStopSvg());

      const replayBtn = document.createElement("button");
      replayBtn.type = "button";
      replayBtn.className = "dx-msg-audio-btn";
      replayBtn.title = "Replay response";
      replayBtn.setAttribute("aria-label", "Replay response");
      replayBtn.hidden = true;
      replayBtn.appendChild(createReplaySvg());

      const bubbleState = {
        wrapper,
        speakBtn,
        stopBtn,
        replayBtn,
        hasAudio: false,
      };
      wrapper._dxAudioState = bubbleState;

      speakBtn.addEventListener("click", () => {
        showError("");
        speakAssistantMessage(bubbleState, content, { isAuto: false });
      });

      stopBtn.addEventListener("click", () => {
        stopAllSpeech();
      });

      replayBtn.addEventListener("click", () => {
        showError("");
        if (activeBubbleState === bubbleState) {
          stopAllSpeech();
        }
        speakAssistantMessage(bubbleState, content, { isAuto: false });
      });

      audioActions.appendChild(speakBtn);
      audioActions.appendChild(stopBtn);
      audioActions.appendChild(replayBtn);
      metaRow.appendChild(timeEl);
      metaRow.appendChild(audioActions);
      wrapper.appendChild(metaRow);
    } else {
      const timeEl = document.createElement("time");
      timeEl.className = "dx-msg-time";
      timeEl.textContent = formatTimestamp(timestampIso);
      wrapper.appendChild(timeEl);
    }

    messagesBox.appendChild(wrapper);
    scrollToBottom();
    return wrapper;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      messagesBox.scrollTop = messagesBox.scrollHeight;
    });
  }

  function showError(msg) {
    if (!errorBox) return;
    if (!msg) {
      errorBox.textContent = "";
      errorBox.hidden = true;
      return;
    }
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  function setSendingState(sending) {
    isSending = sending;
    sendBtn.disabled = sending || isRecording || isTranscribing;
    input.disabled = sending;
    if (micBtn) micBtn.disabled = sending || isRecording || isTranscribing;
    starterBtns.forEach((btn) => {
      btn.disabled = sending || isRecording || isTranscribing;
    });
    if (typingRow) {
      typingRow.hidden = !sending;
      typingRow.setAttribute("aria-hidden", String(!sending));
    }
    if (sendIcon && sendSpinner) {
      sendIcon.hidden = sending;
      sendSpinner.hidden = !sending;
    }
    if (sending) {
      scrollToBottom();
    }
  }

  function updateCharCounter() {
    const len = input.value.length;
    if (charCount) {
      charCount.textContent = `${len} / ${maxInputChars}`;
    }
    input.style.height = "auto";
    const nextH = Math.min(112, Math.max(42, input.scrollHeight));
    input.style.height = `${nextH}px`;
    input.style.overflowY = input.scrollHeight > 112 ? "auto" : "hidden";
  }

  function renderFullHistory(items) {
    const existingBubbles = messagesBox.querySelectorAll(".dx-msg");
    existingBubbles.forEach((el) => el.remove());

    if (welcomeBox) {
      welcomeBox.hidden = items.length > 0;
    }
    for (const item of items) {
      appendMessageBubble(item.role, item.content, item.timestamp);
    }
    scrollToBottom();
  }

  async function ensureSessionLoaded() {
    if (historyLoaded) return true;
    try {
      const res = await fetch(historyUrl, {
        method: "GET",
        credentials: "same-origin",
        headers: { Accept: "application/json" },
      });
      if (!res.ok) return false;
      const data = await res.json();
      if (!data || !data.ok) return false;

      csrfToken = data.csrf_token || "";
      if (typeof data.max_input_chars === "number") {
        maxInputChars = data.max_input_chars;
        input.maxLength = maxInputChars;
      }
      if (configBadge) {
        configBadge.hidden = Boolean(data.configured);
      }
      renderFullHistory(Array.isArray(data.history) ? data.history : []);
      historyLoaded = true;
      return true;
    } catch (_err) {
      return false;
    }
  }

  function releaseMediaHardware() {
    if (waveRafId) {
      cancelAnimationFrame(waveRafId);
      waveRafId = 0;
    }
    if (timerIntervalId) {
      clearInterval(timerIntervalId);
      timerIntervalId = 0;
    }
    if (mediaStream) {
      try {
        mediaStream.getTracks().forEach((t) => t.stop());
      } catch (_e) {
        // Ignore cleanup errors
      }
      mediaStream = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch (_e) {
        // Ignore close error
      }
      audioCtx = null;
      analyser = null;
    }
  }

  function setVoiceUiMode(mode) {
    if (!voiceBar || !inputRow) return;

    if (mode === "idle") {
      voiceBar.hidden = true;
      inputRow.hidden = false;
      if (recDot) recDot.hidden = false;
      if (stopIcon && voiceSpinner) {
        stopIcon.hidden = false;
        voiceSpinner.hidden = true;
      }
      if (voiceStopBtn) voiceStopBtn.disabled = false;
      if (voiceCancelBtn) voiceCancelBtn.disabled = false;
      if (micBtn) micBtn.disabled = isSending;
      sendBtn.disabled = isSending;
      return;
    }

    inputRow.hidden = true;
    voiceBar.hidden = false;

    if (mode === "recording") {
      if (recDot) recDot.hidden = false;
      if (voiceStatusText) voiceStatusText.textContent = "Listening...";
      if (stopIcon && voiceSpinner) {
        stopIcon.hidden = false;
        voiceSpinner.hidden = true;
      }
      if (voiceStopBtn) voiceStopBtn.disabled = false;
      if (voiceCancelBtn) voiceCancelBtn.disabled = false;
    } else if (mode === "transcribing") {
      if (recDot) recDot.hidden = true;
      if (voiceStatusText) voiceStatusText.textContent = "Transcribing...";
      if (stopIcon && voiceSpinner) {
        stopIcon.hidden = true;
        voiceSpinner.hidden = false;
      }
      if (voiceStopBtn) voiceStopBtn.disabled = true;
      if (voiceCancelBtn) voiceCancelBtn.disabled = true;
    }
  }

  function startWaveformDrawing() {
    if (!voiceWave || !analyser) return;
    const ctx = voiceWave.getContext("2d");
    if (!ctx) return;

    const bins = new Uint8Array(analyser.frequencyBinCount);
    const barCount = 20;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const renderFrame = () => {
      if (!isRecording || !analyser) return;
      analyser.getByteFrequencyData(bins);

      const w = voiceWave.width;
      const h = voiceWave.height;
      ctx.clearRect(0, 0, w, h);

      const gap = 3;
      const barW = Math.max(2, (w - gap * (barCount - 1)) / barCount);

      for (let i = 0; i < barCount; i++) {
        const val = reducedMotion ? 90 : bins[i % bins.length] || 0;
        const barH = Math.max(4, Math.round((val / 255) * (h - 4)));
        const x = i * (barW + gap);
        const y = Math.round((h - barH) / 2);
        ctx.fillStyle = i % 5 === 0 ? "#F59E0B" : "#0F766E";
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, 2);
        ctx.fill();
      }
      waveRafId = requestAnimationFrame(renderFrame);
    };
    waveRafId = requestAnimationFrame(renderFrame);
  }

  function pickSupportedAudioMime() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/ogg",
      "audio/mp4",
    ];
    for (const mime of candidates) {
      if (typeof MediaRecorder.isTypeSupported !== "function" || MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
    return "";
  }

  async function uploadAudioForTranscription(blob) {
    isTranscribing = true;
    setVoiceUiMode("transcribing");
    showError("");

    try {
      if (!csrfToken) {
        const ready = await ensureSessionLoaded();
        if (!ready || !csrfToken) {
          showError("Unable to initialize secure voice session. Please refresh and try again.");
          return;
        }
      }

      const formData = new FormData();
      const baseMime = (blob.type || recordedMime || "audio/webm").split(";")[0].trim() || "audio/webm";
      const ext = baseMime.includes("ogg") ? "ogg" : baseMime.includes("mp4") ? "m4a" : "webm";
      formData.append("audio", blob, `voice_query.${ext}`);
      formData.append("language_hint", langSelect ? langSelect.value : "auto");

      const res = await fetch(transcribeUrl, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "X-CSRF-Token": csrfToken,
          Accept: "application/json",
        },
        body: formData,
      });

      let data = null;
      try {
        data = await res.json();
      } catch (_err) {
        data = null;
      }

      if (res.status === 403 && data && data.code === "csrf_invalid") {
        historyLoaded = false;
        await ensureSessionLoaded();
        showError("Chat security token refreshed. Please record again.");
        return;
      }

      if (!res.ok || !data || !data.ok || !data.transcript) {
        showError((data && data.error) || "Could not transcribe voice recording. Please try again.");
        return;
      }

      const existing = input.value.trim();
      const transcriptText = String(data.transcript).trim();
      input.value = existing ? `${existing} ${transcriptText}` : transcriptText;
      usedVoiceForNextSend = true;
      updateCharCounter();
    } catch (_err) {
      showError("Network interruption during voice transcription. Please try again.");
    } finally {
      isTranscribing = false;
      setVoiceUiMode("idle");
      if (!panel.hidden) {
        input.focus();
      }
    }
  }

  async function startVoiceRecording() {
    if (isRecording || isTranscribing || isSending) return;
    // Conversational interruption: stop chatbot playback before enabling mic
    stopAllSpeech();
    showError("");

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function" || typeof MediaRecorder === "undefined") {
      showError("Voice recording is unavailable in this browser or context.");
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
    } catch (err) {
      const name = err?.name || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        showError("Microphone access was denied. Allow microphone permissions in your browser to speak.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        showError("No microphone device was detected.");
      } else {
        showError("Unable to access your microphone right now.");
      }
      return;
    }

    const chosenMime = pickSupportedAudioMime();
    try {
      mediaRecorder = chosenMime ? new MediaRecorder(mediaStream, { mimeType: chosenMime }) : new MediaRecorder(mediaStream);
      recordedMime = mediaRecorder.mimeType || chosenMime || "audio/webm";
    } catch (_err) {
      releaseMediaHardware();
      showError("Audio recording codec is not supported in this browser.");
      return;
    }

    audioChunks = [];
    cancelRecordingRequested = false;
    isRecording = true;
    recordStartedAt = Date.now();
    if (voiceTimer) voiceTimer.textContent = "00:00";
    setVoiceUiMode("recording");

    try {
      const AudioCtxClass = window.AudioContext || window.webkitAudioContext;
      if (AudioCtxClass) {
        audioCtx = new AudioCtxClass();
        const source = audioCtx.createMediaStreamSource(mediaStream);
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 64;
        source.connect(analyser);
        startWaveformDrawing();
      }
    } catch (_e) {
      // Progressive enhancement only
    }

    mediaRecorder.addEventListener("dataavailable", (e) => {
      if (e.data && e.data.size > 0) {
        audioChunks.push(e.data);
      }
    });

    mediaRecorder.addEventListener("stop", async () => {
      const wasCancelled = cancelRecordingRequested;
      const chunksCopy = audioChunks.slice();
      const mimeCopy = recordedMime;
      isRecording = false;
      audioChunks = [];
      releaseMediaHardware();

      if (wasCancelled) {
        setVoiceUiMode("idle");
        if (!panel.hidden) input.focus();
        return;
      }

      const audioBlob = new Blob(chunksCopy, { type: mimeCopy || "audio/webm" });
      if (audioBlob.size < 128) {
        setVoiceUiMode("idle");
        showError("Recording was too short. Please speak clearly before stopping.");
        return;
      }
      await uploadAudioForTranscription(audioBlob);
    });

    mediaRecorder.start(200);
    timerIntervalId = setInterval(() => {
      const elapsed = (Date.now() - recordStartedAt) / 1000;
      if (voiceTimer) voiceTimer.textContent = formatDuration(elapsed);
      if (elapsed >= MAX_RECORD_SECONDS) {
        stopVoiceRecording(false);
      }
    }, 250);
  }

  function stopVoiceRecording(cancel) {
    if (!isRecording || !mediaRecorder) {
      releaseMediaHardware();
      isRecording = false;
      setVoiceUiMode("idle");
      return;
    }
    cancelRecordingRequested = Boolean(cancel);
    try {
      if (mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
      } else {
        releaseMediaHardware();
        isRecording = false;
        setVoiceUiMode("idle");
      }
    } catch (_err) {
      releaseMediaHardware();
      isRecording = false;
      setVoiceUiMode("idle");
    }
  }

  async function executeSafeNavigation(navObj, speechPromise) {
    if (!navObj || navObj.action !== "navigate" || typeof navObj.url !== "string") return;
    const url = navObj.url.trim();
    if (!url.startsWith("/") || url.startsWith("//")) return;
    sessionStorage.setItem(STATE_KEY, "1");

    if (speechPromise) {
      // Allow short navigation verbal acknowledgment without blocking or delaying navigation
      const cap = new Promise((resolve) => setTimeout(resolve, 2600));
      await Promise.race([speechPromise, cap]);
    } else {
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
    window.location.assign(url);
  }

  async function openPanel() {
    panel.hidden = false;
    launcher.hidden = true;
    launcher.setAttribute("aria-expanded", "true");
    sessionStorage.setItem(STATE_KEY, "1");
    await ensureSessionLoaded();
    updateCharCounter();
    scrollToBottom();
    input.focus();
  }

  function closePanel() {
    stopAllSpeech();
    if (isRecording) {
      stopVoiceRecording(true);
    }
    panel.hidden = true;
    launcher.hidden = false;
    launcher.setAttribute("aria-expanded", "false");
    sessionStorage.setItem(STATE_KEY, "0");
    launcher.focus();
  }

  async function sendMessage(rawText) {
    const clean = (rawText || "").trim();
    if (!clean || isSending || isRecording || isTranscribing) return;

    // Conversational interruption: cancel any active or queued speech first
    stopAllSpeech();
    showError("");

    const wasSpokenPrompt = usedVoiceForNextSend;
    usedVoiceForNextSend = false;

    if (!csrfToken) {
      const ready = await ensureSessionLoaded();
      if (!ready || !csrfToken) {
        showError("Unable to initialize chat session. Please refresh the page.");
        return;
      }
    }

    if (welcomeBox) {
      welcomeBox.hidden = true;
    }
    const userBubble = appendMessageBubble("user", clean, null);
    input.value = "";
    updateCharCounter();
    setSendingState(true);

    try {
      const res = await fetch(messageUrl, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken,
          Accept: "application/json",
        },
        body: JSON.stringify({
          message: clean,
          language_hint: langSelect ? langSelect.value : "auto",
          page_context: {
            path: window.location.pathname,
            title: document.title,
          },
        }),
      });

      let data = null;
      try {
        data = await res.json();
      } catch (_parseErr) {
        data = null;
      }

      if (res.status === 403 && data && data.code === "csrf_invalid") {
        historyLoaded = false;
        await ensureSessionLoaded();
        userBubble.remove();
        if (welcomeBox && !messagesBox.querySelector(".dx-msg")) {
          welcomeBox.hidden = false;
        }
        input.value = clean;
        updateCharCounter();
        showError("Your chat security token refreshed. Please send your message again.");
        return;
      }

      if (!res.ok || !data || !data.ok || !data.reply) {
        userBubble.remove();
        if (welcomeBox && !messagesBox.querySelector(".dx-msg")) {
          welcomeBox.hidden = false;
        }
        input.value = clean;
        updateCharCounter();
        showError((data && data.error) || "Unable to get a reply right now. Please try again.");
        return;
      }

      const botEl = appendMessageBubble(
        "assistant",
        data.reply.content,
        data.reply.timestamp,
        data.navigation || null
      );

      let speechPromise = null;
      const shouldSpeak = voiceEnabled || (wasSpokenPrompt && sessionStorage.getItem(VOICE_KEY) !== "0");
      if (shouldSpeak && botEl && botEl._dxAudioState) {
        speechPromise = speakAssistantMessage(botEl._dxAudioState, data.reply.content, { isAuto: true });
      }

      if (data.navigation) {
        executeSafeNavigation(data.navigation, speechPromise);
      }
    } catch (_err) {
      userBubble.remove();
      if (welcomeBox && !messagesBox.querySelector(".dx-msg")) {
        welcomeBox.hidden = false;
      }
      input.value = clean;
      updateCharCounter();
      showError("Network connection interrupted. Please try sending again.");
    } finally {
      setSendingState(false);
      if (!panel.hidden) {
        input.focus();
      }
    }
  }

  async function clearConversation() {
    if (isSending || isRecording || isTranscribing) return;
    stopAllSpeech();
    audioSegmentCache.clear();
    while (createdBlobUrls.length) {
      try {
        URL.revokeObjectURL(createdBlobUrls.pop());
      } catch (_e) {
        // Ignore cleanup errors
      }
    }
    showError("");
    if (!csrfToken) {
      await ensureSessionLoaded();
    }
    try {
      const res = await fetch(clearUrl, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken,
          Accept: "application/json",
        },
        body: "{}",
      });
      if (res.ok) {
        renderFullHistory([]);
      } else {
        showError("Could not clear conversation. Please refresh and try again.");
      }
    } catch (_err) {
      showError("Network error while clearing conversation.");
    }
  }

  launcher.addEventListener("click", () => {
    openPanel();
  });

  minBtn?.addEventListener("click", closePanel);
  closeBtn?.addEventListener("click", closePanel);
  clearBtn?.addEventListener("click", clearConversation);
  micBtn?.addEventListener("click", startVoiceRecording);
  voiceCancelBtn?.addEventListener("click", () => stopVoiceRecording(true));
  voiceStopBtn?.addEventListener("click", () => stopVoiceRecording(false));
  speakPauseBtn?.addEventListener("click", togglePauseResume);
  speakStopBtn?.addEventListener("click", stopAllSpeech);

  window.addEventListener("pagehide", () => {
    stopAllSpeech();
    if (isRecording) {
      stopVoiceRecording(true);
    } else {
      releaseMediaHardware();
    }
    while (createdBlobUrls.length) {
      try {
        URL.revokeObjectURL(createdBlobUrls.pop());
      } catch (_e) {
        // Ignore cleanup errors
      }
    }
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(input.value);
  });

  input.addEventListener("input", updateCharCounter);

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input.value);
    }
  });

  panel.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      if (isRecording) {
        stopVoiceRecording(true);
      } else if (currentAudio) {
        stopAllSpeech();
      } else {
        closePanel();
      }
    }
  });

  starterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.dataset.prompt || btn.textContent || "";
      sendMessage(prompt);
    });
  });

  if (sessionStorage.getItem(STATE_KEY) === "1") {
    openPanel();
  }
}