(() => {
  const $ = (id) => document.getElementById(id);
  const SPEECH_LANG = { en: "en-IN", hi: "hi-IN", pa: "pa-IN" };
  let imageB64 = null;

  // ---- photo: downscale in the browser to keep uploads small ----
  $("photo").addEventListener("change", (e) => {
    const file = e.target.files[0];
    imageB64 = null;
    $("preview").hidden = true;
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, 1024 / Math.max(img.width, img.height));
      const c = document.createElement("canvas");
      c.width = Math.round(img.width * scale);
      c.height = Math.round(img.height * scale);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL("image/jpeg", 0.85);
      imageB64 = dataUrl.split(",")[1];
      $("preview").src = dataUrl;
      $("preview").hidden = false;
      URL.revokeObjectURL(url);
    };
    img.onerror = () => setStatus("Could not read that image.", true);
    img.src = url;
  });

  // ---- voice input (Web Speech API: Chrome/Edge/Android; not Firefox) ----
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = null;
  if (!SR) {
    $("mic").disabled = true;
    $("mic").title = "Voice input is not supported in this browser";
  }
  $("mic").addEventListener("click", () => {
    if (!SR) return;
    if (rec) { rec.stop(); return; }
    rec = new SR();
    rec.lang = SPEECH_LANG[$("lang").value];
    rec.interimResults = false;
    rec.onresult = (ev) => { $("question").value = ev.results[0][0].transcript; };
    rec.onerror = () => setStatus("Voice input failed. Please type instead.", true);
    rec.onend = () => { rec = null; $("mic").classList.remove("on"); };
    rec.start();
    $("mic").classList.add("on");
  });

  // ---- geolocation ----
  $("geo").addEventListener("click", () => {
    if (!navigator.geolocation) return setStatus("Geolocation not supported.", true);
    navigator.geolocation.getCurrentPosition(
      (p) => { $("lat").value = p.coords.latitude.toFixed(5); $("lon").value = p.coords.longitude.toFixed(5); },
      () => setStatus("Could not get location. Enter coordinates manually.", true)
    );
  });

  function setStatus(msg, isErr = false) {
    $("status").textContent = msg;
    $("status").className = isErr ? "err" : "";
  }

  // ---- submit ----
  $("go").addEventListener("click", async () => {
    const question = $("question").value.trim();
    if (!question && !imageB64) return setStatus("Type a question or add a photo.", true);
    const lat = $("lat").value, lon = $("lon").value;
    const body = {
      question, language: $("lang").value, image_base64: imageB64,
      lat: lat === "" ? null : Number(lat), lon: lon === "" ? null : Number(lon),
    };
    $("go").disabled = true;
    setStatus("Analysing…");
    try {
      const res = await fetch("/api/advise", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Invalid request");
      render(data);
      setStatus("");
    } catch (err) {
      setStatus(err.message || "Something went wrong.", true);
    } finally {
      $("go").disabled = false;
    }
  });

  function render(d) {
    $("result").hidden = false;
    $("answer").textContent = d.answer;
    $("disclaimer").textContent = d.disclaimer;

    $("diagBox").hidden = !d.diagnosis;
    if (d.diagnosis) {
      const g = d.diagnosis;
      let txt = `${g.label} (confidence ${Math.round((g.confidence || 0) * 100)}%, method: ${g.method})`;
      if (g.method === "color-heuristic") txt += " – colour-based screening only, not a diagnosis.";
      if (g.note) txt += " " + g.note;
      $("diag").textContent = txt;
    }

    $("ndviBox").hidden = !d.ndvi;
    if (d.ndvi) {
      drawChart(d.ndvi.series);
      $("ndviMeta").textContent =
        `Latest ${d.ndvi.latest} · ${d.ndvi.status} · ${d.ndvi.trend} · source: ${d.ndvi.source}` +
        (d.ndvi.source === "simulated-demo" ? " (demo data – not a real satellite reading)" : "");
    }

    const ul = $("sources");
    ul.replaceChildren();
    d.sources.forEach((s) => {
      const li = document.createElement("li");
      li.textContent = `${s.title} (match ${s.score}) – ${s.source}`;
      ul.appendChild(li);
    });
    $("result").scrollIntoView({ behavior: "smooth" });
  }

  // ---- tiny dependency-free line chart ----
  function drawChart(series) {
    const c = $("chart"), ctx = c.getContext("2d");
    const W = c.width, H = c.height, pad = 32;
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--muted").trim(), accent = css.getPropertyValue("--accent").trim();
    ctx.clearRect(0, 0, W, H);
    ctx.font = "12px sans-serif"; ctx.fillStyle = ink; ctx.strokeStyle = ink; ctx.lineWidth = 1;
    for (let v = 0; v <= 1.0001; v += 0.25) {
      const y = H - pad - v * (H - 2 * pad);
      ctx.globalAlpha = 0.25; ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 8, y); ctx.stroke();
      ctx.globalAlpha = 1; ctx.fillText(v.toFixed(2), 2, y + 4);
    }
    const n = series.length, x = (i) => pad + (i * (W - pad - 12)) / Math.max(1, n - 1);
    const y = (v) => H - pad - Math.min(1, Math.max(0, v)) * (H - 2 * pad);
    ctx.strokeStyle = accent; ctx.lineWidth = 2.5; ctx.beginPath();
    series.forEach((p, i) => (i ? ctx.lineTo(x(i), y(p.ndvi)) : ctx.moveTo(x(i), y(p.ndvi))));
    ctx.stroke();
    ctx.fillStyle = accent;
    series.forEach((p, i) => { ctx.beginPath(); ctx.arc(x(i), y(p.ndvi), 3, 0, 7); ctx.fill(); });
    ctx.fillStyle = ink;
    ctx.fillText(series[0].date, pad, H - 8);
    ctx.fillText(series[n - 1].date, W - 80, H - 8);
  }

  // ---- text to speech ----
  // Use a browser voice when the device has one for the language; otherwise
  // (common for Punjabi) fall back to server-generated audio from /api/tts.
  const hasVoice = (code) =>
    "speechSynthesis" in window &&
    speechSynthesis.getVoices().some((v) => v.lang.toLowerCase().startsWith(code));

  let audioEl = null;
  function stopSpeech() {
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    if (audioEl) { audioEl.pause(); audioEl = null; }
  }

  $("speak").addEventListener("click", async () => {
    const lang = $("lang").value;
    const text = $("answer").textContent;
    if (!text) return;
    stopSpeech();
    if (hasVoice(lang)) {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = SPEECH_LANG[lang];
      speechSynthesis.speak(u);
      return;
    }
    $("speak").disabled = true;
    setStatus("Preparing audio…");
    try {
      const res = await fetch("/api/tts", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.slice(0, 3000), language: lang }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Audio is unavailable right now.");
      }
      const url = URL.createObjectURL(await res.blob());
      audioEl = new Audio(url);
      audioEl.onended = () => URL.revokeObjectURL(url);
      await audioEl.play();
      setStatus("");
    } catch (err) {
      setStatus(err.message || "Could not play audio.", true);
    } finally {
      $("speak").disabled = false;
    }
  });
})();
