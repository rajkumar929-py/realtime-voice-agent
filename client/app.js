// Browser client (Phase 1): stream mic + webcam to the server over one WebSocket,
// and visualize what the server's VAD reports back. Binary wire format: see
// server/protocol.py. Later phases add playback, transcripts and barge-in here.

const Kind = { AUDIO_IN: 1, VIDEO_IN: 2, AUDIO_OUT: 3 };
const HEADER = 13;
const VIDEO_WIDTH = 448;                     // downscale width; we never ship more pixels than needed
const VIDEO_BACKPRESSURE_BYTES = 256 * 1024; // if the socket backs up, skip VIDEO (never audio)

const $ = (id) => document.getElementById(id);

// --------------------------------------------------------------------- transport
// Owns the WebSocket: JSON for control, binary for media, auto-reconnect with backoff.
class Transport {
  constructor(url, handlers) {
    this.url = url;
    this.handlers = handlers;
    this.ws = null;
    this.seq = {};        // per-kind outgoing sequence counters
    this.retry = 0;
    this.wanted = false;  // did the user ask to be connected? (drives reconnect)
  }

  open() {
    this.wanted = true;
    this.handlers.status("wait", "connecting");
    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.retry = 0;
      this.seq = {};
      this.send({ type: "hello" });            // ask the server to introduce itself
      this.handlers.status("on", "connected");
    };
    ws.onmessage = (e) => {
      if (typeof e.data === "string") this.handlers.message(JSON.parse(e.data));
      else this.handlers.binary(e.data);     // AUDIO_OUT packets (Phase 3)
    };
    ws.onclose = () => {
      this.handlers.status("off", "disconnected");
      if (!this.wanted) return;
      const delay = Math.min(5000, 250 * 2 ** this.retry++); // exponential backoff
      this.handlers.status("wait", `reconnecting in ${delay} ms`);
      setTimeout(() => this.wanted && this.open(), delay);
    };
    this.ws = ws;
  }

  close() { this.wanted = false; this.ws?.close(); }
  get ready() { return this.ws?.readyState === WebSocket.OPEN; }
  send(obj) { if (this.ready) this.ws.send(JSON.stringify(obj)); }

  // Frame a binary packet: [kind:u8][seq:u32 LE][client_ts:f64 LE][payload]. Must
  // match server/protocol.py byte-for-byte. Returns the seq, or -1 if not connected.
  sendPacket(kind, payload) {
    if (!this.ready) return -1;
    const seq = (this.seq[kind] = (this.seq[kind] ?? -1) + 1);
    const buf = new Uint8Array(HEADER + payload.byteLength);
    const dv = new DataView(buf.buffer);
    dv.setUint8(0, kind);
    dv.setUint32(1, seq >>> 0, true);          // little-endian
    dv.setFloat64(5, performance.now(), true); // when we sent it -> server measures latency
    buf.set(new Uint8Array(payload), HEADER);
    this.ws.send(buf);
    return seq;
  }
}

// --------------------------------------------------------------------- capture
// Mic -> 16 kHz int16 frames (via the worklet); webcam -> periodic JPEG frames.
class Capture {
  constructor(transport) {
    this.t = transport;
    this.stream = null;
    this.ctx = null;
    this.videoTimer = null;
    this.canvas = document.createElement("canvas");
    this.sent = new Map(); // video seq -> object URL, so we can display the frames the server keeps
  }

  frameUrl(seq) { return this.sent.get(seq); }

  async start(videoEl, fps) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
    videoEl.srcObject = this.stream;

    // Prefer a 16 kHz context so the worklet can skip resampling; fall back if refused.
    try { this.ctx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" }); }
    catch { this.ctx = new AudioContext({ latencyHint: "interactive" }); }
    await this.ctx.audioWorklet.addModule("capture-worklet.js");
    const src = this.ctx.createMediaStreamSource(this.stream);
    const node = new AudioWorkletNode(this.ctx, "capture-processor");
    node.port.onmessage = (e) => this.t.sendPacket(Kind.AUDIO_IN, e.data);
    src.connect(node); // deliberately NOT connected to destination: never play the mic back

    this.setFps(videoEl, fps);
    return this.ctx.sampleRate;
  }

  setFps(videoEl, fps) {
    clearInterval(this.videoTimer);
    if (!this.stream || fps <= 0) return;
    this.videoTimer = setInterval(() => this.grabFrame(videoEl), 1000 / fps);
  }

  grabFrame(videoEl) {
    if (!this.t.ready || !videoEl.videoWidth) return;
    if (this.t.ws.bufferedAmount > VIDEO_BACKPRESSURE_BYTES) return; // let audio win the pipe
    const scale = VIDEO_WIDTH / videoEl.videoWidth;
    this.canvas.width = VIDEO_WIDTH;
    this.canvas.height = Math.round(videoEl.videoHeight * scale);
    this.canvas.getContext("2d").drawImage(videoEl, 0, 0, this.canvas.width, this.canvas.height);
    this.canvas.toBlob(async (blob) => {
      if (!blob) return;
      const seq = this.t.sendPacket(Kind.VIDEO_IN, await blob.arrayBuffer());
      if (seq < 0) return;
      if (seq === 0) this.sent.clear();                 // reconnected: seq restarted
      this.sent.set(seq, URL.createObjectURL(blob));
      while (this.sent.size > 160) {                     // keep ~40 s of frames
        const [old, url] = this.sent.entries().next().value;
        URL.revokeObjectURL(url);
        this.sent.delete(old);
      }
    }, "image/jpeg", 0.7);
  }

  stop() {
    clearInterval(this.videoTimer);
    this.stream?.getTracks().forEach((tr) => tr.stop());
    this.ctx?.close();
    this.stream = this.ctx = null;
  }
}

// --------------------------------------------------------------------- playback
// Plays the AUDIO_OUT packets the server streams back, via the playback worklet.
class Player {
  constructor(onEvent) { this.ctx = null; this.node = null; this.onEvent = onEvent; }

  async init(sampleRate) {
    if (this.ctx && this.ctx.sampleRate === sampleRate) return;
    await this.close();
    // Created after a Start click, so the page already has user activation for audio.
    this.ctx = new AudioContext({ sampleRate, latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule("playback-worklet.js");
    this.node = new AudioWorkletNode(this.ctx, "playback-processor");
    this.node.port.onmessage = (e) => this.onEvent(e.data);
    this.node.connect(this.ctx.destination);
    await this.ctx.resume();
  }

  push(int16Buffer) {
    if (!this.node) return;
    const pcm = new Int16Array(int16Buffer);
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;   // int16 -> float [-1,1]
    this.node.port.postMessage({ type: "push", samples: f }, [f.buffer]);
  }

  // Barge-in: these reach the audio thread within one render quantum (< 3 ms).
  pause() { this.node?.port.postMessage({ type: "pause" }); }
  resume() { this.node?.port.postMessage({ type: "resume" }); }
  flush() { this.node?.port.postMessage({ type: "flush" }); }

  // Time from "first sample emitted" in the worklet to sound actually leaving the speaker.
  get outputLatencyMs() {
    return this.ctx ? ((this.ctx.outputLatency || 0) + (this.ctx.baseLatency || 0)) * 1000 : 0;
  }

  async close() { await this.ctx?.close(); this.ctx = this.node = null; }
}

// --------------------------------------------------------------------- UI
const ui = {
  status(cls, text) { $("conn").className = `pill ${cls}`; $("conn").textContent = text; },
  stats: {},
  setStat(k, v) {
    this.stats[k] = v;
    $("stats").innerHTML = Object.entries(this.stats)
      .map(([key, val]) => `<dt>${key}</dt><dd>${val}</dd>`).join("");
  },
  log(cls, text) {
    const li = document.createElement("li");
    li.className = cls;
    li.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
    $("log").prepend(li);
    while ($("log").children.length > 200) $("log").lastChild.remove();
  },
  speaking(on) {
    $("speaking").className = on ? "speaking on" : "speaking";
    $("speaking").textContent = on ? "speech detected" : "listening";
    $("meter-bar").className = on ? "on" : "";
  },
};

// Conversation view: one entry per turn, filled in as events arrive.
const chat = {
  entries: new Map(),
  entry(turn) {
    if (!this.entries.has(turn)) {
      const el = document.createElement("div");
      el.className = "turn";
      el.innerHTML = `<p class="user"></p><p class="bot"></p><p class="timing"></p>`;
      $("chat").prepend(el);
      this.entries.set(turn, el);
    }
    return this.entries.get(turn);
  },
};

// Client-side TTFAB: the true end of speech (client clock) -> first sample played.
let speechEndClientTs = null;
let awaitingAudio = false;

function onPlayback(e) {
  if (e.type === "started" && awaitingAudio && speechEndClientTs !== null) {
    awaitingAudio = false;
    const ttfab = performance.now() - speechEndClientTs + player.outputLatencyMs;
    ui.setStat("TTFAB (heard, last)", `${ttfab.toFixed(0)} ms`);
    ui.log("start", `playback started — TTFAB ${ttfab.toFixed(0)} ms (as heard)`);
  }
}

function onMessage(m) {
  switch (m.type) {
    case "ready":
      ui.log("", `session ${m.session} ready (${m.sample_rate} Hz, ${m.frame_samples}-sample frames)`);
      if (m.models) {
        ui.setStat("models", `${m.models.asr} · ${m.models.vlm} · ${m.models.tts}`);
        player.init(m.models.tts_sample_rate).catch((e) => ui.log("", `audio output error: ${e.message}`));
      }
      break;
    case "vad_level":
      $("meter-bar").style.width = `${Math.round(m.p * 100)}%`;
      ui.speaking(m.speech);
      break;
    case "speech_start":
      ui.speaking(true);
      ui.log("start", `speech_start @${m.stream_ms} ms (decided +${m.detection_delay_ms} ms, ` +
        `round trip ${(performance.now() - m.frame_client_ts).toFixed(0)} ms)`);
      break;
    case "speech_end":
      ui.speaking(false);
      ui.log("end", `speech_end @${m.stream_ms} ms, utterance ${(m.utterance_ms / 1000).toFixed(2)} s, ` +
        `endpoint delay ${m.detection_delay_ms} ms${m.forced ? " (forced)" : ""}`);
      speechEndClientTs = m.frame_client_ts - m.detection_delay_ms;  // true end of speech
      awaitingAudio = true;
      break;
    case "keyframe": {
      const url = capture.frameUrl(m.seq);
      if (url) {
        const fig = document.createElement("figure");
        fig.innerHTML = `<img src="${url}"><figcaption>#${m.seq} ${m.reason}</figcaption>`;
        $("keyframes").prepend(fig);
        while ($("keyframes").children.length > 8) $("keyframes").lastChild.remove();
      }
      const pct = m.seen ? (100 * m.kept / m.seen).toFixed(1) : "0";
      ui.setStat("keyframes kept", `${m.kept} of ${m.seen} frames (${pct}%)`);
      ui.log("", `keyframe #${m.seq} (${m.reason}) — kept ${m.kept} of ${m.seen}`);
      break;
    }
    case "transcript_final":
      chat.entry(m.turn).querySelector(".user").textContent = `you: ${m.text}`;
      break;
    case "assistant_delta":
      chat.entry(m.turn).querySelector(".bot").textContent += m.text;  // live, token by token
      break;
    case "turn_audio_start":
      ui.setStat("TTFAB (server, last)", `${m.ttfab_ms} ms`);
      break;
    case "turn_end": {
      const t = m.timings, f = (k) => (k in t ? t[k] : "–");
      chat.entry(m.turn).querySelector(".bot").textContent = m.text;   // final clean text
      chat.entry(m.turn).querySelector(".timing").textContent =
        `endpoint ${f("vad_end")} · asr ${f("asr_done")} · 1st token ${f("llm_first_token")} · ` +
        `1st audio ${f("first_audio")} ms`;
      break;
    }
    case "turn_skipped":
    case "turn_error":
      awaitingAudio = false;
      break;
    case "playback_pause":                   // barge-in suspected: go silent, keep the queue
      player.pause();
      break;
    case "playback_resume":                  // false alarm: carry on
      player.resume();
      break;
    case "playback_flush":                   // barge-in confirmed: drop the rest of the reply
      player.flush();
      awaitingAudio = false;
      ui.log("end", "barge-in — playback cut");
      break;
    case "pong": {
      const rtt = performance.now() - m.t;
      ui.setStat("round trip", `${rtt.toFixed(0)} ms`);
      break;
    }
    case "stats":
      ui.setStat("audio frames/s", `${m.audio_fps} (realtime ${m.audio_realtime_fps})`);
      ui.setStat("video frames/s", m.video_fps);
      ui.setStat("server audio queue", m.audio_queue);
      ui.setStat("vad infer (avg)", `${m.vad_infer_ms} ms`);
      ui.setStat("gaps / gap frames", `${m.audio_gaps} / ${m.audio_gap_frames}`);
      ui.setStat("audio backpressure", m.audio_backpressure);
      ui.setStat("dropped video", m.video_dropped);
      ui.setStat("utterances", m.utterances);
      break;
  }
}

// --------------------------------------------------------------------- wiring
const wsUrl = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
const player = new Player(onPlayback);
const transport = new Transport(wsUrl, {
  status: ui.status,
  message: onMessage,
  binary: (buf) => {
    if (new DataView(buf).getUint8(0) === Kind.AUDIO_OUT) player.push(buf.slice(HEADER));
  },
});
const capture = new Capture(transport);
let pingTimer = null;

$("start").onclick = async () => {
  $("start").disabled = true;
  try {
    transport.open();
    const rate = await capture.start($("preview"), Number($("fps").value));
    ui.setStat("mic context rate", `${rate} Hz`);
    pingTimer = setInterval(() => transport.send({ type: "ping", t: performance.now() }), 2000);
    $("stop").disabled = false;
  } catch (e) {
    ui.log("", `error: ${e.message}`);
    transport.close();
    $("start").disabled = false;
  }
};

$("stop").onclick = () => {
  clearInterval(pingTimer);
  capture.stop();
  player.close();
  transport.close();
  ui.speaking(false);
  $("stop").disabled = true;
  $("start").disabled = false;
};

$("fps").onchange = () => capture.setFps($("preview"), Number($("fps").value));
