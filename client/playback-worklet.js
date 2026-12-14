// AudioWorklet: plays queued TTS audio on the audio thread. The server streams audio
// in small packets; we queue them and emit a steady stream, posting "started" the
// instant the first sample actually leaves (that's how the client measures the TTFAB
// the user truly hears).
//
// Barge-in (Phase 4) is handled here because the audio thread reacts on the very next
// 128-sample render quantum (< 3 ms): "pause" goes silent but keeps the queue (a
// suspected interruption), "resume" continues from the same spot (false alarm), "flush"
// drops everything (interruption confirmed).
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;      // read position within queue[0]
    this.playing = false;
    this.paused = false;
    this.port.onmessage = (e) => {
      const t = e.data.type;
      if (t === "push") this.queue.push(e.data.samples);
      else if (t === "pause") this.paused = true;
      else if (t === "resume") this.paused = false;
      else if (t === "flush") {
        this.paused = false;
        this.queue = [];
        this.offset = 0;
        this.playing = false;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (this.paused) { out.fill(0); return true; }   // silent, but keep the queue for resume
    let i = 0;
    while (i < out.length && this.queue.length) {
      const buf = this.queue[0];
      const n = Math.min(out.length - i, buf.length - this.offset);
      out.set(buf.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset === buf.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    out.fill(0, i);                        // pad the rest of the quantum with silence
    if (i > 0 && !this.playing) {
      this.playing = true;
      this.port.postMessage({ type: "started" });   // first sample out = heard TTFAB
    } else if (i === 0 && this.playing) {
      this.playing = false;
      this.port.postMessage({ type: "drained" });
    }
    return true;
  }
}

registerProcessor("playback-processor", PlaybackProcessor);
