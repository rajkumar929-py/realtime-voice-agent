// AudioWorklet: plays queued TTS audio on the audio thread. The server streams audio
// in small packets; we queue them and emit a steady stream, posting "started" the
// instant the first sample actually leaves (that's how the client measures the TTFAB
// the user truly hears). Phase 4 adds pause/flush here for barge-in.
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;      // read position within queue[0]
    this.playing = false;
    this.port.onmessage = (e) => {
      if (e.data.type === "push") this.queue.push(e.data.samples);
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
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
