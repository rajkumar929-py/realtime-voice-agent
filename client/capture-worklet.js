// AudioWorklet: microphone audio at the browser's context rate -> 16 kHz int16
// frames of exactly 512 samples (what the server + Silero VAD expect).
//
// This runs on the dedicated audio thread, so our framing/resampling is never
// disturbed by main-thread work (rendering, network) — capture timing stays steady.
const TARGET_RATE = 16000;
const FRAME = 512;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / TARGET_RATE; // input samples consumed per output sample
    this.pos = 0;   // fractional read position within the current input block
    this.prev = 0;  // last sample of the previous block (for interpolation across blocks)
    this.frame = new Int16Array(FRAME);
    this.n = 0;
  }

  // Append one resampled sample; ship a frame once we have 512 of them.
  push(v) {
    const s = Math.max(-1, Math.min(1, v));
    this.frame[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff; // float [-1,1] -> int16
    if (this.n === FRAME) {
      // Transfer the buffer (zero-copy) to the main thread, which sends it on the socket.
      this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
      this.frame = new Int16Array(FRAME);
      this.n = 0;
    }
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true; // no input this block
    if (this.step === 1) { // browser already gave us 16 kHz: no resampling needed
      for (let i = 0; i < ch.length; i++) this.push(ch[i]);
      return true;
    }
    // Linear-interpolation downsampler. Read position -1 refers to `prev`.
    while (this.pos < ch.length) {
      const i = Math.floor(this.pos);
      const f = this.pos - i;
      const a = i === 0 ? this.prev : ch[i - 1];
      const b = ch[i];
      this.push(a + (b - a) * f);
      this.pos += this.step;
    }
    this.pos -= ch.length;
    this.prev = ch[ch.length - 1];
    return true; // keep the processor alive
  }
}

registerProcessor("capture-processor", CaptureProcessor);
