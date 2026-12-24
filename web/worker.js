/* The receiver's thread: loads the Rust module and passes things between it
   and the page. Sound goes in as numbers, events come out as plain objects. */
let rx, MODES = {}, list = [], job = 0, reel = 0;

const bytes = (i = 0) => new Uint8Array(rx.memory.buffer, rx.data(i), rx.data_len(i)).slice();
function hand(data) {                              // room first: making it can move the module's memory
  const b = new Uint8Array(data.buffer, data.byteOffset, data.byteLength), to = rx.input(b.length); new Uint8Array(rx.memory.buffer, to, b.length).set(b);
}
const at = (id) => list.findIndex((m) => m.id === id);
const NAMES = [, "vis", "begin", "rows", "sync", "end", "band"];

function told() {
  for (let kind; (kind = rx.next());) {
    const n = (i) => rx.number(i), e = { type: NAMES[kind], job }, give = [], take = (i) => { const b = bytes(i); give.push(b.buffer); return b; };
    if (kind === 1) { const m = list[n(1)]; Object.assign(e, { code: n(0), known: !!m, mode: m?.name ?? null }); }
    else if (kind === 2) { const m = list[n(0)]; Object.assign(e, { id: m.id, mode: m.name, vis: m.vis, w: m.w, h: m.h, seconds: m.seconds, joined: !!n(1), offset: n(2) }); }
    else if (kind === 3) { const data = take(0); Object.assign(e, { y: n(0), rows: n(1), w: data.length / 4 / n(1), data }); }
    else if (kind === 4) Object.assign(e, { line: n(0), lines: n(1), offset: n(2), ppm: n(3), snr: n(4), left: n(5) });
    else if (kind === 5) {
      const m = list[n(1)]; e.data = null;
      if (n(0)) Object.assign(e, { id: m.id, mode: m.name, w: m.w, h: m.h, rows: n(2), complete: !!n(3), joined: !!n(4), offset: n(5), data: take(0), tidy: take(1), mended: rx.data_len(2) ? take(2) : null });
    } else if (kind === 6) Object.assign(e, { level: n(0), col: take(0) });
    postMessage(e, give);
  }
}
function hear(samples, rate) { hand(samples); rx.push(rate); told(); }
function sing(id, rgba, rate, offset = 0, ppm = 0) { hand(rgba); rx.sing(at(id), rate, offset, ppm); return new Float32Array(bytes().buffer); }

/* A recording or the demo: in pieces, so that Stop is heard in between. */
function play(audio, rate, speed, mine) {
  const mineReel = ++reel, piece = Math.round(rate / 5), began = performance.now(); let done = 0;
  const more = () => {
    if (mine !== job || mineReel !== reel) return;
    const due = speed ? (performance.now() - began) / 1000 * speed * rate : Infinity, until = performance.now() + 60;
    while (done < audio.length && done < due && performance.now() < until) { hear(audio.subarray(done, done + piece), rate); done += piece; }
    postMessage({ type: "progress", at: Math.min(1, done / audio.length), job });
    if (done < audio.length) setTimeout(more, speed ? 30 : 0);
    else { rx.finish(); told(); postMessage({ type: "done", job }); }
  };
  more();
}
function demo(id, rgba) {                          // off tune, with a clock that errs, fading and noise
  const rate = 12000, x = sing(id, rgba, rate, 38, 140), y = new Float32Array(x.length + 2 * rate);
  for (let i = 0; i < y.length; i++) {
    const s = i - rate, a = s >= 0 && s < x.length ? x[s] * (0.72 + 0.28 * Math.sin(s / rate * 0.9)) : 0;
    y[i] = 0.2 * (a + 0.3 * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.2832 * Math.random()));
  }
  return [y, rate];
}

function on({ data: d }) {
  if (d.job !== undefined && d.do !== "audio") job = d.job;
  if (d.do === "audio") { if (d.job === job) hear(d.samples, d.rate); return; }
  if (d.do === "sing") { const audio = sing(d.id, d.rgba, d.rate); postMessage({ type: "song", no: d.no, audio }, [audio.buffer]); return; }
  if (d.do === "open") { reel++; rx.reset(); }
  else if (d.do === "stop") { reel++; rx.finish(); told(); postMessage({ type: "done", job }); }
  else if (d.do === "choose") rx.choose(at(d.id));
  else if (d.do === "finish") rx.finish();
  else if (d.do === "start") { if (!rx.start()) postMessage({ type: "early", job }); }
  else if (d.do === "file") { rx.reset(); told(); play(d.samples, d.rate, 0, job); }
  else if (d.do === "demo") { rx.reset(); told(); play(...demo(d.id, d.rgba), 8, job); }
  told();
}

try {
  const from = (name) => fetch(new URL(name, import.meta.url));
  const { instance } = await WebAssembly.instantiate(await (await from("postcard.wasm")).arrayBuffer());
  rx = instance.exports; rx.modes(); list = JSON.parse(new TextDecoder().decode(bytes())); for (const m of list) MODES[m.id] = m;
  onmessage = on; postMessage({ type: "ready", modes: MODES });
  // The network, if there is one: cards are cleaned without it.
  const net = await from("postcard.net"); if (net.ok) { hand(new Uint8Array(await net.arrayBuffer())); rx.network(); }
} catch (e) { postMessage({ type: "failed", why: e.message }); }
