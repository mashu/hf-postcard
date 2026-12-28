const $ = (id) => document.getElementById(id);
const keep = { get(k) { try { return localStorage.getItem("postcard." + k); } catch { return null; } }, set(k, v) { try { localStorage.setItem("postcard." + k, v); } catch { /* nowhere to keep it */ } } };

/* ---- the receiver: Rust, as WebAssembly, on a thread of its own ---- */
const engine = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
const MODES = await new Promise((ready, no) => { engine.onmessage = ({ data }) => data.type === "ready" ? ready(data.modes) : no(new Error(data.why)); engine.onerror = no; })
  .catch((e) => { $("says").textContent = `The receiver couldn't be started in this browser: ${e.message || "WebAssembly didn't load"}`; $("says").classList.add("problem"); throw e; });
/* A picture as audio, made on that thread. */
const songs = new Map(); let songNo = 0;
const sing = (id, rgba, rate) => new Promise((done) => { songs.set(++songNo, done); engine.postMessage({ do: "sing", no: songNo, id, rgba, rate }); });

const runs = new Map();                            // where each run's sound came from
let run = 0, live = false, close = null, picture = null, demoing = false, lastBlock = 0;
engine.onerror = (e) => { say(`The decoder stopped: ${e.message}. Reload the page.`, true); };
engine.onmessage = ({ data: e }) => {
  if (e.type === "song") { songs.get(e.no)?.(e.audio); songs.delete(e.no); return; }
  if (e.type === "changed") { coming.clear(); if (both?.more) { both.more = false; stages("views", both.views.map(([n]) => n), both.at, swap); } return; } // the network: what the one before was still to enhance is not any more
  if (e.type === "own") { own = { name: "", kind: kindOf(e.bytes), bytes: e.bytes }; return using === "~" ? useNet(using) : listNets(); } if (e.type === "nonet") { useNet(""); return say(NOT(e.name), true); }
  if (e.job !== run && e.type !== "end" && e.type !== "enhanced") return;
  (heard[e.type] ?? (() => {}))(e);
};
const say = (text, problem = false) => { $("says").textContent = text; $("says").classList.toggle("problem", problem); };
function state(is, text) { $("state").dataset.is = is; $("state").lastElementChild.textContent = text; }

/* ---- the card ---- */
let rowsIn = 0;                                    // rows drawn so far: the glow is of those
const card = $("card"), pen = card.getContext("2d"), aura = $("aura").getContext("2d"); aura.imageSmoothingQuality = "high";
const clock = (s) => { const t = Math.round(s); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
const signed = (n) => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n);
const heard = {
  vis(e) { say(e.known ? "" : `A card is being sent in a mode this receiver doesn't know (code ${e.code}).`); },
  begin(e) {
    picture = e; rowsIn = 0; both = null; $("look1").hidden = true; card.width = e.w; card.height = e.h; pen.fillStyle = "#06070b"; pen.fillRect(0, 0, e.w, e.h);
    $("frame").style.setProperty("--shape", `${e.w} / ${e.h}`); $("frame").style.width = `min(100%, ${100 * (e.w / e.h) * 0.75}%)`;
    $("frame").hidden = false; $("beam").hidden = false; $("beam").style.top = 0; $("idle").hidden = true;
    $("corner").hidden = !demoing && !e.joined; $("chip").textContent = demoing ? "Demo" : "Joined part-way";
    $("mode").textContent = e.mode; $("sub").textContent = e.joined ? "Recognised by the rhythm of its lines" : `Recognised by its code, ${e.vis}`;
    $("left").textContent = clock(e.seconds); marks(e.offset); state("card", "Receiving a card"); say("");
    $("force").textContent = "Finish now"; $("force").title = "End this picture here and keep what there is of it";
  },
  rows(e) {
    pen.putImageData(new ImageData(new Uint8ClampedArray(e.data.buffer), e.w, e.rows), 0, e.y);
    rowsIn = Math.max(rowsIn, e.y + e.rows); if (picture) $("beam").style.top = `${100 * (e.y + e.rows) / picture.h}%`;
  },
  sync(e) {
    $("snr").innerHTML = `${e.snr > 25 ? "over 25" : signed(Math.round(e.snr))} <small>dB</small>`;
    $("off").innerHTML = `${signed(Math.round(e.offset))} <small>Hz</small>`;
    $("ppm").innerHTML = e.line < 8 ? "–" : `${signed(Math.round(e.ppm))} <small>ppm</small>`;
    $("left").textContent = clock(e.left); if (e.left === 0 && picture) $("sub").textContent = "Cleaning the picture…"; if (picture) picture.snr = e.snr;
    $("done").style.setProperty("--at", e.line / e.lines); marks(e.offset);
  },
  end(e) {
    const snr = picture?.snr ?? 0; picture = null; $("beam").hidden = true; $("done").style.setProperty("--at", 0);
    $("force").textContent = "Start now"; $("force").title = "Start a picture now, without waiting for its code or for a clear rhythm";
    $("left").textContent = "–"; glow();
    if (live) state("live", "Listening");
    if (!e.data) { $("sub").textContent = "Lost before there was a picture"; return; }
    const views = [["Mended", e.mended], ["Cleaned", e.tidy], ["As received", e.data]].filter(([, d]) => d);
    if (views.length > 1) { both = { w: e.w, h: e.h, at: 0, views: views.map(([n, d]) => [n, new Uint8ClampedArray(d.buffer)]), more: !!e.coming }; $("look1").hidden = false; swap(0); }
    $("sub").textContent = e.complete ? "Received whole" : `Received in part, ${e.rows} of ${e.h} lines`; if (!MODES[e.id].mends) $("sub").textContent += ". Networks don't mend this mode.";
    const from = { ...runs.get(e.job) }; if (from.radio && cat?.khz) from.khz = cat.khz; let kept = null; if (!from.demo) { kept = store(e, snr, from); if (from.time) say(`Kept below, with the cards of ${day(from.time)}.`); } else say("That was a simulated card, so it isn't kept. Yours will be.");
    if (e.coming) coming.set(e.coming, { kept, on: both });
  },
  async enhanced(e) {                              // the view that is shown stays
    const of = coming.get(e.card); coming.delete(e.card); if (!of) return;
    if (both && both === of.on) { both.views.splice(1, 0, ["Enhanced", new Uint8ClampedArray(e.data.buffer)]); if (both.at) both.at++; both.more = false; stages("views", both.views.map(([n]) => n), both.at, swap); }
    if (of.kept) addEnhanced(await of.kept, e.data);
  },
  early() { say("Not enough has been heard yet to find the lines. Try again in a few seconds.", true); },
  progress(e) { if (!picture) $("done").style.setProperty("--at", e.at); },
  done() { over(); },
  band(e) { lastBand = e; rain(e.col); },
};
let both = null;                                   // the last card in each of its versions
const coming = new Map();                          // cards whose enhanced picture is still being made
/* The stages a card goes through, each made from the one before or, the mended
   one, from the sound. A button for each, in this order. */
const TELL = {
  "As received": "Each dot exactly as it was heard.",
  Cleaned: "Noise removed by calculation, without a network. Nothing is invented, so check callsigns here.",
  Mended: "Made by the network from the sound. Usually the best picture, but it can misread a letter.",
  Enhanced: "The mended picture, redrawn by a second network to look like a photograph. Detail is invented where little was heard: never read a callsign from it.",
};
function stages(id, names, at, pick, more = false) {
  const box = $(id), held = box.contains(document.activeElement); box.hidden = names.length < 2;
  box.replaceChildren(...Object.keys(TELL).filter((n) => names.includes(n)).map((n) => { const b = document.createElement("button"); b.textContent = n; b.title = TELL[n]; b.setAttribute("aria-pressed", n === names[at]); b.onclick = () => pick(names.indexOf(n)); return b; }));
  if (more) { const b = document.createElement("button"); b.textContent = "Enhancing…"; b.disabled = true; box.append(b); }
  if (held) box.querySelector("[aria-pressed=true]")?.focus();
}
/* Least error means a little soft: fine detail comes out true but faint. This
   strengthens it, and keeps each dot within reach of its neighbours, so that
   edges get no halo. Not for the picture as received, where it is mostly noise,
   nor for the enhanced one, which has as much of it as a photograph. */
const asItIs = (name) => name === "As received" || name === "Enhanced";
function sharpen(d, w, h, much) {
  if (!much) return d; const out = new Uint8ClampedArray(d), k = 2.6 * much;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let soft = 0, low = 255, high = 0; const i = 4 * (y * w + x) + c;
    for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) { const q = d[4 * (Math.min(h - 1, Math.max(0, y + v)) * w + Math.min(w - 1, Math.max(0, x + u))) + c]; soft += q * (v ? 0.2 : 0.6) * (u ? 0.2 : 0.6); if (q < low) low = q; if (q > high) high = q; }
    out[i] = Math.min(high + 10, Math.max(low - 10, d[i] + k * (d[i] - soft)));
  }
  return out;
}
const fine = () => Number($("fine").value) / 100;
{ const v = keep.get("fine"); if (v) $("fine").value = v; $("bigfine").value = $("fine").value; }
$("fine").oninput = () => { $("bigfine").value = $("fine").value; keep.set("fine", $("fine").value); if (both && !picture) swap(both.at); };
$("bigfine").oninput = () => { $("fine").value = $("bigfine").value; keep.set("fine", $("fine").value); drawBig(); if (both && !picture) swap(both.at); };
function swap(n) { both.at = n; const [name, d] = both.views[n]; pen.putImageData(new ImageData(asItIs(name) ? d : sharpen(d, both.w, both.h, fine()), both.w, both.h), 0, 0); $("fine").disabled = asItIs(name); stages("views", both.views.map(([n]) => n), n, swap, both.more); glow(); }
function glow() { if (rowsIn > 0) aura.drawImage(card, 0, 0, card.width, rowsIn, 0, 0, 8, 6); }
setInterval(() => { if (picture && !document.hidden) glow(); }, 1500);

/* ---- the waterfall: 1000 to 2500 Hz, newest at the top ---- */
const falls = $("falls"), water = falls.getContext("2d"), drop = water.createImageData(128, 1); let lastBand = null;
const heat = Array.from({ length: 256 }, (_, i) => {
  const stops = [[0, 10, 12, 20], [70, 23, 26, 66], [130, 122, 42, 128], [190, 255, 106, 85], [255, 255, 238, 180]];
  let k = 1; while (stops[k][0] < i) k++; const [a, b] = [stops[k - 1], stops[k]], t = (i - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map((c) => a[c] + t * (b[c] - a[c]));
});
water.fillStyle = "rgb(10 12 20)"; water.fillRect(0, 0, 128, 160);
function rain(col) {
  water.drawImage(falls, 0, 1);
  for (let i = 0; i < 128; i++) { const c = heat[col[i]]; drop.data.set([c[0], c[1], c[2], 255], 4 * i); }
  water.putImageData(drop, 0, 0);
}
const place = (f) => `${100 * (f - 1000) / 1500}%`;
function marks(offset) { for (const [id, f] of [["l12", 1200], ["l15", 1500], ["l23", 2300]]) $(id).style.setProperty("--x", place(f + offset)); }
marks(0);
$("axis").innerHTML = [1200, 1500, 1900, 2300].map((f) => `<span style="left:${place(f)}">${f}</span>`).join("");

/* ---- listening ---- */
function opening(what) {
  halt(false); run++; live = true; demoing = false; lastBlock = performance.now();
  runs.set(run, { source: what, khz: null, demo: false }); engine.postMessage({ do: "open", job: run }); $("dock").classList.remove("byradio"); $("dock").classList.add("running"); $("now").textContent = what; $("force").disabled = false;
  $("mute").hidden = true; $("rec").hidden = false; state("live", "Listening"); say("");
  $("idlehead").textContent = "Waiting for a card"; $("idletext").textContent = "Leave it running. It starts by itself, even if you tune in part-way through a picture.";
  awake(true); return run;
}
function halt(tell = true) {
  keepTape();
  if (close) { const c = close; close = null; c(); }
  if (live && tell) engine.postMessage({ do: "stop", job: run }); else if (live) engine.postMessage({ do: "stop" });
}
function over() {                                  // the engine has put away what it had
  if (close) { const c = close; close = null; c(); }
  keepTape(); tapeNext = live = false; $("rec").hidden = false; $("dock").classList.remove("running"); $("force").disabled = true; $("done").style.setProperty("--at", 0);
  state("off", "Not listening"); $("idlehead").textContent = "Pictures from the air"; awake(false);
}
function failed(why) { halt(); over(); state("error", "Not listening"); say(why, true); }
$("stop").onclick = () => halt();
/* What is heard goes to the decoder and, while recording, on a tape: a WAV file
   of 16 bits, at the rate it came in, as the training takes it for noise. */
let tape = null, tapeNext = false; const LONGEST = 3600;
function feed(samples, rate, job) {
  if (tapeNext) { tapeNext = false; tape = { rate: Math.round(rate), n: 0, done: [], loose: [], time: Date.now(), khz: (runs.get(job)?.radio && cat?.khz) || runs.get(job)?.khz, card: false }; }
  if (tape) {
    tape.loose.push(Int16Array.from(samples, (v) => Math.max(-32768, Math.min(32767, Math.round(32768 * v))))); tape.n += samples.length; if (picture) tape.card = true;
    if (tape.loose.length > 200) { tape.done.push(new Blob(tape.loose)); tape.loose = []; } // the browser may put those on the disk
    showTape(); if (tape.n >= LONGEST * tape.rate) keepTape();
  }
  engine.postMessage({ do: "audio", samples, rate, job }, [samples.buffer]);
}
function showTape() { const text = tape ? `Save recording, ${clock(Math.floor(tape.n / tape.rate))}` : "Record", b = $("rec"); if (b.lastElementChild.textContent !== text) { b.lastElementChild.textContent = text; b.setAttribute("aria-pressed", !!tape); } }
function keepTape() {
  const t = tape; tape = null; showTape(); if (!t) return;
  const head = new DataView(new ArrayBuffer(44)), word = (at, s) => [...s].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0))), size = 2 * t.n;
  word(0, "RIFF"); head.setUint32(4, 36 + size, true); word(8, "WAVEfmt "); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 1, true); head.setUint32(24, t.rate, true); head.setUint32(28, 2 * t.rate, true); head.setUint16(32, 2, true); head.setUint16(34, 16, true); word(36, "data"); head.setUint32(40, size, true);
  const name = `sound-${new Date(t.time).toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-")}Z${t.khz ? `-${t.khz}kHz` : ""}.wav`;
  save(new Blob([head, ...t.done, ...t.loose], { type: "audio/wav" }), name); say(`${clock(t.n / t.rate)} of sound is saved as ${name}.${t.card ? " There is a picture in it, so don't give it to the training as noise." : ""}`);
}
$("rec").onclick = async () => { if (tape) return keepTape(); tapeNext = true; if (!live) { await radio(); if (!live) tapeNext = false; } }; // from the first sound on
addEventListener("beforeunload", (e) => { if (tape) e.preventDefault(); });

let ctx = null, ready = null;
const WORKLETS = `
registerProcessor("tap", class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(2048); this.n = 0; }
  process([input]) {
    const c = input[0]; if (!c) return true;
    this.b.set(c, this.n); this.n += c.length;
    if (this.n >= 2048) { this.port.postMessage(this.b, [this.b.buffer]); this.b = new Float32Array(2048); this.n = 0; }
    return true;
  }
});
registerProcessor("player", class extends AudioWorkletProcessor {
  constructor() { super(); this.ring = new Float32Array(65536); this.put = 0; this.at = 0; this.rate = 12000; this.going = false;
    this.port.onmessage = ({ data }) => { this.rate = data.rate; for (const s of data.samples) this.ring[this.put++ % 65536] = s; }; }
  process(_, [[out]]) {
    const held = this.put - this.at; if (!this.going && held > this.rate / 4) this.going = true;
    if (held > 1.5 * this.rate) this.at = this.put - this.rate / 4;
    for (let i = 0; i < out.length; i++) {
      if (this.going && this.put - this.at < 2) this.going = false; if (!this.going) { out[i] = 0; continue; }
      const w = Math.floor(this.at), p = this.at - w; out[i] = this.ring[w % 65536] * (1 - p) + this.ring[(w + 1) % 65536] * p; this.at += this.rate / sampleRate;
    }
    return true;
  }
});`;
const WORKLET_URL = "data:text/javascript," + encodeURIComponent(WORKLETS);
async function sound() {
  ctx ??= new AudioContext();
  if (ctx.state !== "running") ctx.resume();
  if (!ctx.audioWorklet) throw new Error(untrusted());
  ready ??= ctx.audioWorklet.addModule(WORKLET_URL); // a blob is refused to a page opened as a file
  await ready;
}
const untrusted = () => `A browser gives a page sound input only over https or from this machine. Open it as http://localhost${location.port ? ":" + location.port : ""}.`;
// As the receiver gives it: nothing taken out, nothing levelled.
const RAW = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
/* Sound straight from the input's own track where the browser can (Chrome,
   Edge), and otherwise through an audio context with no loudspeaker behind it:
   one that has to play somewhere stands still if the output is busy or gone. */
function tap(stream, mine, ended) {
  const track = stream.getAudioTracks()[0]; let shut = false, got = 0, reader = null, quietCtx = null, node = null;
  const send = (samples, rate) => { got++; lastBlock = performance.now(); if (mine === run && !shut && !onAir) feed(samples, rate, mine); };
  const direct = async () => {
    reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 200 }).readable.getReader(); let b = new Float32Array(2048), n = 0;
    for (;;) {
      const { value: v, done } = await reader.read(); if (done || shut) { v?.close(); return; }
      const s = new Float32Array(v.numberOfFrames), rate = v.sampleRate; v.copyTo(s, { planeIndex: 0, format: "f32-planar" }); v.close(); if (node) return;
      for (let i = 0; i < s.length; i++) { b[n++] = s[i]; if (n === 2048) { send(b, rate); b = new Float32Array(2048); n = 0; } }
    }
  };
  const worklet = async () => {
    if (node || shut) return; way = "context";
    try { quietCtx = new AudioContext({ sinkId: { type: "none" } }); } catch { quietCtx = new AudioContext(); }
    quietCtx.resume(); await quietCtx.audioWorklet.addModule(WORKLET_URL); if (shut) return;
    node = new AudioWorkletNode(quietCtx, "tap", { numberOfInputs: 1, numberOfOutputs: 0 }); quietCtx.createMediaStreamSource(stream).connect(node);
    node.port.onmessage = ({ data }) => send(data, quietCtx.sampleRate);
  };
  way = "direct"; if (typeof MediaStreamTrackProcessor === "function") direct().catch(() => worklet().catch(() => {})); else worklet().catch(() => {});
  const second = setTimeout(() => { if (!got) worklet().catch(() => {}); }, 2500);
  track.onended = () => { if (mine === run && !shut) ended(); };
  return () => { shut = true; clearTimeout(second); reader?.cancel().catch(() => {}); if (node) node.port.onmessage = null; quietCtx?.close().catch(() => {}); stopAll(stream); };
}
/* The radio's input: chosen in a sheet, and remembered. */
let onAir = false;                                 // while sending, what the sound card hears is ourselves
const stopAll = (stream) => { for (const t of stream?.getTracks() ?? []) { t.onended = null; t.stop(); } };
let opens = 0, found = [], held = null, askNo = 0;            // the inputs; the sound the browser let us have, kept so it is asked for once
let want = { id: keep.get("input") ?? "", name: keep.get("inputname") ?? "" };
const idOf = (stream) => stream?.getAudioTracks()[0]?.getSettings?.().deviceId ?? "";
const refusal = (e) => ({
  NotAllowedError: "The browser refused the sound input. Click the icon at the left of the address bar, allow the microphone there, then Look again. On a Mac, the system's privacy settings must also allow the browser.",
  NotFoundError: "The browser finds no such sound input. Is the radio plugged in and on?", OverconstrainedError: "That input isn't there now. Is the radio plugged in and on? Choose another.",
  NotReadableError: "Access was allowed, but the system wouldn't open the input. Another program may be holding the radio's sound, such as WSJT-X or fldigi. Close it, then Look again.",
  AbortError: "Access was allowed, but the system wouldn't open the input. Unplug the radio's USB cable, plug it in again, then Look again." })[e.name] ?? `The sound input couldn't be opened: ${e.message}`;
function asked(text, kind = "") { $("askline").textContent = text; $("askline").className = kind; }
/* Whatever the browser reports is listed, named or not, and with it the input
   it has just opened, which has a name even where the list has none. */
async function survey() {
  const raw = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput"), list = [];
  for (const d of raw) if (d.deviceId && !["default", "communications"].includes(d.deviceId)) list.push({ id: d.deviceId, name: d.label });
  const own = held?.getAudioTracks()[0], ownId = idOf(held);
  if (own?.label && !["default", "communications"].includes(ownId)) { const same = list.find((d) => d.id === ownId); if (same) same.name ||= own.label; else if (!list.some((d) => d.name === own.label)) list.push({ id: ownId, name: own.label }); }
  if (list.some((d) => d.name) || !found.length) found = list.map((d, i) => ({ id: d.id, name: d.name || `Sound input ${i + 1} (unnamed)` }));
  if (want.name) { const m = found.find((d) => d.id === want.id) ?? found.find((d) => d.name === want.name); if (m) want = m; }
  $("facts").textContent = `Browser reports ${raw.length} input${raw.length === 1 ? "" : "s"}, ${raw.filter((d) => d.label).length} named${own ? `; opened “${own.label || "unnamed"}”` : ""}.`;
  draw();
}
function draw() {
  $("picked").textContent = want.name || (held || keep.get("asked") ? "System default input" : "Choose the radio…");
  $("choices").replaceChildren(...[...(local ? [] : [{ id: "", name: "" }]), ...found].map((d) => {
    const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", d.id === want.id && (!d.id || d.name === want.name)); b.textContent = d.name || "System default input"; b.onclick = () => choose(d); return b;
  }));
}
function choose(d) {
  want = d; keep.set("input", d.id); keep.set("inputname", d.name); keep.set("asked", "1"); draw();
  if (live && again) { $("inputs").close(); radio(); }
}
/* The program hf-postcard, on this computer, reads the radio's sound card
   itself, so the browser's microphone isn't needed. It serves this page, or a
   page hosted elsewhere finds it: the browser then asks once whether it may. */
const USB = /usb|c-media|codec|yaesu|icom|qmx|digirig|signalink/i;
let local = null, helper = ["localhost", "127.0.0.1"].includes(location.hostname) ? "" : null;
const api = (path, options = {}) => fetch(`${helper}${path}`, { cache: "no-store", ...(helper ? { targetAddressSpace: "loopback" } : {}), ...options });
async function askLocal() {
  if (helper === null) return false;
  try { const a = await api("inputs"), j = a.ok && (a.headers.get("content-type") ?? "").includes("json") ? await a.json() : null; if (j?.postcard) local = j; } catch { if (local) local.inputs = []; }
  if (!local) return false;
  found = local.inputs; want = found.find((d) => d.id === want.id) ?? found.find((d) => USB.test(d.name)) ?? found[0] ?? { id: "", name: "" };
  $("facts").textContent = "Read by hf-postcard, straight from this computer's sound cards. The browser's microphone isn't used."; $("usehelper").hidden = true; draw(); return true;
}
/* Look for the program from a hosted page. Only when asked, or where the browser has said yes before. */
async function findHelper() {
  for (const port of [8770, 8771, 8772]) { helper = `http://127.0.0.1:${port}/`; if (await askLocal()) { keep.set("helper", "1"); askStation(); return true; } }
  helper = null; return false;
}
async function mayAsk() { for (const name of ["loopback-network", "local-network-access"]) { try { return (await navigator.permissions.query({ name })).state === "granted"; } catch { /* another name, or none */ } } return false; }
const localReady = (async () => await askLocal() || (helper === null && keep.get("helper") && await mayAsk() && await findHelper()))();
async function localRadio() {
  await askLocal(); if (!want.id) return say("No sound input was found on this computer. Is the radio plugged in and on?", true);
  const no = ++opens, stop = new AbortController(), { id, name } = want; let answer; say("Opening the sound card…");
  if (close) { const c = close; close = null; c(); await new Promise((f) => setTimeout(f, 300)); }  // a card opens once at a time
  try { answer = await api(`audio?device=${encodeURIComponent(id)}`, { signal: stop.signal }); } catch { if (live) halt(); return say("The program hf-postcard isn't answering. Is it still running?", true); }
  if (!answer.ok) { const why = await answer.text(); if (live) halt(); return say(why, true); }
  if (no !== opens) return stop.abort();
  const mine = opening(name), reader = answer.body.getReader(), rate = local.rate; runs.get(mine).radio = true; way = "hf-postcard"; trackSays = () => name; $("picked").textContent = name;
  close = () => stop.abort(); again = localRadio; $("dock").classList.add("byradio");
  let rest = new Uint8Array(0);
  try {
    for (;;) {
      const { value, done } = await reader.read(); if (done) break; if (mine !== run) return;
      const all = new Uint8Array(rest.length + value.length); all.set(rest); all.set(value, rest.length); const n = all.length >> 1, v = new DataView(all.buffer), s = new Float32Array(n);
      for (let i = 0; i < n; i++) s[i] = v.getInt16(2 * i, true) / 32768; rest = all.slice(2 * n);
      if (n) lastBlock = performance.now(); if (n && !onAir) feed(s, rate, mine);
    }
  } catch { if (stop.signal.aborted) return; }
  if (mine === run && !stop.signal.aborted) failed(`The sound from ${name} ended. Is the radio still plugged in, and hf-postcard running?`);
}
async function look() {
  if (await askLocal()) return asked(found.length ? "" : "No sound input was found on this computer. Is the radio plugged in and on? Then Look again.", "problem");
  if (!navigator.mediaDevices?.getUserMedia) return asked(untrusted(), "problem");
  const no = ++askNo; await survey();
  if (live && again) return asked("");             // it is open already, so the names are there
  asked("Waiting for the browser. Answer its question about the microphone, near the address bar.", "wait");
  const slow = setTimeout(() => { if (no === askNo) asked("Still waiting for the browser. If it is showing a question about the microphone, answer that first.", "problem"); }, 12000);
  try {
    const s = await navigator.mediaDevices.getUserMedia({ audio: RAW });
    if (no !== askNo || !$("inputs").open) return stopAll(s);
    stopAll(held); held = s; await survey();
    asked(found.length ? "" : "Allowed. This browser offers only the system default input. If the radio isn't the default, make it so in the system's sound settings (Input), then press Listen.", found.length ? "" : "wait");
  } catch (e) { if (no === askNo) { asked(refusal(e), "problem"); $("facts").textContent += ` Answer: ${e.name}.`; } }
  finally { clearTimeout(slow); }
}
$("pick").onclick = () => { $("usehelper").hidden = !!local; $("golisten").hidden = live; draw(); $("inputs").showModal(); look().catch((e) => asked(refusal(e), "problem")); };
$("usehelper").onclick = async () => { asked("Looking for hf-postcard on this computer. If the browser asks about devices or apps on this computer, allow it.", "wait"); if (await findHelper()) asked(found.length ? "" : "hf-postcard is running, but finds no sound input. Is the radio plugged in and on?", "problem"); else asked("hf-postcard wasn't found. Start it on this computer, then try again.", "problem"); };
$("look").onclick = () => look().catch((e) => asked(refusal(e), "problem"));
$("inshut").onclick = () => $("inputs").close();
$("inputs").onclose = () => { askNo++; if (!going) { stopAll(held); held = null; } };
let going = false;
$("golisten").onclick = async () => { going = true; $("inputs").close(); try { await radio(); } finally { going = false; } };
draw();
navigator.mediaDevices?.addEventListener?.("devicechange", () => { if (!local && ($("inputs").open || live)) survey().catch(() => {}); });
async function radio() {
  await localReady; if (local) return localRadio();
  if (!navigator.mediaDevices?.getUserMedia) return say(untrusted(), true);
  const no = ++opens; let stream; keep.set("asked", "1"); say(held ? "" : "Opening the sound input. If the browser asks, allow the microphone.");
  const slow = setTimeout(() => { if (no === opens) say("Still waiting for the browser to open the input. If it is showing a question about the microphone, answer that first."); }, 12000);
  try {
    // What was granted a moment ago is used if it is the one wanted: no second question.
    if (held && (!want.id || idOf(held) === want.id) && held.getAudioTracks()[0]?.readyState === "live") { stream = held; held = null; }
    else { stream = await navigator.mediaDevices.getUserMedia({ audio: want.id ? { ...RAW, deviceId: { exact: want.id } } : RAW }); stopAll(held); held = null; }
  } catch (e) { stopAll(held); held = null; if (no === opens) say(refusal(e), true); return; } finally { clearTimeout(slow); }
  if (no !== opens) return stopAll(stream);
  const name = stream.getAudioTracks()[0].label || want.name || "System default input", mine = opening(name);
  $("picked").textContent = name; runs.get(mine).radio = true;
  close = tap(stream, mine, () => failed(`${name} went away. Check the cable, then press Listen.`));
  again = radio; $("dock").classList.add("byradio");
  const t = stream.getAudioTracks()[0]; trackSays = () => `${t.readyState}${t.muted ? ", muted by the system" : ""}, ${t.getSettings().sampleRate ?? "?"} Hz`;
}
let again = null;
$("listen").onclick = radio;
$("tab").onclick = async () => {
  if (!navigator.mediaDevices?.getDisplayMedia) return say(window.isSecureContext ? "This browser can't share a tab's sound. Chrome and Edge on a computer can." : untrusted(), true);
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: RAW, selfBrowserSurface: "exclude", systemAudio: "exclude" });
    if (!stream.getAudioTracks().length) { for (const t of stream.getTracks()) t.stop(); return say("That was shared without its sound. Pick a tab, not a window, and leave “Also share tab audio” on.", true); }
    for (const t of stream.getVideoTracks()) t.stop();
    const mine = opening("Browser tab"); close = tap(stream, mine, () => halt()); again = null;
  } catch (e) { say(e.name === "NotAllowedError" ? "No tab was shared." : `The tab couldn't be heard: ${e.message}`, true); }
};
/* If no sound comes, say so and say what is known. The input is opened anew by
   itself only where the browser has said that it won't ask again. */
let way = "", mayReopen = false, retried = 0;
navigator.permissions?.query({ name: "microphone" }).then((s) => { const see = () => { mayReopen = s.state === "granted"; }; see(); s.onchange = see; }).catch(() => {});
setInterval(() => {
  if (!live || !close) return; const quiet = performance.now() - lastBlock; if (kiwiTune && ctx?.state === "suspended") ctx.resume();
  if (quiet < 5000) { retried = 0; if (lastBand && lastBand.at !== seen && lastBand.level < -85) say("The input is open but silent. Is this the input that the radio is on, and is its level up in the system's sound settings?", true); else if (/^(The input is open|No sound)/.test($("says").textContent)) say(""); seen = lastBand?.at; return; }
  if (again && (mayReopen || local) && !picture && quiet > 9000 && retried < 3) { retried++; lastBlock = performance.now(); again(); return; }
  if (again) say(`No sound is arriving from the input, though the browser opened it (${way}, ${trackSays()}). Press Stop, check the input in the system's sound settings, then press Listen.`, true);
}, 2000);
let seen = 0, trackSays = () => "";
let lock = null;
async function awake(on) { try { if (on && !document.hidden) lock = await navigator.wakeLock.request("screen"); else { await lock?.release(); lock = null; } } catch { /* the screen may sleep */ } }
document.addEventListener("visibilitychange", () => { if (!document.hidden && live) awake(true); });

/* ---- a card's sound: a FLAC file that says when and where it was heard ---- */
/* The notes stand in a block after the first one, which is always 38 bytes, in the place of any there were. */
function noted(flac, notes) {
  const enc = new TextEncoder(), parts = [enc.encode("hf-postcard"), ...Object.entries(notes).map(([k, v]) => enc.encode(`${k}=${v}`))], size = parts.reduce((n, p) => n + 4 + p.length, 4);
  const b = new Uint8Array(4 + size), v = new DataView(b.buffer); v.setUint32(0, 0x84000000 + size); let at = 4;
  parts.forEach((p, i) => { v.setUint32(at, p.length, true); b.set(p, at + 4); at += 4 + p.length; if (!i) { v.setUint32(at, parts.length - 1, true); at += 4; } });
  const head = flac.slice(0, 42), old = new DataView(flac.buffer, flac.byteOffset); head[4] = 0; for (at = 4; flac[at] < 128;) at += 4 + (old.getUint32(at) & 0xffffff); at += 4 + (old.getUint32(at) & 0xffffff);
  return new Blob([head, b, flac.subarray(at)], { type: "audio/flac" });
}
function notesOf(b) {                              // none, if it is no FLAC file or has none
  const out = {}, v = new DataView(b.buffer), dec = new TextDecoder(); if (b.length < 42 || dec.decode(b.subarray(0, 4)) !== "fLaC") return out;
  try {
    out.rate = v.getUint32(18) >>> 12;
    for (let at = 4, last = false; !last;) {
      last = b[at] > 127; const kind = b[at] & 127, size = v.getUint32(at) & 0xffffff; let i = at + 4; at = i + size; if (kind !== 4) continue;
      out.ours = dec.decode(b.subarray(i + 4, i + 4 + v.getUint32(i, true))) === "hf-postcard"; i += 4 + v.getUint32(i, true); let n = v.getUint32(i, true); i += 4;
      for (; n-- && i < at; ) { const len = v.getUint32(i, true), t = dec.decode(b.subarray(i + 4, i + 4 + len)), cut = t.indexOf("="); out[t.slice(0, cut).toUpperCase()] = t.slice(cut + 1); i += 4 + len; }
    }
  } catch { /* cut short: what was read will do */ }
  return out;
}
/* Any sound file as samples. A FLAC keeps the rate it has, so that nothing is made up between its samples. */
async function samplesOf(blob) {
  const b = await blob.arrayBuffer(), notes = notesOf(new Uint8Array(b)), rate = notes.rate >= 8000 && notes.rate <= 96000 ? notes.rate : 48000;
  const sound = await new OfflineAudioContext(1, 1, rate).decodeAudioData(b), time = Date.parse(/\dT\d/.test(notes.DATE) ? notes.DATE : "");
  return { samples: sound.getChannelData(0).slice(), rate, khz: Number(notes.KHZ) || null, time: time < Date.now() ? time : null, sound: notes.ours ? blob : null };
}

/* ---- a sound file ---- */
async function soundFile(file) {
  if (!file) return; if (/\.net$/i.test(file.name)) return bring(file);
  let heardThen; try { say("Reading the file…"); heardThen = await samplesOf(file); } catch { return say(`${file.name} couldn't be read as sound.`, true); }
  const { samples, rate, khz, time, sound } = heardThen;
  opening(file.name); $("rec").hidden = true; Object.assign(runs.get(run), { khz, time, sound }); again = null; state("live", "Decoding"); engine.postMessage({ do: "file", samples, rate, job: run }, [samples.buffer]);
}
$("open").onclick = () => $("file").click();
$("file").onchange = () => { soundFile($("file").files[0]); $("file").value = ""; };
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("drop"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("drop"); });
addEventListener("drop", (e) => { e.preventDefault(); document.body.classList.remove("drop"); const f = e.dataTransfer.files[0]; if (f?.type.startsWith("image/")) picture2(f); else soundFile(f); });

/* ---- the demo card ---- */
function scene(w, h, bare) {
  const c = document.createElement("canvas"); c.width = w; c.height = h; const g = c.getContext("2d"); g.scale(w / 640, h / 496);
  const sky = g.createLinearGradient(0, 0, 0, 400); [[0, "#14183c"], [.45, "#6b2f74"], [.75, "#f0683f"], [1, "#ffc46b"]].forEach(([a, k]) => sky.addColorStop(a, k));
  g.fillStyle = sky; g.fillRect(0, 0, 640, 496); g.fillStyle = "#fff0b8"; g.beginPath(); g.arc(430, 292, 42, 0, 7); g.fill();
  const hill = (k, p) => { g.fillStyle = k; g.beginPath(); g.moveTo(0, 496); p.forEach(([x, y]) => g.lineTo(x, y)); g.lineTo(640, 496); g.fill(); };
  hill("#7c3560", [[0, 330], [110, 240], [210, 320], [330, 262], [470, 340], [580, 282], [640, 330]]); hill("#33204c", [[0, 380], [150, 320], [300, 392], [470, 338], [640, 402]]); hill("#120f26", [[0, 430], [220, 402], [420, 440], [640, 408]]);
  g.strokeStyle = "#0b0a18"; g.lineWidth = 6; g.beginPath(); g.moveTo(545, 430); g.lineTo(545, 190); g.moveTo(480, 200); g.lineTo(610, 200); g.stroke(); g.lineWidth = 4; g.beginPath(); for (const [x, l] of [[485, 40], [520, 34], [560, 30], [604, 26]]) { g.moveTo(x, 200 - l); g.lineTo(x, 200 + l); } g.stroke();
  if (bare) return c;
  g.font = "800 92px system-ui, sans-serif"; g.lineJoin = "round"; g.lineWidth = 14; g.strokeStyle = "#14183c"; g.fillStyle = "#fff"; g.strokeText("CQ SSTV", 34, 118); g.fillText("CQ SSTV", 34, 118);
  g.font = "700 44px system-ui, sans-serif"; g.lineWidth = 9; g.fillStyle = "#ffd27a"; g.strokeText("Greetings from the air", 36, 470); g.fillText("Greetings from the air", 36, 470);
  return g.getImageData(0, 0, w, h).data;
}
$("demo").onclick = () => { const id = $("modes").value || "S1", m = MODES[id]; opening(`Demo in ${m.name}, eight times faster than on the air`); $("rec").hidden = true; demoing = runs.get(run).demo = true; again = null; engine.postMessage({ do: "demo", id, rgba: scene(m.w, m.h), job: run }); };

/* ---- mode ---- */
for (const [name, ids] of [["Common on HF", ["M1", "S1", "SDX", "M2", "S2", "R36"]], ["Others", ["R72", "PD50", "PD90", "PD120", "PD160", "PD180", "PD240", "PD290", "P3", "P5", "P7", "SC120", "SC180"]]]) {
  const g = document.createElement("optgroup"); g.label = name; for (const id of ids) g.append(new Option(`${MODES[id].name}, ${clock(MODES[id].seconds)}`, id)); $("modes").append(g);
}
$("modes").onchange = () => engine.postMessage({ do: "choose", id: $("modes").value });
$("force").onclick = () => engine.postMessage({ do: "start", ...(picture ? { do: "finish" } : {}) });

/* ---- the dial ---- */
const DIALS = [["80 m", 3735, "lsb", "Evenings and nights, regional"], ["40 m", 7165, "lsb", "Day: regional. Night: further"], ["20 m", 14230, "usb", "The usual place for SSTV, best by day"], ["15 m", 21340, "usb", "By day, when the band is open"], ["10 m", 28680, "usb", "By day, when the band is open"]];
let dial = { khz: Number(keep.get("dial")) || 14230, side: "usb" }, cat = null, kiwiTune = null;
dial.side = dial.khz < 10000 ? "lsb" : "usb";
function showDial() {
  const at = cat?.khz ? cat : dial, hz = Math.round(at.khz * 1000), three = (n) => String(n).padStart(3, "0");
  $("mhz").textContent = `${Math.floor(hz / 1e6)}.${three(Math.floor(hz / 1e3) % 1000)}.${Math.floor(hz / 100) % 10}`;
  $("dialside").textContent = `MHz ${(at.side ?? "").toUpperCase()}`; $("dialsay").textContent = cat?.khz ? "The radio is on" : kiwiTune ? "The KiwiSDR is on" : "Set the radio to";
  document.querySelector(".dial").classList.toggle("joined", !!cat?.khz); $("cat").textContent = cat ? "Disconnect radio" : "Connect radio";
  for (const b of $("dialspots").children) { const on = Number(b.dataset.khz) === at.khz && b.dataset.side === at.side; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }
}
for (const [band, khz, side, tip] of DIALS) { const b = document.createElement("button"); b.type = "button"; b.dataset.khz = khz; b.dataset.side = side; b.title = tip; b.innerHTML = `${khz}<small>${band} ${side.toUpperCase()}</small>`; b.onclick = () => { dial = { khz, side }; keep.set("dial", khz); if (cat) cat.tune(khz, side); if (kiwiTune) kiwiTune(khz, side); showDial(); }; $("dialspots").append(b); }
/* The radio over its serial port. Four things are ever sent: read and set
   the frequency (FA), read and set the mode (MD). A Yaesu gives nine digits
   and wants MD0n, Kenwood's kind eleven and MDn: the first answer tells. */
async function joinRadio() {
  const box = $("catsays"); box.textContent = "";
  if (!navigator.serial) { box.textContent = window.isSecureContext ? "This browser can't reach a serial port. Chrome and Edge on a computer can." : untrusted(); return; }
  let port; try { port = await navigator.serial.requestPort(); } catch { return; }
  try { await port.open({ baudRate: Number($("baud").value), bufferSize: 1024 }); }
  catch (e) { box.textContent = `The port wouldn't open: ${e.message} Another program may be using it, or, on Linux, your user may not be in the dialout group.`; return; }
  await port.setSignals({ requestToSend: false }).catch(() => {});
  const me = { fresh: () => performance.now() - me.heard, khz: 0, side: "", yaesu: true, heard: 0, gone: false }, writer = port.writable.getWriter(), reader = port.readable.getReader(), enc = new TextEncoder(), dec = new TextDecoder();
  const send = (t) => writer.write(enc.encode(t)).catch(() => {}); let text = "", timer = 0, still = 0;
  me.close = async (why = "") => { if (me.gone) return; me.gone = true; clearInterval(timer); if (cat === me) cat = null; showDial(); if (why) say(why, true); try { await reader.cancel(); } catch { /* gone */ } try { writer.releaseLock(); await port.close(); } catch { /* gone */ } };
  me.tune = (khz, side) => { still = performance.now() + 1200; me.khz = khz; me.side = side; const hz = String(Math.round(khz * 1000)); const m = side === "lsb" ? 1 : 2; send(`FA${hz.padStart(me.yaesu ? 9 : 11, "0")};${me.yaesu ? "MD0" : "MD"}${m};`); };
  (async () => {
    try {
      for (;;) {
        const { value, done } = await reader.read(); if (done) break; text = (text + dec.decode(value)).slice(-400); let cut;
        while ((cut = text.indexOf(";")) >= 0) {
          const s = text.slice(0, cut).trim(); text = text.slice(cut + 1); const f = /FA(\d{9}|\d{11})$/.exec(s), m = /MD(0?)(\w)$/.exec(s);
          if (f) { me.heard = performance.now(); me.yaesu = f[1].length === 9; if (performance.now() > still) me.khz = Number(f[1]) / 1000; if (cat === me) showDial(); }
          else if (m && performance.now() > still) { me.side = { 1: "lsb", 2: "usb" }[m[2]] ?? "not on SSB"; if (cat === me) showDial(); }
        }
      }
    } catch { /* unplugged */ }
    reader.releaseLock(); if (!me.gone && cat === me) me.close("The radio was disconnected.");
  })();
  send(";FA;"); for (let i = 0; i < 15 && !me.heard; i++) { await new Promise((r) => setTimeout(r, 100)); if (i === 7) send("FA;"); }
  if (!me.heard) { await me.close(); box.textContent = "That port opened, but no radio answered on it. Choose the other port, or set the speed that the radio's CAT RATE menu shows."; return; }
  cat = me; const ask = () => send(me.yaesu ? "FA;MD0;" : "FA;MD;"); ask(); timer = setInterval(() => { if (performance.now() - me.heard > 8000) me.close("The radio stopped answering. Connect it again."); else ask(); }, 1000);
  keep.set("baud", $("baud").value); $("catbox").close(); showDial(); say("");
}
if (keep.get("baud")) $("baud").value = keep.get("baud");
$("cat").onclick = () => { if (cat) cat.close(); else { $("catsays").textContent = ""; $("catbox").showModal(); } };
$("catgo").onclick = joinRadio; $("catno").onclick = () => $("catbox").close();
showDial();

/* ---- writing and sending a card ---- */
const paper = $("paper"), ink = paper.getContext("2d"); let back = null, station = null;
for (const id of ["S1", "M1", "S2", "M2", "SDX", "R36", "R72", "PD50", "PD90", "PD120", "PD180"]) $("sendmode").append(new Option(`${MODES[id].name}, ${clock(MODES[id].seconds)}`, id));
for (const id of ["mycall", "sendmode", "ink", "level"]) { const v = keep.get("tx." + id); if (v) $(id).value = v; $(id).addEventListener("change", () => keep.set("tx." + id, $(id).value)); }
if (!$("sendmode").value) $("sendmode").value = "S1";
const call = (id) => $(id).value.trim().toUpperCase();
function lettering(text, y, most, size) {
  if (!text) return; const w = paper.width; let px = size; ink.textAlign = "center"; ink.textBaseline = "middle"; ink.lineJoin = "round";
  do { ink.font = `800 ${px}px system-ui, "Segoe UI", sans-serif`; px -= 1; } while (ink.measureText(text).width > most && px > 8);
  ink.lineWidth = Math.max(3, px * 0.24); ink.strokeStyle = "#05060a"; ink.strokeText(text, w / 2, y); ink.fillStyle = $("ink").value; ink.fillText(text, w / 2, y);
}
let reply = null;
function compose() {
  const m = MODES[$("sendmode").value]; paper.width = m.w; paper.height = m.h; const w = m.w, h = m.h, src = back ?? scene(w, h, true), k = Math.max(w / src.width, h / src.height);
  ink.imageSmoothingQuality = "high"; ink.drawImage(src, (w - src.width * k) / 2, (h - src.height * k) / 2, src.width * k, src.height * k);
  if (reply) { const rw = w * 0.36, rh = rw * reply.height / reply.width, x = w - rw - w * 0.03, y = h * 0.27; ink.fillStyle = "#fff"; ink.fillRect(x - 3, y - 3, rw + 6, rh + 6); ink.drawImage(reply, x, y, rw, rh); }
  lettering($("toptext").value.toUpperCase(), h * 0.115, w * 0.93, h * 0.17); lettering($("bottomtext").value, h * 0.885, w * 0.93, h * 0.17); ready2();
}
function words(kind) {
  const me = call("mycall"), him = call("hiscall"); reply = null;
  $("toptext").value = kind === "cq" ? "CQ CQ SSTV" : kind === "reply" ? `${him || "?"} ${$("rsv").value}` : `${him ? him + " " : ""}73`; $("bottomtext").value = me ? `de ${me}` : "";
  if (kind === "reply" && cards[0]) { const im = new Image(), u = URL.createObjectURL(cards[0].blob); im.onload = () => { reply = im; compose(); URL.revokeObjectURL(u); }; im.src = u; }
  compose();
}
let kindNow = "cq"; const kinds = (k) => () => { kindNow = k; words(k); };
$("isCQ").onclick = kinds("cq"); $("isReply").onclick = kinds("reply"); $("is73").onclick = kinds("73");
for (const id of ["mycall", "hiscall", "rsv"]) $(id).addEventListener("input", () => words(kindNow));
for (const id of ["toptext", "bottomtext", "sendmode", "ink"]) $(id).addEventListener("input", compose);
async function picture2(blob) { try { back = await createImageBitmap(blob); compose(); } catch { sendSay("That file couldn't be read as a picture.", true); } }
$("picpick").onclick = () => $("picfile").click(); $("picfile").onchange = () => { if ($("picfile").files[0]) picture2($("picfile").files[0]); $("picfile").value = ""; };
$("picown").onclick = () => { back = null; compose(); }; $("picgot").onclick = () => cards[0] ? picture2(cards[0].blob) : sendSay("No card has been received yet.", true);
addEventListener("paste", (e) => { const f = [...e.clipboardData?.files ?? []].find((f) => f.type.startsWith("image/")); if (f) picture2(f); });
const sendSay = (t, bad = false) => { $("sendwhy").textContent = t; $("sendwhy").classList.toggle("problem", bad); };
/* Why it can't be sent now, or nothing. hf-postcard checks the frequency again. */
function hindrance() {
  const c = call("mycall");
  if (!/^(\w{1,4}\/)?[A-Z0-9]{1,3}\d[A-Z0-9]{0,4}[A-Z](\/\w{1,4})?$/.test(c)) return "Enter your callsign: every card must carry it.";
  if (!`${$("toptext").value} ${$("bottomtext").value}`.toUpperCase().includes(c)) return "Your callsign must be written on the card.";
  if (!local) return "To send, run the program hf-postcard on this computer. From here you can save the card as a WAV.";
  if (!station?.ports.length) return "No serial port was found to key the radio with.";
  if (!station.outputs.length) return "No sound output was found.";
  if (!cat?.khz || cat.fresh() > 3000) return "Connect the radio first (at the top): a card is only sent once its frequency is known.";
  if (!Object.entries(station.spots).some(([k, s]) => Math.abs(cat.khz - k) <= station.around && cat.side === s)) return `The radio is on ${cat.khz.toFixed(1)} kHz ${cat.side.toUpperCase()}. Cards may be sent within ${station.around} kHz of the frequencies at the top, on their sideband.`;
  if (picture) return "A card is being received. Wait until it has ended.";
  return "";
}
function ready2() { if (onAir) return; const why = hindrance(); $("send").disabled = !!why; if (why || !$("sendwhy").dataset.hold) { sendSay(why || "Listen first: is the frequency free?"); delete $("sendwhy").dataset.hold; } }
async function song() {                            // the card as 16-bit sound, eased in and out
  const m = MODES[$("sendmode").value], x = await sing(m.id, ink.getImageData(0, 0, m.w, m.h).data, 48000), out = new Int16Array(x.length), g = 32000 * $("level").value / 100, ease = 480;
  for (let i = 0; i < x.length; i++) out[i] = g * x[i] * Math.min(1, i / ease, (x.length - i) / ease); return out;
}
$("wav").onclick = async () => {
  const s = await song(), b = new DataView(new ArrayBuffer(44)); [..."RIFF"].forEach((c, i) => b.setUint8(i, c.charCodeAt())); [..."WAVEfmt "].forEach((c, i) => b.setUint8(8 + i, c.charCodeAt())); [..."data"].forEach((c, i) => b.setUint8(36 + i, c.charCodeAt()));
  b.setUint32(4, 36 + s.byteLength, true); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true); b.setUint32(24, 48000, true); b.setUint32(28, 96000, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); b.setUint32(40, s.byteLength, true);
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([b, s], { type: "audio/wav" })); a.download = `sstv-${call("mycall").replace(/\W/g, "-") || "card"}-${MODES[$("sendmode").value].name.replace(/ /g, "")}.wav`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 9000);
};
const post = (path, body) => api(path, { method: "POST", headers: { "X-Postcard": "1" }, body });
async function send() {
  if (onAir) { sendSay("Stopping…"); post("halt").catch(() => {}); return; }
  const why = hindrance(); if (why) return sendSay(why, true);
  onAir = true; $("send").disabled = true; sendSay("Preparing the card…"); await new Promise((f) => setTimeout(f, 30));
  let end = "", beats = 0;
  try {
    const q = new URLSearchParams({ khz: cat.khz, side: cat.side, port: $("pttport").value, out: $("txout").value }), a = await post(`send?${q}`, await song());
    if (!a.ok) end = await a.text();
    else {
      $("send").disabled = false; $("send").classList.add("onair"); $("sendsay").textContent = "Stop sending"; $("going").hidden = false; const was = $("state").dataset.is, said = $("state").lastElementChild.textContent; state("air", "On the air");
      for (;;) {
        await new Promise((f) => setTimeout(f, 400));
        // Should the dial be turned away or the radio fall silent, stop.
        if (!cat || cat.fresh() > 6000) { end = "The radio's frequency was lost, so sending was stopped."; post("halt").catch(() => {}); }
        else if (!Object.entries(station.spots).some(([k, s]) => Math.abs(cat.khz - k) <= station.around && cat.side === s)) { end = "The radio was tuned away, so sending was stopped."; post("halt").catch(() => {}); }
        const s = await (await post("beat")).json(); beats++; $("going").style.setProperty("--at", s.of ? s.at / s.of : 0); if (!end) sendSay(`On the air: ${clock(Math.max(0, s.of - s.at))} left`);
        if (!s.sending) { end ||= s.why || "Sent."; break; }
      }
      state(live ? was : "off", live ? said : "Not listening");
    }
  } catch { end = beats ? "hf-postcard stopped answering. It lets go of the radio by itself within seconds: check that the radio is receiving." : "hf-postcard isn't answering, so nothing was sent."; }
  onAir = false; $("send").classList.remove("onair"); $("sendsay").textContent = "Send on the air"; $("going").hidden = true; $("send").disabled = !!hindrance(); $("sendwhy").dataset.hold = "1"; sendSay(end, end !== "Sent." && end !== "Stopped.");
}
$("send").onclick = send;
addEventListener("beforeunload", (e) => { if (onAir) e.preventDefault(); });
async function askStation() {
  await localReady; if (!local) return; try { station = await (await api("station")).json(); } catch { return; }
  for (const [id, list, best] of [["pttport", station.ports, (x) => x.keys], ["txout", station.outputs, (x) => USB.test(x.name)]]) {
    const had = $(id).value || keep.get("tx." + id); $(id).replaceChildren(...list.map((x) => new Option(x.name, x.id))); const pick = list.find((x) => x.id === had) ?? list.find(best) ?? list[0]; if (pick) $(id).value = pick.id;
    $(id).onchange = () => keep.set("tx." + id, $(id).value);
  }
  ready2();
}
$("rig").ontoggle = () => { if ($("rig").open) askStation(); };
setInterval(() => { if (!onAir && !$("sendwhy").dataset.hold) ready2(); else if (!onAir) $("send").disabled = !!hindrance(); }, 1000);

/* ---- a KiwiSDR ---- */
const SPOTS = [["80 m", 3735, "lsb"], ["40 m", 7165, "lsb"], ["20 m", 14230, "usb"], ["15 m", 21340, "usb"], ["10 m", 28680, "usb"]];
for (const [band, khz, side] of SPOTS) { const b = document.createElement("button"); b.type = "button"; b.dataset.khz = khz; b.innerHTML = `${khz}<small>${band}</small>`; b.onclick = () => { $("khz").value = khz; $("side").value = side; lit(); }; $("spots").append(b); }
const lit = () => { for (const b of $("spots").children) b.classList.toggle("on", Number(b.dataset.khz) === Number($("khz").value)); };
$("khz").oninput = () => { $("side").value = Number($("khz").value) < 10000 ? "lsb" : "usb"; lit(); };
$("sdr").onclick = () => { $("kiwisays").textContent = ""; $("kiwiat").value ||= keep.get("kiwi") ?? ""; lit(); $("kiwi").showModal(); };
$("kiwino").onclick = () => $("kiwi").close();
$("kiwiform").onsubmit = async (e) => {
  e.preventDefault(); const no = (t) => { $("kiwisays").textContent = t; }, typed = $("kiwiat").value.trim(), khz = Number($("khz").value), side = $("side").value;
  let url; try { url = new URL(/^\w+:\/\//.test(typed) ? typed : `http://${typed}`); } catch { return no("Paste the receiver's address, a name and a port, as its own tab shows it."); }
  if (!(khz >= 100 && khz <= 30000)) return no("Give a frequency between 100 and 30000 kHz.");
  const secure = url.protocol === "https:"; if (location.protocol === "https:" && !secure) return no("This page came over https, and from there a browser opens no plain connection, which nearly every KiwiSDR has. Run the page from this computer, or open the KiwiSDR in a tab and use Browser tab.");
  const port = url.port || (/^\w+:\/\//.test(typed) ? (secure ? 443 : 80) : 8073);
  try { await sound(); } catch (err) { return no(err.message); }
  keep.set("kiwi", typed); $("kiwi").close(); kiwi(url.hostname, port, secure, khz, side);
};
const STEPS = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767];
const REFUSED = { 1: "wants a password, or its free channels are taken", 2: "is still starting up", 5: "takes one connection from an address, and its own tab is one: close that tab", 6: "is being updated" };
function kiwi(host, port, secure, khz, side) {
  const mine = opening(`${host}, ${khz} kHz ${side.toUpperCase()}`); again = null; runs.get(mine).khz = khz; state("live", "Connecting");
  const player = new AudioWorkletNode(ctx, "player", { numberOfInputs: 0, outputChannelCount: [1] }), volume = ctx.createGain(); player.connect(volume).connect(ctx.destination);
  const mute = $("mute"); mute.hidden = false; const set = (off) => { volume.gain.value = off ? 0 : 0.7; mute.textContent = off ? "Unmute" : "Mute"; mute.setAttribute("aria-pressed", off); keep.set("mute", off ? "1" : ""); }; set(!!keep.get("mute")); mute.onclick = () => set(volume.gain.value > 0);
  let socket, any = false, rate = 12000, kept = 0; const bail = (t) => { if (mine === run) failed(t); };
  try { socket = new WebSocket(`${secure ? "wss" : "ws"}://${host}:${port}/${Math.floor(Date.now() / 1000)}/SND`); } catch (e) { player.disconnect(); return bail(`No connection to ${host}: ${e.message}`); }
  socket.binaryType = "arraybuffer"; const tell = (t) => { if (socket.readyState === 1) socket.send(t); };
  const late = setTimeout(() => { if (!any) bail(`${host} sent no sound. Is the address right?`); }, 9000), ad = { i: 0, p: 0 };
  close = () => { kiwiTune = null; showDial(); clearTimeout(late); socket.onclose = socket.onmessage = null; socket.close(); player.disconnect(); volume.disconnect(); mute.hidden = true; };
  kiwiTune = (k, s) => { runs.get(mine).khz = khz = k; side = s; $("now").textContent = `${host}, ${k} kHz ${s.toUpperCase()}`; tell(`SET mod=${s} low_cut=${s === "usb" ? 300 : -2800} high_cut=${s === "usb" ? 2800 : -300} freq=${k.toFixed(3)}`); };
  dial = { khz, side }; showDial();
  const told = (name, value) => {
    if (name === "audio_rate") { rate = Number(value) || rate; tell(`SET AR OK in=${rate} out=44100`); }
    else if (name === "sample_rate") for (const t of ["SET squelch=0 max=0", "SET genattn=0", "SET gen=0 mix=-1", "SET ident_user=postcard", `SET mod=${side} low_cut=${side === "usb" ? 300 : -2800} high_cut=${side === "usb" ? 2800 : -300} freq=${khz.toFixed(3)}`, "SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50", "SET compression=0", "SET keepalive"]) tell(t);
    else if (name === "too_busy") bail(`All ${value} channels of ${host} are taken.`); else if (name === "badp" && value !== "0") bail(`${host} ${REFUSED[value] ?? "refused the connection"}.`);
    else if (name === "down") bail(`${host} is down for now.`); else if (name === "redirect") bail(`${host} sends its listeners on to ${decodeURIComponent(value)}.`);
  };
  socket.onopen = () => tell("SET auth t=kiwi p=");
  socket.onmessage = ({ data }) => {
    if (mine !== run || data.byteLength < 4) return; const bytes = new Uint8Array(data), tag = String.fromCharCode(...bytes.subarray(0, 3));
    if (tag === "MSG") { for (const pair of new TextDecoder().decode(bytes.subarray(4)).split(" ")) { const [n, ...v] = pair.split("="); told(n, v.join("=")); if (mine !== run || !live) return; } return; }
    if (tag !== "SND" || data.byteLength <= 10) return; const v = new DataView(data, 3), flags = v.getUint8(0); if (flags & 8) return; let s;
    if (flags & 16) { s = new Float32Array(2 * (v.byteLength - 7)); let to = 0; for (let at = 7; at < v.byteLength; at++) for (const c of [v.getUint8(at) & 15, v.getUint8(at) >> 4]) {
      const q = STEPS[ad.i]; ad.i = Math.min(88, Math.max(0, ad.i + [-1, -1, -1, -1, 2, 4, 6, 8][c & 7])); const d = (q >> 3) + (c & 1 ? q >> 2 : 0) + (c & 2 ? q >> 1 : 0) + (c & 4 ? q : 0); ad.p = Math.min(32767, Math.max(-32768, ad.p + (c & 8 ? -d : d))); s[to++] = ad.p / 32768; } }
    else { s = new Float32Array((v.byteLength - 7) >> 1); for (let i = 0; i < s.length; i++) s[i] = v.getInt16(7 + 2 * i, (flags & 128) !== 0) / 32768; }
    if (!any) { any = true; clearTimeout(late); if (!picture) state("live", "Listening"); }
    lastBlock = performance.now(); player.port.postMessage({ rate, samples: s }); feed(s, rate, mine);
    if (lastBlock - kept > 1000) { kept = lastBlock; tell("SET keepalive"); }
  };
  socket.onclose = () => bail(any ? `${host} closed the connection.` : `No connection to ${host}. Is the address right, and is the receiver up?`);
}

/* ---- what has come in, kept in this browser ---- */
let db = null, cards = [], shown = null;
const table = (how) => db?.transaction("cards", how).objectStore("cards");
{ let ask; try { ask = indexedDB.open("postcard", 1); ask.onupgradeneeded = () => ask.result.createObjectStore("cards", { keyPath: "id" }); ask.onsuccess = () => { db = ask.result; const all = table("readonly").getAll(); all.onsuccess = () => { cards = [...cards, ...all.result.reverse()]; album(); }; }; } catch { /* kept until the page closes */ } }
const freeId = (t) => { while (cards.some((c) => c.id === t) || gone.some((c) => c.id === t)) t++; return t; };
const png = (d, { w, h, rows }) => { const c = document.createElement("canvas"); c.width = w; c.height = rows; c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(d), w, h), 0, 0); return new Promise((r) => c.toBlob(r, "image/png")); };
async function store(e, snr, from) {
  const views = []; for (const [name, d] of [["Mended", e.mended], ["Cleaned", e.tidy], ["As received", e.data]]) if (d) views.push({ name, blob: await png(d, e) });
  const whole = from.sound ? new Uint8Array(await from.sound.arrayBuffer()) : e.sound; // a card's own file stays whole, however little of it was used now
  const id = freeId(from.time ?? Date.now()), item = { id, mode: e.mode, w: e.w, h: e.h, rows: e.rows, complete: e.complete, snr, khz: from.khz ?? null, source: from.source ?? "", blob: views[0].blob, views, again: from.again, net: e.mended && e.net || undefined };
  item.sound = noted(whole, { TITLE: `SSTV ${e.mode}${item.khz ? `, ${item.khz} kHz` : ""}`, DATE: new Date(id).toISOString(), MODE: e.mode, ...(item.khz ? { KHZ: item.khz } : {}), COMMENT: "What hf-postcard heard of this card. Drop it on the page to decode it again." });
  cards.push(item); cards.sort((a, b) => b.id - a.id); album(item); const lost = () => say("There is no more room for cards in this browser. Save this one as PNG and FLAC, or delete others.", true);
  try { const t = table("readwrite"); if (t) { t.put(item); t.transaction.onabort = lost; } } catch { lost(); } return item;
}
async function addEnhanced(c, d) {                 // comes some seconds after the card
  const blob = await png(d, c); c.views.splice(1, 0, { name: "Enhanced", blob }); if (shown === c) { if (view) view++; bigStages(); }
  if (cards.includes(c)) { try { table("readwrite")?.put(c); } catch { /* there until the page closes */ } }
}
const when = (id) => new Date(id).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const day = (id) => new Date(id).toLocaleDateString(undefined, { dateStyle: "medium" });
const about = (c) => [when(c.id), c.khz && `${c.khz} kHz`, c.complete ? "" : `${c.rows} of ${c.h} lines`, c.again && `decoded again${day(c.again) === day(c.id) ? "" : ` on ${day(c.again)}`}`, c.net && `mended with ${c.net}`].filter(Boolean).join(", ");
const room = () => { const n = cards.reduce((n, c) => n + (c.sound?.size ?? 0) + viewsOf(c).reduce((n, v) => n + v.blob.size, 0), 0) / 1e6; return n < 0.95 ? "" : `, ${Math.round(n)} MB with their sound`; };
let picking = null;                                // the cards ticked, while several are being chosen
function album(fresh) {
  if (!cards.length) picking = null;
  $("none").hidden = cards.length > 0; $("count").textContent = cards.length ? `${cards.length} kept in this browser${room()}` : "";
  $("pickcards").hidden = !cards.length || !!picking; $("picktools").hidden = !picking;
  if (picking) { $("pickdrop").textContent = picking.size ? `Delete ${picking.size}` : "Delete"; $("pickdrop").disabled = !picking.size; $("pickall").textContent = picking.size === cards.length ? "Select none" : "Select all"; }
  for (const i of $("album").querySelectorAll("img")) URL.revokeObjectURL(i.src);
  $("album").replaceChildren(...cards.map((c, n) => {
    const box = document.createElement("div"), b = document.createElement("button"), i = new Image(), m = document.createElement("b"), t = document.createElement("span"), x = document.createElement("button");
    box.className = "got" + (fresh === c ? " new" : "") + (picking?.has(c) ? " ticked" : ""); b.className = "face"; i.src = URL.createObjectURL(c.blob); i.alt = ""; m.textContent = c.mode; t.textContent = about(c); b.append(i, m, t);
    if (picking) { b.setAttribute("aria-pressed", picking.has(c)); b.onclick = () => { if (!picking.delete(c)) picking.add(c); album(); $("album").children[n]?.querySelector(".face").focus(); }; }
    else { b.onclick = () => show(c); x.className = "bin"; x.title = "Delete this card"; x.setAttribute("aria-label", `Delete the ${c.mode} card of ${when(c.id)}`); x.innerHTML = BIN; x.onclick = () => discard([c]); }
    box.append(b, ...(picking ? [] : [x])); return box;
  }));
}
const BIN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';
/* Gone from the page and the browser's store at once; Undo puts them back. */
let gone = [], undoing = 0;
function discard(list) {
  gone = list; const out = new Set(list); cards = cards.filter((c) => !out.has(c)); picking = null;
  try { const t = table("readwrite"); for (const c of list) t?.delete(c.id); t?.transaction.commit?.(); } catch { /* gone from the page all the same */ }
  album(); $("undosay").textContent = list.length === 1 ? "Card deleted" : `${list.length} cards deleted`; $("undo").hidden = false; clearTimeout(undoing); undoing = setTimeout(() => { $("undo").hidden = true; gone = []; }, 10000);
}
$("undoit").onclick = () => {
  clearTimeout(undoing); $("undo").hidden = true; cards = [...cards, ...gone].sort((a, b) => b.id - a.id);
  try { const t = table("readwrite"); for (const c of gone) t?.put(c); t?.transaction.commit?.(); } catch { /* back on the page only */ } gone = []; album();
};
$("pickcards").onclick = () => { picking = new Set(); album(); $("pickall").focus(); };
$("pickno").onclick = () => { picking = null; album(); };
$("pickall").onclick = () => { picking = picking.size === cards.length ? new Set() : new Set(cards); album(); };
$("pickdrop").onclick = () => discard([...picking]);
const viewsOf = (c) => c.views ?? [{ name: "Cleaned", blob: c.blob }, ...(c.heard ? [{ name: "As received", blob: c.heard }] : [])];
let view = 0, bigRaw = null; const big = $("bigimg"), bigPen = big.getContext("2d", { willReadFrequently: true });
function drawBig() { if (bigRaw) bigPen.putImageData(new ImageData(asItIs(viewsOf(shown)[view].name) ? bigRaw.data : sharpen(bigRaw.data, bigRaw.width, bigRaw.height, fine()), bigRaw.width, bigRaw.height), 0, 0); }
const bigStages = () => stages("bigviews", viewsOf(shown).map((v) => v.name), view, look2);
async function look2(n) {
  const v = viewsOf(shown), of = shown; view = n; bigStages(); $("bigfine").disabled = asItIs(v[view].name);
  $("viewsays").textContent = `${TELL[v[view].name]}${v[0].name === "Cleaned" && Object.values(MODES).find((m) => m.name === shown.mode)?.mends === false ? " There is no mended picture: networks mend Scottie, Martin and similar modes only." : ""}`;
  const im = await createImageBitmap(v[view].blob); if (of !== shown) return; big.width = im.width; big.height = im.height; bigPen.drawImage(im, 0, 0); bigRaw = bigPen.getImageData(0, 0, im.width, im.height); drawBig();
}
function show(c) {
  shown = c; $("asnet").value = $("net").value; look2(0); $("bigmode").textContent = c.mode; $("bigtext").textContent = `${about(c)}, from ${c.source}`;
  quiet(); $("tape").hidden = !c.sound; tapeSay(c.sound ? "" : "This card was kept before the page saved the sound too."); if (c.sound) $("play").src = URL.createObjectURL(c.sound); if (!$("big").open) $("big").showModal();
}
function quiet() { const p = $("play"); p.pause(); if (p.src) { URL.revokeObjectURL(p.src); p.removeAttribute("src"); p.load(); } }
$("big").onclose = quiet;
$("shut").onclick = () => $("big").close(); $("big").onclick = (e) => { if (e.target === $("big")) $("big").close(); };
const fileName = (c) => `sstv-${new Date(c.id).toISOString().slice(0, 16).replace(/[-:]/g, "").replace("T", "-")}Z-${c.mode.replace(/ /g, "")}`;
function save(blob, name) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 9000); }
$("save").onclick = async () => save(await new Promise((f) => big.toBlob(f, "image/png")), `${fileName(shown)}${{ "As received": "-received", Cleaned: "-cleaned", Enhanced: "-enhanced" }[viewsOf(shown)[view].name] ?? ""}.png`);
$("flac").onclick = () => save(shown.sound, `${fileName(shown)}.flac`);
$("drop").onclick = () => { $("big").close(); discard([shown]); };

/* ---- decoding a card's sound again: with today's receiver, another mode or another network ---- */
const tapeSay = (text, problem = false) => { $("tapesays").textContent = text; $("tapesays").classList.toggle("problem", problem); };
for (const g of $("modes").querySelectorAll("optgroup")) $("asmode").append(g.cloneNode(true));
/* Networks: the page's own, and those brought as files, which stay in this
   browser. One is chosen for all that is received, and one for Decode again.
   A choice is written "=name", or "~name" for the first network in the file
   without the second, which enhances; the page's own has no name, and "" is all
   of it. Or it is "none". */
let nets = [], own = null, using = keep.get("net") ?? "", shelf = null; const MORE = " + Enhanced", NOT = (name) => `${name} isn't a network that this page can use.`;
const shelve = (how) => { try { const t = shelf?.transaction("nets", "readwrite"); if (t) { how(t.objectStore("nets")); t.onabort = () => say("There is no room to keep this network in the browser. It stays until the page is closed.", true); } } catch { /* there until the page closes */ } };
function firstOf(bytes) {                          // the first network in a file: what it says of itself, and where it ends
  const end = bytes.indexOf(10) + 1, head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end))); return [head, end + 2 * head.sizes.reduce((a, b) => a + b, 0)];
}
function kindOf(bytes) {                           // what is in the file, or nothing if it is none
  try {
    const [head, whole] = firstOf(bytes), kind = [, "U-Net", "U-Net", "Conformer", "U-Net from Received", "Conformer from Received"][head.postcard_net];
    return kind && bytes.length >= whole ? kind + (bytes.length > whole ? MORE : "") : "";
  } catch { return ""; }
}
function listNets() {
  for (const id of ["net", "asnet"]) {
    const s = $(id), was = id === "net" ? using : s.value, ways = (n, name, all) => [new Option(name + n.kind, all), ...n.kind.endsWith(MORE) ? [new Option(`${name}${n.kind.slice(0, -MORE.length)} only`, `~${n.name}`)] : []];
    s.replaceChildren(...own?.kind ? ways(own, "Network: built in, ", "") : [new Option("Network: built in", "")], ...nets.flatMap((n) => ways(n, `${n.name}: `, `=${n.name}`)), new Option("Network: none, cleaned only", "none"), new Option("Add a network file…", "add")); s.value = was; if (s.selectedIndex < 0) s.value = "";
    if (id === "net" && /^[=~]./.test(s.value)) s.add(new Option(`Remove ${s.value.slice(1)}`, "remove"));
  }
}
function netOf(value) {                            // what the worker is to be given; nothing for all of the page's own
  if (value === "none") return { none: true }; if (!value) return null;
  const only = value[0] === "~", n = value === "~" ? own : nets.find((n) => n.name === value.slice(1)); if (!n || only && !n.kind.endsWith(MORE)) return null;
  return { name: n.name, only, bytes: only ? n.bytes.slice(0, firstOf(n.bytes)[1]) : n.bytes };
}
function useNet(value) {                           // for all that is received from now on
  const n = netOf(value); using = n ? value : ""; keep.set("net", using); listNets(); engine.postMessage({ do: "network", ...n }); return n;
}
async function bring(file, open = $("big").open) {
  const bytes = new Uint8Array(await file.arrayBuffer()), n = { name: file.name, kind: kindOf(bytes), bytes }; if (!n.kind) return open ? tapeSay(NOT(n.name), true) : say(NOT(n.name), true);
  nets = [...nets.filter((o) => o.name !== n.name), n]; shelve((s) => s.put(n)); listNets();
  if (open) { $("asnet").value = `=${n.name}`; if (/^[=~]/.test(using) && using.slice(1) === n.name) useNet(netOf(using) ? using : `=${n.name}`); } else { useNet(`=${n.name}`); say(`Cards are now mended with ${n.name}. To compare it on a card that is kept, open the card and press Decode again.`); }
}
$("net").onchange = () => {
  const v = $("net").value; if (v === "add") { $("net").value = using; return $("netfile").click(); }
  if (v === "remove") { const name = using.slice(1); nets = nets.filter((n) => n.name !== name); shelve((s) => s.delete(name)); useNet(""); return say(`${name} is removed. Cards are now mended with the network that is built in.`); }
  const n = useNet(v); say(n?.none ? "Cards are now only cleaned, by calculation. No network is used." : `Cards are now mended with ${n?.name || "the network that is built in"}${n?.only ? ", and not enhanced" : ""}.`);
};
$("asnet").onchange = () => { if ($("asnet").value === "add") { $("asnet").value = $("net").value; $("netfile").click(); } };
$("netfile").onchange = () => { if ($("netfile").files[0]) bring($("netfile").files[0]); $("netfile").value = ""; };
listNets(); if (using === "none") useNet(using);
{ let ask; try { ask = indexedDB.open("postcard-networks", 1); ask.onupgradeneeded = () => ask.result.createObjectStore("nets", { keyPath: "name" }); ask.onsuccess = () => { shelf = ask.result; const all = shelf.transaction("nets").objectStore("nets").getAll(); all.onsuccess = () => { nets = [...all.result, ...nets]; listNets(); if (/^[=~]./.test(using)) useNet(using); }; }; } catch { /* kept until the page closes */ } }
/* On a thread of its own, so that the radio is still listened to. The new
   card stands beside the old one: which is better is for the eye to say. */
async function decodeAgain(c, mode, given, tell) {
  const { samples, rate } = await samplesOf(c.sound), was = Object.values(MODES).find((m) => m.name === c.mode)?.id ?? "", w = new Worker(new URL("worker.js", import.meta.url), { type: "module" }); let snr = 0, card = null, more = 0, over = false;
  try {
    return await new Promise((done, no) => {
      w.onerror = (e) => no(new Error(e.message || "The decoder stopped.")); w.onmessage = async ({ data: e }) => {
        if (e.type === "ready") { if (given) w.postMessage({ do: "network", ...given }); if (mode) w.postMessage({ do: "choose", id: mode }); w.postMessage({ do: "file", samples, rate, job: 1, sure: !mode || mode === was ? was : "" }, [samples.buffer]); }
        else if (e.type === "failed") no(new Error(e.why)); else if (e.type === "nonet") no(new Error(NOT(given.name)));
        else if (e.type === "progress") tell(e.at); else if (e.type === "sync") snr = e.snr;
        // Of more than one card in it, the first is the one: the others are its echo in the noise.
        else if (e.type === "end" && e.data && !card) { more = e.coming; card = store(e, snr, { source: c.source, khz: c.khz, time: c.id, sound: c.sound, again: Date.now() }); }
        else if (e.type === "enhanced" && e.card === more) { await addEnhanced(await card, e.data); more = 0; if (over) done(await card); }
        else if (e.type === "done") { over = true; if (more) tell(2); else done(await card); }
      };
    });
  } finally { w.terminate(); }
}
$("again").onclick = async () => {
  const c = shown, given = netOf($("asnet").value), here = () => shown === c && $("big").open, tell = (t, problem) => { if (here()) tapeSay(t, problem); }; $("again").disabled = true; tell("Decoding…");
  try {
    const card = await decodeAgain(c, $("asmode").value, given, (at) => tell(at < 1 ? `Decoding… ${Math.round(100 * at)}%` : at < 2 ? "Cleaning the picture…" : "Enhancing the picture…"));
    if (!card) tell("No picture was found in the sound with these settings.", true); else if (here()) { show(card); tapeSay(`This is the new one. The card from before is kept beside it.${given?.name && !card.net ? ` ${given.name} had no part in it: networks mend Scottie, Martin and similar modes only.` : ""}`); }
  } catch (e) { tell(e.message, true); $("asnet").value = ""; }
  $("again").disabled = false;
};
askStation(); words("cq");
