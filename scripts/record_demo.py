"""Record the demo video from the real page (macOS, needs Google Chrome and Swift).

The page runs inside a temporary headless Chrome. Every tap goes to the real demo and
every number on screen is read from the demo or from results/, never typed here.
The story: tag 2 wheat plants and 4 weeds, then add the next two wheat plants in field
order (not picked for their effect), then show the results over many trials.

Usage: start the demo server, then
  uv run python scripts/record_demo.py                       # silent: docs/demo.mp4
  uv run python scripts/record_demo.py --voice docs/narration  # spoken: docs/demo_narrated.mp4
--voice takes a folder of recorded lines (audio files plus lines.json with the exact text of
each) or the name of a macOS voice from `say -v '?'`. Writes the video, plus results/demo_video/ (or
demo_video_narrated/) with the numbers shown, the narration with times, and run details.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import websockets

from plant_label_qa.config import CROPS, REPO_ROOT, RESULTS_DIR
from plant_label_qa.experiments import load_default, write_run_json

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FPS, WIDTH, HEIGHT, CAPTION = 30, 1280, 720, 84
RATE, GAP = 44100, 0.35          # audio samples per second; pause between spoken lines
MAX_BYTES = 9_300_000            # stay under common 10 MB upload limits
CROP, SIZE = "Common wheat", 600
WEED_PLANTS = (1, 2, 8, 16)      # the README example

HOST = """<!doctype html><meta charset=utf-8><style>
*{box-sizing:border-box} body{margin:0;width:%(w)dpx;height:%(h)dpx;overflow:hidden;background:#fff;color:#000;
 font-family:"Avenir Next",Avenir,system-ui,sans-serif}
iframe{position:absolute;left:0;top:0;width:%(w)dpx;height:%(app)dpx;border:0}
#cap{position:absolute;left:0;right:0;bottom:0;height:%(cap)dpx;border-top:2px solid #000;display:flex;align-items:center;
 padding:0 32px;font-weight:600;font-size:25px;line-height:1.2;background:#fff}
#dot{position:absolute;left:0;top:0;width:34px;height:34px;margin:-17px;border-radius:50%%;background:rgba(255,255,255,.88);
 border:4px solid #000;z-index:5;opacity:0}
#card{position:absolute;inset:0;background:#fff;z-index:9;display:none;padding:56px 72px;flex-direction:column;justify-content:center}
#card h1{font:600 60px/1.08 "Avenir Next Condensed","Avenir Next",sans-serif;margin:0 0 22px;max-width:1080px}
#card p{font-size:27px;line-height:1.4;margin:0 0 14px;max-width:1050px} #card .small{font-size:19px;color:#3d424a}
#card li{font-size:28px;line-height:1.35;margin:0 0 20px} #card ul{margin:0;padding:0;list-style:none;max-width:1080px}
#card li b{display:block}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:64px;margin:4px 0 18px}
.charts h2{font-size:25px;font-weight:600;margin:0 0 10px} .grp{margin:0 0 12px} .grp>span{font-size:19px;font-weight:600}
.row{display:grid;grid-template-columns:142px 1fr 62px;align-items:center;gap:10px;font-size:17px;height:29px}
.track{position:relative;height:20px} .bar{position:absolute;left:0;top:0;bottom:0} .ci{position:absolute;top:9px;height:2px;background:#000}
.row b{font-size:20px;text-align:right}
</style><iframe id=app src="/"></iframe><div id=dot></div><div id=cap></div><div id=card></div>"""

HELPERS = """
window.A = () => document.getElementById('app').contentWindow;
window.D = () => document.getElementById('app').contentDocument;
window.tile = n => D().querySelector(`#field .plant[data-number="${n}"]`);
window.center = el => { const r = el.getBoundingClientRect(); return [r.left + r.width/2, r.top + r.height/2]; };
window.dot = (x, y, s=1, o=1) => { const d = document.getElementById('dot');
  d.style.transform = `translate(${x}px,${y}px) scale(${s})`; d.style.opacity = o; };
window.ready = async () => { const seen = [...D().images].filter(i => { const r = i.getBoundingClientRect();
    return r.bottom > 0 && r.top < A().innerHeight; });
  await Promise.all(seen.map(i => i.decode().catch(() => {}))); };
"""


class Recorder:
    def __init__(self, ws, folder: Path, voice: str | None):
        self.ws, self.folder, self.n, self.frames, self.pos = ws, folder, 0, [], (640.0, 560.0)
        self.voice, self.lines, self.quiet_at = voice, [], 0.0

    @property
    def now(self) -> float:
        return sum(hold for _, hold in self.frames) / FPS

    def wait_for_voice(self, gap: float = GAP):
        """Hold the last frame until the current spoken line has finished."""
        short = self.quiet_at + gap - self.now
        if self.voice and self.lines and short > 0:
            path, hold = self.frames[-1]
            self.frames[-1] = (path, hold + round(short * FPS) + 1)

    def say(self, text: str, delay: float = 0.0):
        """Speak a line from this point in the video. Does nothing in the silent version."""
        if not self.voice:
            return
        self.wait_for_voice()
        path = self.folder / f"line{len(self.lines):02d}.wav"
        if Path(self.voice).is_dir():
            listed = json.loads((Path(self.voice) / "lines.json").read_text())["lines"]
            file = next((line["file"] for line in listed if line["text"] == text), None)
            if file is None:  # never speak a number that no longer matches the results
                raise SystemExit(f"{self.voice}/lines.json has no recording of: {text}")
            subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1",
                            Path(self.voice) / file, path], check=True)
        else:
            subprocess.run(["say", "-v", self.voice, "-r", "178", "-o", path, "--file-format=WAVE",
                            f"--data-format=LEI16@{RATE}", text], check=True)
        with wave.open(str(path)) as w:
            samples = tidy(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16))
        start = self.now + delay
        self.lines.append({"start": round(start, 2), "end": round(start + len(samples) / RATE, 2), "text": text,
                           "samples": samples})
        self.quiet_at = start + len(samples) / RATE

    def write_audio(self, path: Path):
        track = np.zeros(int(self.now * RATE), dtype=np.int32)
        for line in self.lines:
            i = int(line["start"] * RATE)
            track[i:i + len(line["samples"])] += line["samples"][:len(track) - i]
        with wave.open(str(path.with_suffix(".wav")), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(np.clip(track, -32768, 32767).astype(np.int16).tobytes())
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "96000", path.with_suffix(".wav"), path], check=True)

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(m["error"])
                return m["result"]

    async def js(self, code):
        r = await self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"]["exception"].get("description"))
        return r["result"].get("value")

    async def snap(self, hold: int = 1):
        img = await self.call("Page.captureScreenshot", format="jpeg", quality=93)
        path = self.folder / f"{len(self.frames):05d}.jpg"
        path.write_bytes(base64.b64decode(img["data"]))
        self.frames.append((path, hold))

    async def hold(self, seconds):
        await self.js("dot(0, 0, 1, 0); ready()")
        await self.snap(round(seconds * FPS))

    async def caption(self, text):
        await self.js(f"document.getElementById('cap').textContent = {json.dumps(text)}")

    @staticmethod
    def ease(t):
        return t * t * (3 - 2 * t)

    async def move(self, target: str, seconds=0.5):
        x1, y1 = await self.js(f"center({target})")
        x0, y0 = self.pos
        steps = round(seconds * FPS)
        for i in range(1, steps + 1):
            t = self.ease(i / steps)
            await self.js(f"dot({x0 + (x1 - x0) * t},{y0 + (y1 - y0) * t})")
            await self.snap()
        self.pos = (x1, y1)

    async def tap(self, target: str, seconds=0.5, settle=0.35):
        await self.move(target, seconds)
        x, y = self.pos
        await self.js(f"dot({x},{y},0.7)")
        await self.snap(3)
        await self.js(f"{target}.click()")
        await asyncio.sleep(0.6)           # let the server answer
        await self.js("ready()")
        await self.js(f"dot({x},{y},1)")
        await self.snap(round(settle * FPS))

    async def scroll(self, box: str, top: str, seconds=0.9):
        a = await self.js(f"{box}.scrollTop")
        b = await self.js(f"Math.max(0, Math.min({box}.scrollHeight - {box}.clientHeight, {top}))")
        await self.js("dot(0, 0, 1, 0)")
        steps = round(seconds * FPS)
        for i in range(1, steps + 1):
            await self.js(f"{box}.scrollTop = {a + (b - a) * self.ease(i / steps)}")
            if i % 5 == 0:
                await self.js("ready()")
            await self.snap()

    async def card(self, html, seconds):
        await self.js(f"(() => {{ const c = document.getElementById('card'); c.innerHTML = {json.dumps(html)}; c.style.display = 'flex'; }})()")
        await self.snap(round(seconds * FPS))

    async def close_card(self):
        await self.js("document.getElementById('card').style.display = 'none'")


def mix_card() -> tuple[str, list[dict]]:
    """Bars for the main finding, read from the tag-next results."""
    d = pd.read_csv(RESULTS_DIR / "tagnext" / "summary.csv")
    last = d["round"].max()
    d = d[(d["round"] == last) & (d.rule == "nearest")].set_index(["crop", "arm"])
    top, html, used = 0.60, "", []
    for col, title, colour in (("crop_kill", "Crop killed", "#2f6bff"), ("weed_miss", "Weeds missed", "#ff6a13")):
        html += f"<div><h2>{title}</h2>"
        for crop in CROPS:
            html += f"<div class=grp><span>{crop}</span>"
            for arm, label in (("random", "Random tags"), ("random_balanced", "Every other a crop")):
                r = d.loc[(crop, arm)]
                m, lo, hi = (float(r[f"{col}_{k}"]) for k in ("mean", "lo", "hi"))
                used.append({"crop": crop, "strategy": arm, "measure": col, "mean": m, "lo": lo, "hi": hi,
                             "n_trials": int(r.n_trials)})
                html += (f"<div class=row><span>{label}</span><span class=track><span class=bar style='width:{m / top:.2%};"
                         f"background:{colour};opacity:{1 if arm == 'random_balanced' else .45}'></span><span class=ci style='left:{lo / top:.2%};"
                         f"width:{(hi - lo) / top:.2%}'></span></span><b>{m:.1%}</b></div>")
            html += "</div>"
        html += "</div>"
    trials = used[0]["n_trials"]
    return (f"<h1 style='font-size:48px;margin-bottom:14px'>Tagging a crop every other time kills far less crop, but misses more weeds</h1>"
            f"<div class=charts>{html}</div><p class=small>Averages after adding {last} tags to the first 4. {trials} trials per crop; "
            "black lines are 95% intervals. Plants labelled by their nearest tag.</p>"), used


def tidy(samples: np.ndarray, level: float = 0.12, floor: float = 0.012) -> np.ndarray:
    """Trim silence at both ends and bring every line to the same loudness."""
    x = samples.astype(np.float64) / 32768
    loud = np.flatnonzero(np.abs(x) > floor)
    pad = int(0.06 * RATE)
    x = x[max(0, loud[0] - pad):loud[-1] + 2 * pad]
    # A few sharp peaks would otherwise keep a whole line quiet, so round them off smoothly.
    knee, top = 0.5, 0.89
    for _ in range(4):
        x = x * (level / np.sqrt(np.mean(x ** 2)))
        over = np.abs(x) > knee
        x[over] = np.sign(x[over]) * (knee + (top - knee) * np.tanh((np.abs(x[over]) - knee) / (top - knee)))
    return (x * 32767).astype(np.int16)


def spoken(percent: str) -> str:
    """'37.0%' -> '37 percent', so the voice does not read out a trailing zero."""
    return f"{float(percent.rstrip('%')):g} percent"


async def story(r: Recorder, seed: int, wheat: list[int]) -> dict:
    shown = {}
    panel, field = "D().getElementById('panel')", "D().querySelector('main.field')"
    numbers = """(() => { const b = [...D().querySelectorAll('#truth-body .key b')].map(e => e.textContent);
      return {estimate: D().getElementById('accuracy-value').textContent, crop_killed: b[0], weeds_missed: b[1],
              sentence: D().querySelector('#truth-body .quiet').textContent}; })()"""

    r.say("A farmer tags a few plants, and the weeding machine decides the rest. Can you tell whether those tags are good, before it runs?", 0.4)
    await r.card("<h1>A farmer tags a few plants. The weeding machine decides the rest.</h1>"
                 "<p>Can you tell whether those tags are good before it runs?</p>", 5)
    r.wait_for_voice()
    await r.close_card()
    r.say("Here the crop is wheat. Tap a couple of wheat plants as crop.")
    await r.caption("Pick Crop and tap the wheat plants.")
    await r.hold(1.6)
    await r.tap("D().querySelector('.mode[data-mode=crop]')")
    for n in wheat[:2]:
        await r.tap(f"tile({n})")
    r.say("Then tag a few weeds.")
    await r.caption("Then tag a few weeds.")
    await r.tap("D().querySelector('.mode[data-mode=weed]')", 0.6)
    for n in WEED_PLANTS:
        await r.tap(f"tile({n})", 0.4, 0.25)
    r.say("The panel checks the tags after every tap. Here it warns that most of them are weeds.")
    await r.caption("The panel checks the tags after every tap. Here it warns that most are weeds.")
    await r.hold(3.2)
    r.say("It also points out a tag that disagrees with the others.")
    await r.caption("It also points out a tag that disagrees with the others.")
    await r.scroll(panel, "D().getElementById('issues').offsetTop - 250")
    await r.tap("D().querySelector('#issue-list .plain')", 0.5, 0.4)
    await r.hold(2)

    r.say("You can preview what the machine would do with every other plant: keep it, or treat it as a weed.")
    await r.caption("Switch on the preview to see what the machine would do with every other plant.")
    await r.scroll(panel, "D().getElementById('preview').offsetTop - 300")
    await r.tap("D().querySelector('#preview .switch-track')", 0.5, 0.3)
    await r.hold(1.4)
    await r.scroll(field, "420", 1.6)
    await r.hold(1.2)
    await r.scroll(field, "0", 1.0)

    r.say("This dataset has the answers, so the demo can check itself. A real field can't.")
    await r.caption("This dataset has the answers, so the demo can check itself. A real field can't.")
    await r.tap("D().querySelector('#truth summary')", 0.6, 0.3)
    await r.scroll(panel, "D().getElementById('truth').offsetTop - 20")
    await r.hold(2.6)
    before = await r.js(numbers)
    r.say(f"In this one example, it would kill {spoken(before['crop_killed'])} of the wheat, and miss {spoken(before['weeds_missed'])} of the weeds.")
    await r.caption(f"In this one example it would kill {before['crop_killed']} of the wheat and miss {before['weeds_missed']} of the weeds.")
    await r.hold(4.2)

    r.say("So take its advice, and tag the next two wheat plants.")
    await r.caption("Now take its advice. Tag the next two wheat plants.")
    await r.tap("D().querySelector('.mode[data-mode=crop]')", 0.7)
    for n in wheat[2:4]:
        await r.scroll(field, f"tile({n}).offsetTop - 230", 0.9)
        await r.tap(f"tile({n})", 0.5, 0.4)
    after = await r.js(numbers)
    r.wait_for_voice()
    await r.scroll(panel, "0", 0.8)
    r.say(f"The warning clears, and the estimate rises from {spoken(before['estimate'])} to {spoken(after['estimate'])}.")
    await r.caption(f"The warning clears, and the estimate goes from {before['estimate']} to {after['estimate']}.")
    await r.hold(3.2)
    r.wait_for_voice()
    await r.scroll(panel, "D().getElementById('truth').offsetTop - 20", 1.0)
    r.say(f"But crop killed barely moves, from {spoken(before['crop_killed'])} to {spoken(after['crop_killed'])}. And it misses more weeds.")
    await r.caption(f"But crop killed only goes from {before['crop_killed']} to {after['crop_killed']}, and weeds missed "
                    f"from {before['weeds_missed']} to {after['weeds_missed']}.")
    await r.hold(5)

    r.say("One field proves nothing. So this was tested on hundreds of random tag sets.")
    await r.card("<h1>One field proves nothing. So I tested it on hundreds of random tag sets.</h1>", 3.8)
    html, shown["mix_card"] = mix_card()
    wheat_kill = {m["strategy"]: f"{m['mean']:.0%}" for m in shown["mix_card"] if m["crop"] == CROP and m["measure"] == "crop_kill"}
    r.say("What mattered most was the mix of tags. For wheat, making every other tag a crop brought crop losses down from about "
          f"{spoken(wheat_kill['random'])} to about {spoken(wheat_kill['random_balanced'])}. It helped the other two crops too. "
          "The catch: more weeds are missed.")
    await r.card(html, 11)
    control = pd.read_csv(RESULTS_DIR / "novelty" / "trials.csv")
    control = control[control.held_out.str.startswith("(none")]
    shown["control_alerts"], shown["control_trials"] = int(control.alert.sum()), len(control)
    r.say(f"Some ideas didn't work. Suggesting which plant to tag next gave no consistent gain. Scoring the tags was no better than counting them. And the check for a forgotten weed raised a false alarm in {shown['control_alerts']} out of {shown['control_trials']} runs where nothing was missing.")
    await r.card("<h1>What didn’t work</h1><ul>"
                 "<li><b>Suggesting which plant to tag next</b>No consistent gain over random once every other tag was a crop.</li>"
                 "<li><b>Scoring the tags</b>No better than counting them, when plants are labelled by their nearest tag.</li>"
                 f"<li><b>Spotting a weed nobody tagged</b>False alarms in {shown['control_alerts']} of {shown['control_trials']} "
                 "runs where nothing was missing.</li></ul>", 9.5)
    r.say("The code, the full results, and the limitations are on GitHub.")
    await r.card("<h1>Code, results and limitations</h1><p>github.com/AbhiDubz/plant-label-qa</p>"
                 "<p class=small style='margin-top:40px'>Plant photos: Plant Seedlings Dataset, Aarhus University, CC BY-SA 4.0. "
                 "Giselsson et al. 2017, arXiv:1711.05458. Shown resized, with labels added.</p>", 5)
    r.wait_for_voice(0.8)
    return shown | {"before": before, "after": after,
                    "tags_before": {"crop": wheat[:2], "weed": WEED_PLANTS}, "tags_after": {"crop": wheat[:4], "weed": WEED_PLANTS}}


async def record(url: str, seed: int, wheat: list[int], folder: Path, voice: str | None) -> tuple[Recorder, dict]:
    port = 9388
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                                   "--no-first-run", "--hide-scrollbars", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                    break
                except OSError:
                    time.sleep(0.2)
            target = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            async with websockets.connect(target, max_size=None) as ws:
                r = Recorder(ws, folder, voice)
                await r.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1.5, mobile=False)
                await r.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "reduce"}])
                await r.call("Page.navigate", url=url)
                await asyncio.sleep(1.5)
                settings = json.dumps({"crop": CROP, "rule": "nearest", "size": SIZE, "seed": seed})
                host = HOST % {"w": WIDTH, "h": HEIGHT, "app": HEIGHT - CAPTION, "cap": CAPTION}
                await r.js(f"localStorage.clear(); localStorage.setItem('tag-check:settings', {json.dumps(settings)});"
                           f"document.open(); document.write({json.dumps(host)}); document.close(); 1")
                await asyncio.sleep(1)
                await r.js(HELPERS + "1")
                await r.js("(async () => { while (!D()?.querySelector('#field .plant')) await new Promise(f => setTimeout(f, 100));"
                           "const s = A().Element.prototype.scrollIntoView; A().Element.prototype.scrollIntoView = function (o) {"
                           "s.call(this, {...o, behavior: 'auto'}); }; await ready(); })()")
                return r, await story(r, seed, wheat)
        finally:
            chrome.terminate()
            chrome.wait(10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765/")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--voice", default=None, help="folder of recorded lines, or a macOS voice name; leave out for the silent version")
    ap.add_argument("--seed", type=int, default=7, help="field number")
    args = ap.parse_args()
    suffix = "_narrated" if args.voice else ""
    args.out = args.out or REPO_ROOT / "docs" / f"demo{suffix}.mp4"

    emb, emb_path = load_default()
    query = f"api/field?crop={CROP.replace(' ', '%20')}&size={SIZE}&seed={args.seed}"
    plants = json.load(urllib.request.urlopen(args.url + query))["plants"]
    wheat = [n for n, i in enumerate(plants, 1) if emb.species[i] == CROP]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rec, shown = asyncio.run(record(args.url, args.seed, wheat, tmp, args.voice))
        (tmp / "list.txt").write_text("\n".join(f"{p}\t{n}" for p, n in rec.frames))
        # The encoder lands well under the rate it is asked for on mostly still frames.
        audio, bits = [], 1.18 * MAX_BYTES * 8 / rec.now
        if args.voice:
            rec.write_audio(tmp / "voice.m4a")
            audio, bits = [tmp / "voice.m4a"], bits - 96000
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", "-suppress-warnings", "-o", tmp / "encode", REPO_ROOT / "scripts" / "encode_frames.swift"], check=True)
        subprocess.run([tmp / "encode", tmp / "list.txt", tmp / "demo.mp4", str(FPS),
                        str(int(min(1_250_000, bits))), *audio], check=True)
        size = (tmp / "demo.mp4").stat().st_size
        if size > 10_000_000:
            print(f"Warning: the video is {size / 1e6:.1f} MB; some upload limits are 10 MB.")
        shutil.copyfile(tmp / "demo.mp4", args.out)
    shown["narration"] = [{k: v for k, v in line.items() if k != "samples"} for line in rec.lines]
    out = RESULTS_DIR / f"demo_video{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers_shown.json").write_text(json.dumps(shown, indent=2) + "\n")
    write_run_json(out, vars(args) | {"out": args.out.name}, emb, emb_path, {"crop": CROP, "field_size": SIZE, "rule": "nearest"})
    print(json.dumps({k: shown[k] for k in ("before", "after", "control_alerts", "control_trials")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
