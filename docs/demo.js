// A port of examples/sweep.py. It really trains, and really records which keys were read.
"use strict";

const KNOBS = [
  { key: "optim.lr", min: 0.01, max: 0.3, step: 0.01, start: 0.05, digits: 2 },
  { key: "steps", min: 10, max: 100, step: 1, start: 50, digits: 0 },
  { key: "optim.warmup_step", min: 0, max: 100, step: 1, start: 10, digits: 0 },
  { key: "optim.grad_clip", min: 0.1, max: 5, step: 0.1, start: 1, digits: 1 },
];

// Python's random.Random(seed), so the numbers match the ones `python examples/sweep.py` prints.
function pythonRandom(seed) {
  const N = 624;
  const mt = new Uint32Array(N);
  const mixed = (i) => mt[i - 1] ^ (mt[i - 1] >>> 30);
  mt[0] = 19650218;
  for (let i = 1; i < N; i++) mt[i] = Math.imul(1812433253, mixed(i)) + i;
  let i = 1;
  const advance = () => {
    if (++i >= N) {
      mt[0] = mt[N - 1];
      i = 1;
    }
  };
  for (let k = 0; k < N; k++) {
    mt[i] = (mt[i] ^ Math.imul(mixed(i), 1664525)) + seed;
    advance();
  }
  for (let k = 1; k < N; k++) {
    mt[i] = (mt[i] ^ Math.imul(mixed(i), 1566083941)) - i;
    advance();
  }
  mt[0] = 0x80000000;

  let next = N;
  const uint32 = () => {
    if (next === N) {
      for (let k = 0; k < N; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7fffffff);
        mt[k] = mt[(k + 397) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      next = 0;
    }
    let y = mt[next++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  };
  return () => ((uint32() >>> 5) * 67108864 + (uint32() >>> 6)) / 9007199254740992;
}

function track(config) {
  const read = new Set();
  const fallbacks = new Map();
  return {
    get(key, fallback) {
      if (key in config) {
        read.add(key);
        return config[key];
      }
      fallbacks.set(key, fallback);
      return fallback;
    },
    dead: () => Object.keys(config).filter((key) => !read.has(key)),
    fallbacks,
  };
}

// Fit y = 3x by SGD and return the loss after every step.
function train(cfg) {
  const random = pythonRandom(cfg.get("seed"));
  const warmupSteps = cfg.get("optim.warmup_steps", 0); // the config says "warmup_step"
  const steps = cfg.get("steps");
  const losses = [9];
  let weight = 0;
  for (let step = 0; step < steps; step++) {
    const lr = cfg.get("optim.lr") * Math.min(1, (step + 1) / (warmupSteps + 1));
    const x = -1 + 2 * random();
    weight -= lr * 2 * (weight - 3) * x * x;
    losses.push((weight - 3) ** 2);
  }
  return losses;
}

function reportText(cfg) {
  const dead = cfg.dead();
  const lines = [
    "deadknobs report",
    `DEAD: set in config, never read (${dead.length})`,
    ...dead.map((key) => `  ${key}`),
    `FALLBACK: not in config, code used a default (${cfg.fallbacks.size})`,
  ];
  for (const [key, fallback] of cfg.fallbacks) {
    lines.push(`  ${key} -> ${fallback}  (examples/sweep.py:15)  <- did you mean 'optim.warmup_step'?`);
  }
  return lines.join("\n");
}

if (typeof document !== "undefined") {
  const byId = (id) => document.getElementById(id);
  const config = { seed: 0 };
  let cfg;
  let lossText;

  const run = () => {
    cfg = track({ ...config });
    const losses = train(cfg);
    const points = losses.map((loss, step) => `${step * 4} ${(176 - loss * 19).toFixed(2)}`);
    byId("trace").setAttribute("d", `M${points.join("L")}`);
    const loss = losses[losses.length - 1];
    // Four decimals would round a well-trained run to 0.0000 and make a live knob look dead.
    lossText = loss < 0.001 ? loss.toExponential(1) : loss.toFixed(4);
    byId("loss").textContent = `loss=${lossText}`;
  };

  const ticks = Array.from(
    { length: 11 },
    (_, i) => `<path class="ticks" d="M50 3V9" transform="rotate(${-135 + i * 27} 50 50)"/>`,
  ).join("");

  const views = KNOBS.map((knob) => {
    const name = knob.key.split(".").pop();
    const view = document.createElement("div");
    view.className = "knob";
    view.innerHTML = `
      <input type="range" id="${knob.key}" min="${knob.min}" max="${knob.max}" step="${knob.step}" value="${knob.start}">
      <svg class="dial" viewBox="0 0 100 100" aria-hidden="true">${ticks}
        <circle class="skirt" cx="50" cy="50" r="36"/><circle class="cap" cx="50" cy="50" r="26"/>
        <path class="pointer" d="M50 36V18"/></svg>
      <label for="${knob.key}">${name}</label>
      <span class="value" aria-hidden="true"></span>
      <span class="link"></span>`;
    byId("knobs").append(view);

    const input = view.querySelector("input");
    const dial = view.querySelector(".dial");
    const pointer = view.querySelector(".pointer");
    let shown = "";
    const show = () => {
      const turned = (input.valueAsNumber - knob.min) / (knob.max - knob.min);
      pointer.setAttribute("transform", `rotate(${-135 + turned * 270} 50 50)`);
      shown = input.valueAsNumber.toFixed(knob.digits);
      view.querySelector(".value").textContent = shown;
      config[knob.key] = input.valueAsNumber;
    };

    // One gesture is compared with the state before it started, however far the knob travels.
    let before = null;
    const begin = () => {
      // `shown`, not input.value: screen readers change the input without a key or pointer event.
      before ??= { value: shown, loss: lossText };
    };
    const turn = () => {
      show();
      run();
      const effect =
        lossText === before.loss
          ? `The loss is still ${lossText}.`
          : `The loss went from ${before.loss} to ${lossText}.`;
      byId("status").textContent = `You turned ${name} from ${before.value} to ${shown}. ${effect}`;
    };
    input.addEventListener("keydown", begin);
    input.addEventListener("input", () => {
      begin();
      turn();
    });
    input.addEventListener("change", () => (before = null));
    input.addEventListener("blur", () => (before = null));

    dial.addEventListener("pointerdown", (down) => {
      const from = input.valueAsNumber;
      before = null;
      begin();
      dial.setPointerCapture(down.pointerId);
      const move = (event) => {
        const travel = event.clientX - down.clientX - (event.clientY - down.clientY);
        const value = from + (travel / 160) * (knob.max - knob.min);
        const previous = input.value;
        input.value = value; // the range input clamps and snaps to its step
        if (input.value !== previous) turn();
      };
      const release = () => {
        before = null;
        dial.removeEventListener("pointermove", move);
      };
      dial.addEventListener("pointermove", move);
      dial.addEventListener("lostpointercapture", release, { once: true });
    });

    show();
    return { key: knob.key, link: view.querySelector(".link") };
  });

  byId("reveal").addEventListener("click", () => {
    const dead = new Set(cfg.dead());
    for (const { key, link } of views) link.textContent = dead.has(key) ? "not connected" : "connected";
    byId("wiring").classList.add("open");
    byId("tape").textContent = reportText(cfg);
    byId("tape").hidden = false;
    byId("tape").focus({ preventScroll: true });
  });

  byId("copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(byId("install-command").textContent);
      byId("copy").textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(byId("install-command"));
      byId("copy").textContent = "Selected";
    }
    setTimeout(() => (byId("copy").textContent = "Copy"), 2000);
  });

  run();
} else {
  module.exports = { track, train, reportText };
}
