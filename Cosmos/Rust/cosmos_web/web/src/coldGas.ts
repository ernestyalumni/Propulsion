import "./coldGas.css";
import initialize, {
  ColdGasLab, ColdGasSettings, type ColdGasReadout,
} from "./generated/cosmos_web.js";
import { drawStand, drawTrace, type TracePoint } from "./coldGasViews";

function element<T extends HTMLElement>(id: string): T
{
  const node = document.getElementById(id);
  if (!node) throw new Error("Missing console element: " + id);
  return node as T;
}

type Field = {
  key: keyof Pick<ColdGasSettings, "tank_bar" | "tank_cm3" | "temperature_kelvin"
    | "regulator_bar" | "valve_mm" | "response_ms" | "plenum_cm3" | "throat_mm"
    | "expansion_ratio" | "wall_conductance">;
  label: string;
  unit: string;
  min: number;
  max: number;
};

const fields = {
  "feed-fields": [
    { key: "tank_bar", label: "Tank pressure", unit: "bar abs", min: 1, max: 50 },
    { key: "tank_cm3", label: "Tank volume", unit: "cm³", min: 10, max: 5000 },
    { key: "temperature_kelvin", label: "Initial temperature", unit: "K", min: 230, max: 400 },
    { key: "regulator_bar", label: "Regulator setpoint", unit: "bar abs", min: 0, max: 50 },
  ],
  "nozzle-fields": [
    { key: "valve_mm", label: "Valve bore", unit: "mm", min: .1, max: 2 },
    { key: "plenum_cm3", label: "Plenum volume", unit: "cm³", min: .2, max: 20 },
    { key: "throat_mm", label: "Throat diameter", unit: "mm", min: .1, max: 1.5 },
    { key: "expansion_ratio", label: "Exit / throat area", unit: "×", min: 1, max: 25 },
  ],
  "advanced-fields": [
    { key: "response_ms", label: "Valve response time", unit: "ms", min: 2, max: 150 },
    { key: "wall_conductance", label: "Tank wall conductance", unit: "W/K", min: 0, max: 1 },
  ],
} as const satisfies Record<string, readonly Field[]>;

const configInputs = new Map<Field["key"], HTMLInputElement>();
for (const [section, items] of Object.entries(fields)) {
  const grid = element(section);
  for (const field of items) {
    const label = document.createElement("label");
    label.className = "field";
    label.htmlFor = field.key;
    const title = document.createElement("span");
    title.textContent = field.label;
    const wrap = document.createElement("span");
    wrap.className = "input-wrap";
    const input = document.createElement("input");
    input.id = field.key;
    input.type = "number";
    input.required = true;
    input.step = "any";
    input.min = String(field.min);
    input.max = String(field.max);
    const unit = document.createElement("span");
    unit.className = "unit";
    unit.textContent = field.unit;
    wrap.append(input, unit);
    label.append(title, wrap);
    grid.append(label);
    configInputs.set(field.key, input);
  }
}

const form = element<HTMLFormElement>("setup-form");
const gasInputs = [...form.querySelectorAll<HTMLInputElement>('input[name="gas"]')];
const environment = element<HTMLSelectElement>("environment");
const fire = element<HTMLButtonElement>("fire");
const hold = element<HTMLButtonElement>("hold");
const pause = element<HTMLButtonElement>("pause");
const reset = element<HTMLButtonElement>("reset");
const pulse = element<HTMLInputElement>("pulse-width");
const playback = element<HTMLSelectElement>("playback-rate");
const scene = element<HTMLCanvasElement>("thruster-scene");
const chart = element<HTMLCanvasElement>("trace");
const runError = element("run-error");
const status = element("setup-status");
const outputs = Object.fromEntries([
  "engine-status", "run-clock", "flow-state", "stand-case", "thrust", "impulse", "mass-flow",
  "tank-pressure", "tank-temperature", "valve-opening", "expelled", "specific-impulse",
  "mass-error", "feed-pressure", "plenum-pressure", "energy-error", "pulse-label",
].map(id => [id, element(id)]));
const history: TracePoint[] = [];
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
if (new URLSearchParams(location.search).get("desktop") === "1") {
  document.documentElement.dataset.desktop = "true";
}
let lab: ColdGasLab | null = null;
let previousFrame = 0;
let started = false;
let paused = false;

function showError(error: unknown): void
{
  paused = true;
  pause.textContent = "Resume";
  pause.setAttribute("aria-pressed", "true");
  runError.textContent = error instanceof Error ? error.message : String(error);
  runError.hidden = false;
}

function paint(readout: ColdGasReadout, append: boolean): void
{
  outputs["run-clock"].textContent = readout.time.toFixed(2) + " s";
  outputs["flow-state"].textContent = readout.regime;
  outputs.thrust.textContent = readout.thrust_mn.toFixed(1);
  outputs.impulse.textContent = readout.impulse_mns.toFixed(2);
  outputs["mass-flow"].textContent = readout.mass_flow_mg_s.toFixed(1);
  outputs["tank-pressure"].textContent = readout.tank_bar.toFixed(3) + " bar";
  outputs["tank-temperature"].textContent = readout.tank_temperature.toFixed(1) + " K";
  outputs["feed-pressure"].textContent = readout.feed_bar.toFixed(3) + " bar";
  outputs["plenum-pressure"].textContent = readout.plenum_bar.toFixed(3) + " bar";
  outputs["valve-opening"].textContent = (readout.valve_opening * 100).toFixed(1) + "%";
  outputs.expelled.textContent = readout.expelled_mg.toFixed(2) + " mg";
  outputs["specific-impulse"].textContent = readout.expelled_mg > 0 ? readout.specific_impulse.toFixed(1) + " s" : "—";
  outputs["mass-error"].textContent = Math.abs(readout.mass_residual_mg).toExponential(1) + " mg";
  outputs["energy-error"].textContent = Math.abs(readout.energy_residual).toExponential(1) + " J";
  const open = lab?.commandedOpen ?? false;
  hold.textContent = open ? "Close valve" : "Hold open";
  hold.setAttribute("aria-pressed", String(open));
  drawStand(scene, {
    fill: readout.tank_fill,
    opening: readout.valve_opening,
    thrust: readout.thrust_mn,
    clock: reduceMotion.matches ? 0 : readout.time,
  });
  if (append) {
    history.push({ time: readout.time, thrust: readout.thrust_mn, pressure: readout.plenum_bar });
    if (history.length > 420) history.splice(0, history.length - 420);
  }
  readout.free();
  drawTrace(chart, history);
}

function resetView(): void
{
  started = false;
  paused = false;
  pause.textContent = "Pause";
  pause.setAttribute("aria-pressed", "false");
  runError.hidden = true;
  history.length = 0;
  if (lab) paint(lab.sample(), true);
}

function populate(settings: ColdGasSettings): void
{
  for (const [key, input] of configInputs) input.value = String(Number(settings[key].toPrecision(8)));
  for (const input of gasInputs) input.checked = Number(input.value) === settings.propellant;
  environment.value = String(settings.ambient_bar);
}

function apply(settings: ColdGasSettings): void
{
  // Construct and validate the new Rust state before disposing of the old run.
  const replacement = new ColdGasLab(settings);
  lab?.free();
  lab = replacement;
  const gas = ["Nitrogen", "Helium", "Argon"][settings.propellant];
  outputs["stand-case"].textContent = gas + (settings.ambient_bar === 0 ? " · Vacuum" : " · Sea level");
  status.classList.remove("error");
  status.textContent = "Tank filled. Settings applied.";
  resetView();
}

function frame(now: number): void
{
  // Rate scales simulated time. Commands and the Rust solver still use physical seconds.
  const duration = Math.min((now - previousFrame) / 1000, .08) * Number(playback.value);
  previousFrame = now;
  if (lab && started && !paused && duration > 0) {
    try {
      paint(lab.advance(duration), true);
    } catch (error) {
      lab.close();
      showError(error);
    }
  }
  requestAnimationFrame(frame);
}

function start(): void
{
  started = true;
  paused = false;
  previousFrame = performance.now();
  pause.textContent = "Pause";
  pause.setAttribute("aria-pressed", "false");
  runError.hidden = true;
}

pulse.addEventListener("input", () => {
  outputs["pulse-label"].textContent = pulse.value + " ms";
});
fire.addEventListener("click", () => {
  try {
    lab?.firePulse(pulse.valueAsNumber / 1000);
    start();
  } catch (error) {
    showError(error);
  }
});
hold.addEventListener("click", () => {
  if (lab?.commandedOpen) lab.close();
  else {
    lab?.hold();
    start();
  }
  if (lab) paint(lab.sample(), false);
});
pause.addEventListener("click", () => {
  if (paused) start();
  else {
    paused = true;
    pause.textContent = "Resume";
    pause.setAttribute("aria-pressed", "true");
  }
});
reset.addEventListener("click", () => {
  lab?.reset();
  resetView();
});

form.addEventListener("input", () => {
  status.classList.remove("error");
  status.textContent = "Apply & refill to run this setup.";
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  const settings = new ColdGasSettings();
  try {
    for (const [key, input] of configInputs) settings[key] = input.valueAsNumber;
    settings.propellant = Number(gasInputs.find(input => input.checked)?.value ?? "0");
    settings.ambient_bar = Number(environment.value);
    apply(settings);
  } catch (error) {
    status.classList.add("error");
    status.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    settings.free();
  }
});

function loadDefaults(): void
{
  const settings = new ColdGasSettings();
  try {
    populate(settings);
    apply(settings);
  } finally {
    settings.free();
  }
}

element("defaults").addEventListener("click", loadDefaults);
new ResizeObserver(() => drawTrace(chart, history)).observe(chart);
drawStand(scene, { fill: 1, opening: 0, thrust: 0, clock: 0 });

try {
  await initialize();
  loadDefaults();
  outputs["engine-status"].textContent = "Rust · DOPRI5";
  element<HTMLFieldSetElement>("setup-fields").disabled = false;
  for (const button of [fire, hold, pause, reset]) button.disabled = false;
  requestAnimationFrame(frame);
} catch (error) {
  outputs["engine-status"].textContent = "Simulation unavailable";
  showError(error);
}
