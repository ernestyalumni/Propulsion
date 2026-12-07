type SceneState = {
  fill: number;
  opening: number;
  thrust: number;
  clock: number;
};

export function drawStand(canvas: HTMLCanvasElement, state: SceneState): void
{
  const context = canvas.getContext("2d");
  if (!context) return;
  const rect = (x: number, y: number, width: number, height: number, color: string) => {
    context.fillStyle = color;
    context.fillRect(Math.round(x), Math.round(y), Math.round(width), Math.round(height));
  };
  const polygon = (points: [number, number][], color: string) => {
    context.fillStyle = color;
    context.beginPath();
    points.forEach(([x, y], index) => index === 0 ? context.moveTo(x, y) : context.lineTo(x, y));
    context.closePath();
    context.fill();
  };
  const label = (text: string, x: number, y: number) => {
    context.fillStyle = "#efcfaa";
    context.textAlign = "center";
    context.font = "bold 8px monospace";
    context.fillText(text, x, y);
  };

  rect(0, 0, 480, 196, "#28283e");
  rect(0, 49, 480, 50, "#34334e");
  rect(0, 99, 480, 39, "#493e54");
  for (let i = 0; i < 43; i++) {
    const x = (i * 149 + 17) % 480;
    const y = (i * 37 + 19) % 108;
    rect(x, y, i % 7 === 0 ? 2 : 1, 1, i % 3 === 0 ? "#dec8af" : "#7b7489");
  }
  rect(359, 44, 23, 18, "#efbb88");
  rect(362, 40, 17, 26, "#efbb88");
  rect(367, 46, 15, 3, "#c18a81");
  rect(359, 55, 19, 2, "#dca377");
  rect(355, 51, 33, 1, "#f6d9a3");

  polygon([[0, 119], [40, 88], [66, 88], [94, 110], [124, 104],
    [168, 132], [245, 134], [301, 105], [327, 104], [354, 120],
    [405, 102], [480, 131], [480, 196], [0, 196]], "#62516a");
  polygon([[0, 141], [39, 117], [81, 122], [119, 137], [192, 125],
    [245, 145], [317, 133], [357, 138], [421, 117], [480, 136],
    [480, 196], [0, 196]], "#795d70");
  rect(0, 154, 480, 42, "#815b59");
  rect(0, 163, 480, 5, "#966458");
  for (let i = 0; i < 31; i++) {
    rect((i * 37) % 480, 173 + (i * 13) % 23, 1 + i % 6, 1, i % 2 ? "#ab7760" : "#694e56");
  }
  rect(55, 166, 325, 6, "#3e2836");
  rect(60, 159, 315, 6, "#bd8359");
  rect(64, 157, 306, 2, "#e1a66b");
  rect(76, 172, 8, 11, "#503846");
  rect(346, 172, 8, 11, "#503846");

  // Copper supply rail and supports sit behind the vessel and valve.
  rect(119, 108, 210, 10, "#382c43");
  rect(125, 110, 198, 5, "#c98563");
  rect(134, 110, 188, 1, "#f3c089");
  for (const x of [109, 193, 286, 330]) {
    rect(x, 117, 5, 40, "#513c4a");
    rect(x - 4, 151, 13, 6, "#402d40");
    rect(x, 119, 2, 29, "#82616a");
  }

  // Tank silhouette and glass inventory indicator.
  const tank = [[73, 72], [118, 72], [118, 76], [125, 76], [125, 82],
    [130, 82], [130, 140], [125, 140], [125, 146], [117, 146],
    [117, 151], [73, 151], [73, 146], [66, 146], [66, 140],
    [62, 140], [62, 83], [66, 83], [66, 77], [73, 77]] satisfies [number, number][];
  polygon(tank, "#253043");
  rect(70, 83, 51, 58, "#96b795");
  rect(74, 78, 43, 5, "#aecdab");
  rect(76, 84, 4, 52, "#d5dec0");
  rect(113, 84, 8, 56, "#56796d");
  rect(70, 88, 51, 5, "#52666a");
  rect(70, 131, 51, 5, "#52666a");
  rect(87, 98, 20, 29, "#43565f");
  rect(90, 100, 14, 25, "#243c4a");
  const fill = Math.max(0, Math.min(1, state.fill));
  const fillHeight = Math.round(24 * fill);
  rect(91, 125 - fillHeight, 12, fillHeight, "#65bfa3");
  for (let i = 0; i < 3; i++) rect(99, 105 + i * 6, 4, 1, "#cfdfaa");

  // Regulator, valve body, plenum and the expansion at the nozzle exit.
  rect(155, 103, 24, 19, "#2c2b40");
  rect(158, 106, 18, 13, "#a8b5a2");
  rect(162, 99, 10, 7, "#596663");
  rect(190, 99, 32, 27, "#362c41");
  rect(193, 102, 26, 20, "#e3a25f");
  rect(196, 102, 20, 4, "#f4cd8d");
  rect(200, 93, 13, 8, "#4b3e54");
  rect(204, 107, 7, 7, state.opening > .1 ? "#d9ef9d" : "#78506a");
  rect(258, 100, 38, 25, "#2b3147");
  rect(261, 103, 32, 19, "#8bb3b0");
  rect(264, 105, 23, 3, "#c7ded4");
  rect(283, 108, 7, 12, "#5b8088");
  polygon([[310, 99], [328, 106], [338, 106], [359, 92], [363, 92],
    [363, 133], [359, 133], [338, 119], [328, 119], [310, 126]], "#2e3047");
  polygon([[312, 103], [328, 110], [338, 110], [359, 98], [359, 126],
    [338, 115], [328, 115], [312, 122]], "#bac4bb");
  rect(359, 99, 3, 27, "#718391");

  const flow = Math.min(1, Math.sqrt(Math.max(0, state.thrust) / 100));
  if (flow > .007) {
    const phase = Math.floor(state.clock * 24);
    for (let i = 0; i < 28; i++) {
      const age = ((phase * 7 + i * 13) % 109) / 109;
      const spread = (i % 9 - 4) * age * 3.2;
      const length = Math.max(1, 6 * (1 - age) * flow);
      rect(363 + age * 98 * flow, 112 + spread, length, 1 + (i % 3 === 0 ? 1 : 0),
        ["#cee7bf", "#95cec5", "#6fa6bb", "#a8d9cf"][i % 4]);
    }
    rect(363, 111, Math.max(2, flow * 20), 3, "#d8eed0");
  }
  label("TANK", 96, 188);
  label("VALVE", 207, 148);
  label("PLENUM", 277, 148);
  label("NOZZLE", 352, 148);
}

export type TracePoint = { time: number; thrust: number; pressure: number };

export function drawTrace(canvas: HTMLCanvasElement, points: readonly TracePoint[]): void
{
  const context = canvas.getContext("2d");
  if (!context) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const pixelRatio = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * pixelRatio);
  const pixelHeight = Math.round(height * pixelRatio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  context.clearRect(0, 0, width, height);
  const left = 39;
  const right = width - 38;
  const top = 12;
  const bottom = height - 24;
  const span = 4;
  const end = Math.max(span, points.at(-1)?.time ?? 0);
  const start = end - span;
  const visible = points.filter((point) => point.time >= start);
  const forceScale = Math.max(10, Math.ceil(Math.max(0, ...visible.map(point => point.thrust)) / 10) * 10);
  const pressureScale = Math.max(1, Math.ceil(Math.max(0, ...visible.map(point => point.pressure))));

  context.font = "10px monospace";
  context.lineWidth = 1;
  for (let index = 0; index <= 4; index++) {
    const fraction = index / 4;
    const y = bottom - fraction * (bottom - top);
    context.strokeStyle = "#363e46";
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(right, y);
    context.stroke();
    context.textAlign = "right";
    context.fillStyle = "#8fd6ad";
    context.fillText((forceScale * fraction).toFixed(forceScale < 20 ? 1 : 0), left - 6, y + 3);
    context.textAlign = "left";
    context.fillStyle = "#f0b872";
    context.fillText((pressureScale * fraction).toFixed(1), right + 5, y + 3);
    context.fillStyle = "#afb3b8";
    context.textAlign = index === 0 ? "left" : index === 4 ? "right" : "center";
    context.fillText((start + span * fraction).toFixed(1) + " s", left + fraction * (right - left), bottom + 16);
  }
  const draw = (property: "thrust" | "pressure", maximum: number, color: string, dash: number[]) => {
    if (!visible.length) return;
    context.beginPath();
    context.lineWidth = 1.8;
    context.strokeStyle = color;
    context.setLineDash(dash);
    visible.forEach((point, index) => {
      const x = left + (point.time - start) / span * (right - left);
      const y = bottom - point[property] / maximum * (bottom - top);
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
  };
  draw("thrust", forceScale, "#8fd6ad", []);
  draw("pressure", pressureScale, "#f0b872", [5, 4]);
  context.setLineDash([]);
}
