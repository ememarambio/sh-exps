// Scientific colormaps, +y-up spin-2 whisker geometry, and continuous (x, y, lambda) trilinear interpolation.

const INFERNO_STOPS = [
  [0.0, [0, 0, 4]],
  [0.2, [50, 10, 94]],
  [0.4, [120, 28, 109]],
  [0.6, [188, 55, 84]],
  [0.8, [243, 118, 27]],
  [1.0, [252, 255, 164]],
];

const YLGNBU_STOPS = [
  [0.0, [255, 255, 217]],
  [0.25, [199, 233, 180]],
  [0.5, [65, 182, 196]],
  [0.75, [29, 145, 192]],
  [1.0, [8, 29, 88]],
];

const MAGMA_R_STOPS = [
  [0.0, [252, 253, 191]],
  [0.25, [254, 159, 109]],
  [0.5, [222, 73, 104]],
  [0.75, [140, 41, 129]],
  [0.9, [59, 15, 112]],
  [1.0, [0, 0, 4]],
];

function evalStops(stops, t) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, rgb0] = stops[i];
    const [t1, rgb1] = stops[i + 1];
    if (c <= t1) {
      const u = (c - t0) / Math.max(1e-9, t1 - t0);
      return [
        Math.round(rgb0[0] + u * (rgb1[0] - rgb0[0])),
        Math.round(rgb0[1] + u * (rgb1[1] - rgb0[1])),
        Math.round(rgb0[2] + u * (rgb1[2] - rgb0[2])),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export function infernoRgb(normVal) {
  return evalStops(INFERNO_STOPS, normVal);
}

export function ylgnbuRgb(normVal) {
  return evalStops(YLGNBU_STOPS, normVal);
}

export function magmaReverseRgb(normVal) {
  return evalStops(MAGMA_R_STOPS, normVal);
}

/**
 * Render a [nSteps, nRadii] waterfall matrix onto an HTML5 Canvas with x = step (0..nSteps-1)
 * and +y pointing UP (row 0 = top = rMax, bottom = r = 0), matching Matplotlib origin="lower".
 */
export function drawWaterfallKymograph(canvas, stepByRadius, radialCenters, rMax, vmin, vmax) {
  if (!canvas || !stepByRadius || !stepByRadius.length) return;
  const nSteps = stepByRadius.length;
  const rIndices = [];
  for (let ir = 0; ir < radialCenters.length; ir++) {
    if (radialCenters[ir] <= rMax) rIndices.push(ir);
  }
  const nR = Math.max(1, rIndices.length);
  if (canvas.width !== nSteps) canvas.width = nSteps;
  if (canvas.height !== nR) canvas.height = nR;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(nSteps, nR);
  const span = Math.max(1e-9, vmax - vmin);
  for (let irSlot = 0; irSlot < nR; irSlot++) {
    const rIdx = rIndices[irSlot];
    const screenRow = nR - 1 - irSlot;
    for (let s = 0; s < nSteps; s++) {
      const raw = stepByRadius[s] ? stepByRadius[s][rIdx] : null;
      const off = (screenRow * nSteps + s) * 4;
      if (raw === null || raw === undefined || Number.isNaN(raw)) {
        img.data[off] = 190;
        img.data[off + 1] = 198;
        img.data[off + 2] = 204;
        img.data[off + 3] = 255;
      } else {
        const [cr, cg, cb] = magmaReverseRgb((raw - vmin) / span);
        img.data[off] = cr;
        img.data[off + 1] = cg;
        img.data[off + 2] = cb;
        img.data[off + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Render a 2D numeric array (row 0 = -y physical bottom, matching Matplotlib origin="lower")
 * onto an HTML5 Canvas with +y pointing UP on screen (row r drawn at canvas row H - 1 - r).
 */
export function drawArrayPlusYUp(canvas, arr2d, vmin, vmax, colorFn, unilluminatedRgb = null) {
  if (!canvas || !arr2d || !arr2d.length) return;
  const h = arr2d.length;
  const w = arr2d[0].length;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  const span = Math.max(1e-9, vmax - vmin);
  for (let r = 0; r < h; r++) {
    const screenRow = h - 1 - r;
    const rowVals = arr2d[r];
    for (let c = 0; c < w; c++) {
      const val = rowVals[c];
      let red;
      let green;
      let blue;
      if (unilluminatedRgb && val < 0) {
        [red, green, blue] = unilluminatedRgb;
      } else {
        const t = (val - vmin) / span;
        [red, green, blue] = colorFn(t);
      }
      const off = (screenRow * w + c) * 4;
      img.data[off] = red;
      img.data[off + 1] = green;
      img.data[off + 2] = blue;
      img.data[off + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Spin-2 quadrupole stick endpoints in +y-up Cartesian field coordinates (arcsec)
 * converted to SVG screen coordinates (+y-down SVG -> sy flips y!).
 */
export function spin2WhiskerSvgSegment(xArcsec, yArcsec, e1, e2, scaleArcsecPerE, toSvgX, toSvgY) {
  const mag = Math.hypot(e1, e2);
  const theta = 0.5 * Math.atan2(e2, e1);
  const half = 0.5 * scaleArcsecPerE * mag;
  const dx = half * Math.cos(theta);
  const dy = half * Math.sin(theta);
  return {
    x1: toSvgX(xArcsec - dx),
    y1: toSvgY(yArcsec - dy),
    x2: toSvgX(xArcsec + dx),
    y2: toSvgY(yArcsec + dy),
    mag,
    thetaDeg: (theta * 180) / Math.PI,
  };
}

function bracketAxis(gridVals, target) {
  const n = gridVals.length;
  if (target <= gridVals[0]) return [0, 0, 0];
  if (target >= gridVals[n - 1]) return [n - 1, n - 1, 0];
  for (let i = 0; i < n - 1; i++) {
    if (target <= gridVals[i + 1]) {
      const alpha = (target - gridVals[i]) / Math.max(1e-9, gridVals[i + 1] - gridVals[i]);
      return [i, i + 1, alpha];
    }
  }
  return [n - 1, n - 1, 0];
}

/**
 * Trilinear interpolation on [Ny, Nx, Nw, ...] grids exported in fig04.json.
 */
export function trilinearRaycast(fig04Data, xArcsec, yArcsec, wlNm) {
  const [ix0, ix1, ax] = bracketAxis(fig04Data.grid_xy_arcsec, xArcsec);
  const [iy0, iy1, ay] = bracketAxis(fig04Data.grid_xy_arcsec, yArcsec);
  const [iw0, iw1, aw] = bracketAxis(fig04Data.grid_wavelengths_nm, wlNm);

  const corners = [
    [iy0, ix0, iw0, (1 - ay) * (1 - ax) * (1 - aw)],
    [iy0, ix0, iw1, (1 - ay) * (1 - ax) * aw],
    [iy0, ix1, iw0, (1 - ay) * ax * (1 - aw)],
    [iy0, ix1, iw1, (1 - ay) * ax * aw],
    [iy1, ix0, iw0, ay * (1 - ax) * (1 - aw)],
    [iy1, ix0, iw1, ay * (1 - ax) * aw],
    [iy1, ix1, iw0, ay * ax * (1 - aw)],
    [iy1, ix1, iw1, ay * ax * aw],
  ];

  const interpScalar = (cube) => {
    let acc = 0;
    for (const [iy, ix, iw, wt] of corners) {
      if (wt > 0) acc += wt * cube[iy][ix][iw];
    }
    return acc;
  };

  const interp1D = (cube) => {
    const len = cube[0][0][0].length;
    const out = new Array(len).fill(0);
    for (const [iy, ix, iw, wt] of corners) {
      if (wt <= 0) continue;
      const vec = cube[iy][ix][iw];
      for (let k = 0; k < len; k++) out[k] += wt * vec[k];
    }
    return out;
  };

  const interp2D = (cube) => {
    const h = cube[0][0][0].length;
    const w = cube[0][0][0][0].length;
    const out = Array.from({ length: h }, () => new Array(w).fill(0));
    for (const [iy, ix, iw, wt] of corners) {
      if (wt <= 0) continue;
      const mat = cube[iy][ix][iw];
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          out[r][c] += wt * mat[r][c];
        }
      }
    }
    return out;
  };

  const spotFrac = interpScalar(fig04Data.grid_spot_fraction);
  const dmFrac = interpScalar(fig04Data.grid_dm_fraction);
  return {
    psfLog10: interp2D(fig04Data.grid_psf_log10),
    pupilAttn: interp2D(fig04Data.grid_pupil_attn),
    spotFraction: spotFrac,
    dmFraction: dmFrac,
    radialLog10: interp1D(fig04Data.grid_radial_log10),
    mtfPred: interp1D(fig04Data.grid_mtf_pred),
  };
}
