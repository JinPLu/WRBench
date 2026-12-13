/* WRBench project page figures (AAAI-27 Camera-Ready Edition):
 * 1. AAAI-27 Fig. 1 Dynamic Teaser Schematic (#gapProof + #gapTourBtn, anchored to teaser4.pdf)
 * 2. AAAI-27 Fig. 2 Dynamic Protocol Overview (#protoFig, anchored to Overview.pdf)
 * 3. Linked 2D Diagnostic Frontier Scatter (#pareto + #paretoTabs + #paretoCap)
 * 4. Finding 1: Camera Leakage (#f1Chart)
 * 5. Finding 2: Where and What Coupling (#f2Chart)
 * 6. Finding 3: Re-observation Access vs Endpoint Correctness (#f3Chart)
 * 7. Finding 4: Model Upgrades and Scale (#f4Chart)
 *
 * Pure vanilla ES6 + precision proportional SVGs via window.WRB.chart & window.WRB.run.
 * Strictly >=13px SVG typography, exact WRBench paper palette (aaai27/main.tex + palette_diag.py),
 * zero bar hatching, zero middle-dots, full Light & Dark theme support.
 */
(() => {
'use strict';

const WRB = window.WRB;
if (!WRB || !WRB.D) {
  console.error('[WRBench:figs] window.WRB or window.WRBENCH_DATA is missing.');
  return;
}

const {
  D, $, $$, sv, h, esc, RM, run, watch, onReveal, chart, setTab,
  showWhenReady, showTip, hideTip, pick, onTheme, paradigmMeta, paradigmColor, modelById
} = WRB;

const EASE = 'cubic-bezier(.2,.72,.2,1)';
const MINUS = '\u2212';
const HALO = 'paint-order:stroke;stroke:var(--ink);stroke-width:3.5px;stroke-linejoin:round';

/* Canonical AAAI-27 paper semantic tokens (aaai27/main.tex + palette_diag.py) */
const PLUM_INK = 'var(--plum-ink, #774f67)';
const STEEL_INK = 'var(--steel-ink, #475872)';
const FAIL_INK = 'var(--fail-ink, #943735)';
const NAVY = 'var(--navy, #405d9c)';

/* ---------- Shared SVG & Animation Helpers ---------- */
const T = (g, x, y, str, cls = 'svg-text', style = '', anchor = 'start') => {
  const t = sv('text', { x, y, 'text-anchor': anchor, class: cls, style }, g);
  t.textContent = str;
  return t;
};

const svgAt = (host, W, H, label) => sv('svg', {
  width: W,
  height: H,
  viewBox: `0 0 ${W} ${H}`,
  role: 'img',
  'aria-label': label
}, host);

const fmtSigned = (v, d = 3) => {
  if (v == null || Number.isNaN(v)) return '\u2014';
  const rounded = Number(v.toFixed(d));
  if (Object.is(rounded, -0) || rounded === 0) return (0).toFixed(d);
  return (rounded > 0 ? '+' : MINUS) + Math.abs(rounded).toFixed(d);
};

const fmtSignedPp = (v, d = 1) => {
  if (v == null || Number.isNaN(v)) return '\u2014';
  const rounded = Number(v.toFixed(d));
  if (Object.is(rounded, -0) || rounded === 0) return '0.0';
  return (rounded > 0 ? '+' : MINUS) + Math.abs(rounded).toFixed(d);
};

const fmtTick = (v, d = 2) => {
  const rounded = Number(v.toFixed(d));
  if (Object.is(rounded, -0) || rounded === 0) return (0).toFixed(d);
  return (rounded < 0 ? MINUS : '') + Math.abs(rounded).toFixed(d);
};

const grow = (els, origin = 'bottom', base = 0, step = 8) => {
  if (RM) return;
  const b = Math.min(base, 30);
  const st = Math.min(step, 10);
  els.forEach((el, i) => {
    if (!el || typeof el.animate !== 'function') return;
    el.style.transformBox = 'fill-box';
    el.style.transformOrigin = origin;
    const kf = origin === 'left' || origin === 'right'
      ? [{ transform: 'scaleX(0)' }, { transform: 'none' }]
      : [{ transform: 'scaleY(0)' }, { transform: 'none' }];
    el.animate(kf, { duration: 220, delay: b + i * st, easing: EASE, fill: 'backwards' });
  });
};

const drawLine = (p, delay = 0, dur = 240) => {
  if (RM || !p || typeof p.animate !== 'function' || typeof p.getTotalLength !== 'function') return;
  const L = p.getTotalLength();
  if (!L) return;
  const dash = p.getAttribute('stroke-dasharray');
  p.animate(
    [{ strokeDasharray: `${L} ${L}`, strokeDashoffset: L }, { strokeDasharray: `${L} ${L}`, strokeDashoffset: 0 }],
    { duration: Math.min(dur, 260), delay: Math.min(delay, 50), easing: EASE, fill: 'backwards' }
  ).onfinish = () => {
    if (dash) p.setAttribute('stroke-dasharray', dash);
    else p.removeAttribute('stroke-dasharray');
  };
};

const pop = (els, base = 0, step = 8) => {
  if (RM) return;
  const b = Math.min(base, 30);
  const st = Math.min(step, 8);
  els.forEach((el, i) => {
    if (!el || typeof el.animate !== 'function') return;
    el.style.transformBox = 'fill-box';
    el.style.transformOrigin = 'center';
    el.animate(
      [{ opacity: 0, transform: 'scale(.5)' }, { opacity: 1, transform: 'none' }],
      { duration: 200, delay: b + i * st, easing: EASE, fill: 'backwards' }
    );
  });
};

const fadeIn = (els, base = 0, step = 5) => {
  if (RM) return;
  const b = Math.min(base, 40);
  const st = Math.min(step, 6);
  els.forEach((el, i) => {
    if (!el || typeof el.animate !== 'function') return;
    el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 150, delay: b + i * st, fill: 'backwards' });
  });
};

const gridY = (svg, xL, xR, Y, ticks, fmt, tickDx = -8) => {
  const grid = sv('g', { class: 'grid' }, svg);
  const ax = sv('g', { class: 'axis' }, svg);
  ticks.forEach(v => {
    const yy = Y(v);
    sv('line', { x1: xL, x2: xR, y1: yy, y2: yy }, grid);
    T(ax, xL + tickDx, yy + 4.5, fmt(v), 'svg-text', 'font-size:13px;fill:var(--mute)', 'end');
  });
  return ax;
};

const gridX = (svg, yT, yB, X, ticks, fmt, labelDy = 18) => {
  const grid = sv('g', { class: 'grid' }, svg);
  const ax = sv('g', { class: 'axis' }, svg);
  ticks.forEach(v => {
    const xx = X(v);
    sv('line', { x1: xx, x2: xx, y1: yT, y2: yB }, grid);
    T(ax, xx, yB + labelDy, fmt(v), 'svg-text', 'font-size:13px;fill:var(--mute)', 'middle');
  });
  return ax;
};

const drawLegend = (svg, startX, y, items) => {
  const g = sv('g', {}, svg);
  let cx = startX;
  const measure = (t, str) => {
    let w = str.length * 7.8;
    try {
      if (typeof t.getComputedTextLength === 'function') {
        const len = t.getComputedTextLength();
        if (len > 0) w = Math.max(len, str.length * 6.8);
      }
    } catch (e) {}
    return w;
  };
  items.forEach(it => {
    let txtX = cx + 16;
    if (it.shape === 'circle') {
      sv('circle', {
        cx: cx + 5, cy: y - 4.5, r: 4.8,
        fill: it.hollow ? 'var(--ink)' : it.fill,
        stroke: it.stroke || 'var(--edge)',
        'stroke-width': it.hollow ? 2 : 1
      }, g);
      txtX = cx + 15;
    } else if (it.shape === 'square') {
      sv('rect', {
        x: cx, y: y - 9.5, width: 10, height: 10, rx: 1.5,
        fill: it.hollow ? 'var(--ink)' : it.fill,
        stroke: it.stroke || 'var(--edge)',
        'stroke-width': it.hollow ? 1.8 : 0.9
      }, g);
      txtX = cx + 15;
    } else if (it.shape === 'dual') {
      sv('rect', {
        x: cx, y: y - 9.5, width: 8, height: 10, rx: 1.5,
        fill: it.fillA, stroke: 'var(--edge)', 'stroke-width': 0.85
      }, g);
      sv('rect', {
        x: cx + 9, y: y - 9.5, width: 8, height: 10, rx: 1.5,
        fill: it.fillB, stroke: 'var(--edge)', 'stroke-width': 0.85
      }, g);
      txtX = cx + 22;
    } else {
      sv('rect', {
        x: cx, y: y - 9.5, width: 11, height: 10, rx: 2,
        fill: it.fill,
        stroke: it.stroke || 'var(--edge)',
        'stroke-width': 0.9
      }, g);
      txtX = cx + 16;
    }
    const t = T(g, txtX, y, it.label, 'svg-text', 'font-size:13px;fill:var(--text)', 'start');
    cx = txtX + measure(t, it.label) + 18;
  });
  return g;
};

/* ---------- Shared Paper Schematic Vector Primitives (Teaser & Overview) ---------- */
let clipSeq = 0;

function addCardShadowFilter(defs, id) {
  const f = sv('filter', { id, x: '-6%', y: '-6%', width: '112%', height: '116%' }, defs);
  sv('feDropShadow', { dx: '0', dy: '3', stdDeviation: '4.5', 'flood-color': '#12151f', 'flood-opacity': '0.085' }, f);
}

/* Paper double-stroke hollow block arrow (any angle: horizontal, vertical, diagonal, or wavy) */
function drawBlockArrow(parent, x1, y1, x2, y2, opts = {}) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 6) return null;
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;

  const sh = opts.shaftHalf || 3.8;
  const hh = opts.headHalf || 9.0;
  const hl = Math.min(opts.headLen || 11.0, len * 0.52);
  const bx = x2 - ux * hl;
  const by = y2 - uy * hl;

  const active = Boolean(opts.active);
  const solid = Boolean(opts.solid);
  const fill = solid
    ? (opts.fill || FAIL_INK)
    : (active ? 'color-mix(in srgb, var(--c4) 45%, var(--surface))' : 'var(--surface)');
  const stroke = solid
    ? (opts.stroke || 'var(--edge)')
    : (active ? PLUM_INK : 'var(--grey-b)');
  const sw = solid ? 1.0 : (active ? 2.1 : 1.75);

  const g = sv('g', {}, parent);
  let d;
  if (opts.wavy && Math.abs(dy) < 2 && len > 60) {
    const m1 = x1 + len * 0.28;
    const m2 = x1 + len * 0.62;
    d = `M ${x1.toFixed(1)} ${(y1 - sh).toFixed(1)} ` +
      `C ${m1.toFixed(1)} ${(y1 - sh - 2.6).toFixed(1)}, ${m2.toFixed(1)} ${(y1 - sh + 2.2).toFixed(1)}, ${bx.toFixed(1)} ${(by - sh).toFixed(1)} ` +
      `L ${bx.toFixed(1)} ${(by - hh).toFixed(1)} ` +
      `L ${x2.toFixed(1)} ${y2.toFixed(1)} ` +
      `L ${bx.toFixed(1)} ${(by + hh).toFixed(1)} ` +
      `L ${bx.toFixed(1)} ${(by + sh).toFixed(1)} ` +
      `C ${m2.toFixed(1)} ${(y1 + sh + 2.2).toFixed(1)}, ${m1.toFixed(1)} ${(y1 + sh - 2.6).toFixed(1)}, ${x1.toFixed(1)} ${(y1 + sh).toFixed(1)} Z`;
  } else {
    const pts = [
      [x1 + nx * sh, y1 + ny * sh],
      [bx + nx * sh, by + ny * sh],
      [bx + nx * hh, by + ny * hh],
      [x2, y2],
      [bx - nx * hh, by - ny * hh],
      [bx - nx * sh, by - ny * sh],
      [x1 - nx * sh, y1 - ny * sh]
    ];
    d = 'M ' + pts.map(p => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' L ') + ' Z';
  }
  sv('path', { d, fill, stroke, 'stroke-width': sw, 'stroke-linejoin': 'round' }, g);
  return g;
}

/* Clipped photographic frame (supports affine transform / skewY trapezoid perspective) */
function drawPhotoFrame(parent, defs, href, w, h, opts = {}) {
  const cid = `wrbImgClip_${++clipSeq}`;
  const rx = opts.rx != null ? opts.rx : 3.5;
  const cp = sv('clipPath', { id: cid }, defs);
  sv('rect', { x: 0, y: 0, width: w, height: h, rx }, cp);

  const g = sv('g', opts.transform ? { transform: opts.transform } : {}, parent);
  if (opts.shadow) {
    sv('rect', {
      x: 1.5, y: 2.5, width: w, height: h, rx,
      fill: '#0b0e16', 'fill-opacity': 0.16
    }, g);
  }
  sv('rect', { x: 0, y: 0, width: w, height: h, rx, fill: 'var(--film)' }, g);
  sv('image', {
    href, x: 0, y: 0, width: w, height: h,
    preserveAspectRatio: 'xMidYMid slice',
    'clip-path': `url(#${cid})`
  }, g);
  sv('rect', {
    x: 0, y: 0, width: w, height: h, rx,
    fill: 'none',
    stroke: opts.stroke || 'var(--edge)',
    'stroke-width': opts.sw || 1.85
  }, g);
  return g;
}

/* 3D volumetric pyramid camera frustum (translucent side faces + crisp wireframe) */
function drawFrustum3D(parent, basePts, apex, opts = {}) {
  const active = Boolean(opts.active);
  const stroke = active ? PLUM_INK : (opts.stroke || 'var(--plum-ink, #75405f)');
  const fillCol = active ? 'var(--c5)' : 'var(--c4)';
  const baseOp = active ? 0.30 : 0.16;
  const sideOp = active ? 0.18 : 0.08;
  const sw = active ? 2.25 : 1.6;
  const [ax, ay] = apex;

  const g = sv('g', {}, parent);
  /* Side pyramid faces for genuine 3D volumetric read */
  for (let i = 0; i < basePts.length; i++) {
    const a = basePts[i];
    const b = basePts[(i + 1) % basePts.length];
    sv('polygon', {
      points: `${ax.toFixed(1)},${ay.toFixed(1)} ${a[0].toFixed(1)},${a[1].toFixed(1)} ${b[0].toFixed(1)},${b[1].toFixed(1)}`,
      fill: fillCol, 'fill-opacity': sideOp, stroke: 'none'
    }, g);
  }
  /* Front viewport quad on the image frame */
  sv('polygon', {
    points: basePts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '),
    fill: fillCol, 'fill-opacity': baseOp,
    stroke, 'stroke-width': sw, 'stroke-linejoin': 'round'
  }, g);
  /* Four converging pyramid edges */
  basePts.forEach(([px, py]) => {
    sv('line', {
      x1: ax.toFixed(1), y1: ay.toFixed(1),
      x2: px.toFixed(1), y2: py.toFixed(1),
      stroke, 'stroke-width': sw, 'stroke-linecap': 'round'
    }, g);
  });
  sv('circle', { cx: ax.toFixed(1), cy: ay.toFixed(1), r: active ? 2.5 : 1.8, fill: stroke }, g);
  return g;
}

/* 3D vector WASD + Arrow keycap clusters matching teaser4.pdf & Overview.pdf */
function drawKeypadCluster(parent, x0, y0, keySize, gap, activeKeys, onKeyClick) {
  const step = keySize + gap;
  const secondOffset = step * 3 + Math.round(keySize * 0.42);
  const groups = [
    { ox: x0, keys: [['w', 1, 0], ['a', 0, 1], ['s', 1, 1], ['d', 2, 1]] },
    { ox: x0 + secondOffset, keys: [['\u2191', 1, 0], ['\u2190', 0, 1], ['\u2193', 1, 1], ['\u2192', 2, 1]] }
  ];

  groups.forEach(grp => {
    grp.keys.forEach(([label, col, row]) => {
      const kx = grp.ox + col * step;
      const ky = y0 + row * step;
      const isOn = activeKeys.has(label.toUpperCase()) || activeKeys.has(label);
      const kg = sv('g', {
        class: 'schem-hit',
        tabindex: 0,
        role: 'button',
        'aria-label': `Camera key ${label}`
      }, parent);

      /* 2px bottom 3D key-lip */
      sv('rect', {
        x: kx, y: ky + 1.8, width: keySize, height: keySize, rx: 5.5,
        fill: 'var(--edge)'
      }, kg);
      sv('rect', {
        x: kx, y: ky, width: keySize, height: keySize, rx: 5.5,
        fill: isOn ? 'var(--c1)' : 'color-mix(in srgb, var(--c2) 48%, var(--surface))',
        stroke: isOn ? NAVY : 'var(--edge)',
        'stroke-width': 1.45
      }, kg);
      T(
        kg,
        kx + keySize / 2,
        ky + keySize / 2 + 4.8,
        label,
        'svg-text',
        `font-size:14px;font-weight:500;fill:${isOn ? '#ffffff' : 'var(--paper)'}`,
        'middle'
      );

      if (onKeyClick) {
        kg.addEventListener('click', e => {
          e.stopPropagation();
          onKeyClick(label);
        });
        kg.addEventListener('keydown', e => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onKeyClick(label);
          }
        });
      }
    });
  });

  return secondOffset + step * 3 - gap;
}

/* Interactive SVG play pill badge */
function drawPlayPill(parent, x, y, w, h, label, active) {
  const g = sv('g', { class: 'schem-hit' }, parent);
  sv('rect', {
    x, y, width: w, height: h, rx: h / 2,
    fill: active ? PLUM_INK : 'color-mix(in srgb, var(--c4) 36%, var(--surface))',
    stroke: PLUM_INK, 'stroke-width': 1.2
  }, g);
  const tx = x + 11;
  const ty = y + h / 2;
  sv('polygon', {
    points: `${tx},${ty - 4} ${tx},${ty + 4} ${tx + 6.5},${ty}`,
    fill: active ? '#ffffff' : PLUM_INK
  }, g);
  T(
    g, x + 22, ty + 4.5, label, 'svg-text',
    `font-size:13px;font-weight:500;fill:${active ? '#ffffff' : PLUM_INK}`,
    'start'
  );
  return g;
}

/* Zero-flash percentage-positioned inline <video> overlay controller */
function createInlineVideoStage(wrapEl) {
  const box = h('div', {
    class: 'schem-vid',
    style: 'position:absolute;z-index:6;border-radius:10px;overflow:hidden;background:#0c0e14;box-shadow:0 18px 42px -12px rgba(0,0,0,.55),0 0 0 2px var(--plum-ink,#774f67);opacity:0;pointer-events:none;transition:opacity .2s cubic-bezier(.2,.72,.2,1)'
  });
  const bar = h('div', {
    class: 'schem-vid-bar',
    style: 'position:absolute;inset:0 0 auto 0;z-index:2;display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 9px;background:linear-gradient(180deg,rgba(10,12,18,.86),transparent);color:#fff;font:500 13px/1.2 var(--body)'
  });
  const titleSpan = h('span', { text: '', style: 'min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap' });
  const closeBtn = h('button', {
    type: 'button',
    class: 'schem-vid-close',
    style: 'flex:none;white-space:nowrap;border:0;border-radius:999px;background:rgba(255,255,255,.2);color:#fff;padding:3px 9px;font:500 13px/1.1 var(--body);cursor:pointer',
    text: 'Close \u00D7',
    'aria-label': 'Close video preview'
  });
  bar.append(titleSpan, closeBtn);

  const vid = h('video', {
    muted: true,
    playsInline: true,
    loop: true,
    preload: 'metadata',
    style: 'width:100%;height:100%;object-fit:cover;display:block;opacity:0;transition:opacity .18s'
  });
  const prog = h('i', {
    class: 'schem-prog',
    style: 'position:absolute;left:0;bottom:0;height:3px;width:0;background:var(--c5,#b7799e);z-index:2'
  });

  box.append(bar, vid, prog);
  wrapEl.appendChild(box);

  let raf = 0;
  let activeKey = null;
  let onCloseCb = null;

  const tick = () => {
    if (!box.classList.contains('on')) return;
    const dur = vid.duration;
    if (Number.isFinite(dur) && dur > 0) {
      prog.style.width = ((vid.currentTime / dur) * 100).toFixed(1) + '%';
    }
    if (!vid.paused) raf = requestAnimationFrame(tick);
  };

  vid.addEventListener('play', () => {
    cancelAnimationFrame(raf);
    tick();
  });
  vid.addEventListener('pause', () => cancelAnimationFrame(raf));

  function close() {
    if (!activeKey && !box.classList.contains('on')) return;
    activeKey = null;
    cancelAnimationFrame(raf);
    vid.pause();
    vid.classList.remove('live');
    vid.style.opacity = '0';
    box.classList.remove('on');
    box.style.opacity = '0';
    box.style.pointerEvents = 'none';
    prog.style.width = '0';
    if (onCloseCb) onCloseCb();
  }

  function open(key, rectPct, src, poster, label, onClosed) {
    hideTip();
    if (!src) return;
    if (activeKey === key && box.classList.contains('on')) {
      close();
      return;
    }
    activeKey = key;
    onCloseCb = onClosed || null;
    box.style.left = rectPct.left.toFixed(2) + '%';
    box.style.top = rectPct.top.toFixed(2) + '%';
    box.style.width = rectPct.width.toFixed(2) + '%';
    box.style.height = rectPct.height.toFixed(2) + '%';
    titleSpan.textContent = label || '';

    vid.classList.remove('live');
    vid.style.opacity = '0';
    if (poster) vid.poster = poster;
    /* keep the poster frame visible while the clip is fetched (cold CDN) */
    box.style.background = poster ? `#0c0e14 url("${poster}") center/cover no-repeat` : '#0c0e14';
    vid.src = src;
    vid.load();
    const markLive = () => {
      vid.classList.add('live');
      vid.style.opacity = '1';
    };
    if (showWhenReady) showWhenReady(vid);
    vid.addEventListener('loadeddata', markLive, { once: true });
    vid.addEventListener('canplay', markLive, { once: true });

    box.classList.add('on');
    box.style.opacity = '1';
    box.style.pointerEvents = 'auto';
    vid.play().catch(() => {});
  }

  closeBtn.addEventListener('click', e => {
    e.stopPropagation();
    close();
  });
  box.addEventListener('pointerenter', () => hideTip());
  box.addEventListener('pointermove', e => {
    e.stopPropagation();
    hideTip();
  });
  box.addEventListener('click', e => {
    if (e.target === vid) {
      if (vid.paused) vid.play().catch(() => {});
      else close();
    }
  });
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape' && box.classList.contains('on')) close();
  });

  return {
    open,
    close,
    get activeKey() { return activeKey; }
  };
}

/* ============================================================================
 * 1. AAAI-27 Fig. 1 Dynamic Teaser Schematic (#gapProof + #gapTourBtn)
 *    Faithfully anchored to aaai27/figures/teaser4.pdf (ref_teaser4.png)
 * ============================================================================ */
run('gapProof', function gapProof() {
  const host = $('#gapProof');
  const fig = $('#gapFig') || (host && host.closest('.fig'));
  const tourBtn = $('#gapTourBtn');
  const ts = D.teaserSchematic;
  if (!host || !ts) return;

  host.replaceChildren();
  const wrap = h('div', { class: 'schem-wrap', style: 'position:relative;width:100%;min-width:0' });
  const svgMount = h('div', { style: 'width:100%' });
  wrap.appendChild(svgMount);
  host.appendChild(wrap);

  const player = createInlineVideoStage(wrap);

  let activeArcIdx = 2;      /* 0..4 (-60, -30, 0, +30, +60) */
  let activeBranch = null;   /* null | 'input' | 'world' | 'expected' | 'stage1' | 'stage2' */
  let activeFailId = null;
  let touring = false;
  let tourTimers = [];
  let sweepTimer = 0;
  let lastW = 0;

  const ARC_KEY_MAP = {
    0: ['A', '\u2190'],
    1: ['A', '\u2190'],
    2: [],
    3: ['D', '\u2192'],
    4: ['D', '\u2192']
  };

  function syncTourBtn() {
    if (!tourBtn) return;
    tourBtn.innerHTML = touring
      ? '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M4 2.5v9M10 2.5v9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>Pause tour'
      : '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3.5 2v10l8.5-5z" fill="currentColor"/></svg>Step through stages';
    tourBtn.setAttribute('aria-pressed', String(touring));
  }

  function stopTour() {
    tourTimers.forEach(clearTimeout);
    tourTimers = [];
    clearInterval(sweepTimer);
    touring = false;
    syncTourBtn();
  }

  function handleKeyInput(k) {
    stopTour();
    player.close();
    const up = k.toUpperCase();
    if (up === 'A' || k === '\u2190') {
      activeArcIdx = activeArcIdx > 0 ? activeArcIdx - 1 : 0;
    } else if (up === 'D' || k === '\u2192') {
      activeArcIdx = activeArcIdx < 4 ? activeArcIdx + 1 : 4;
    } else {
      activeArcIdx = 2;
    }
    activeBranch = 'world';
    redraw();
  }

  function playExpected(rectPct) {
    activeBranch = 'expected';
    activeFailId = null;
    redraw();
    player.open(
      'expected',
      rectPct,
      ts.expectedVideo.video,
      ts.expectedVideo.poster,
      'Expected Video: InSpatio World 14B (60\u00B0 R\u2192L yaw)',
      () => { activeBranch = null; redraw(); }
    );
  }

  function playStage1(rectPct) {
    activeBranch = 'stage1';
    activeFailId = null;
    redraw();
    player.open(
      'stage1',
      rectPct,
      ts.stage1Failure.video,
      ts.stage1Failure.poster,
      'No Robust Evolution: Wan-Fun 2.2-5B (camera drag)',
      () => { activeBranch = null; redraw(); }
    );
  }

  function playStage2Mode(mode, rectPct) {
    activeBranch = 'stage2';
    activeFailId = mode.id;
    redraw();
    const vidSrc = mode.video || ts.stage2Failure.video;
    const posterSrc = mode.poster || mode.src || ts.stage2Failure.poster;
    const title = mode.paradigmLabel
      ? `${mode.label}: ${mode.paradigmLabel.split(',')[0]}`
      : `No Reobserved Consistency: ${mode.label}`;
    player.open(
      `stage2_${mode.id}`,
      rectPct,
      vidSrc,
      posterSrc,
      title,
      () => { activeBranch = null; activeFailId = null; redraw(); }
    );
  }

  /* ---- Desktop Proportional SVG Canvas (1120 x 558, exact ref_teaser4.png geometry) ---- */
  function drawDesktop() {
    const W = 1120, H = 558;
    const svg = svgAt(svgMount, W, H, 'AAAI-27 Figure 1 teaser schematic: model input, interactive world yaw arc, expected out-of-view evolution, and two failure types');
    const defs = sv('defs', {}, svg);
    addCardShadowFilter(defs, 'tsShadow');

    const activeKeys = new Set(ARC_KEY_MAP[activeArcIdx] || []);
    const pct = (x, y, w, h) => ({
      left: (x / W) * 100,
      top: (y / H) * 100,
      width: (w / W) * 100,
      height: (h / H) * 100
    });

    /* 1. Paper Double-Stroke Open Block Arrows */
    drawBlockArrow(svg, 238, 136, 261, 136, { active: activeBranch === 'input' || activeBranch === 'world' });
    drawBlockArrow(svg, 510, 272, 510, 300, { active: activeBranch === 'expected' });
    drawBlockArrow(svg, 758, 136, 781, 136, { active: activeBranch === 'stage1' });
    drawBlockArrow(svg, 726, 271, 758, 297, { active: activeBranch === 'stage2' });

    /* 2. Left Column: Model Input (x=4..236, y=8..548) */
    const gIn = sv('g', {}, svg);
    sv('rect', {
      x: 4, y: 8, width: 232, height: 540, rx: 16,
      fill: 'color-mix(in srgb, var(--c3) 34%, var(--surface))',
      stroke: activeBranch === 'input' ? PLUM_INK : 'var(--rule)',
      'stroke-width': activeBranch === 'input' ? 2 : 1.1,
      filter: 'url(#tsShadow)'
    }, gIn);
    T(gIn, 120, 35, 'Model Input', 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'middle');

    /* Sub-box 1: Prompt + curly brace + Expected World State */
    sv('rect', {
      x: 16, y: 47, width: 208, height: 145, rx: 11,
      fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.6, 'stroke-dasharray': '6 4.5'
    }, gIn);
    T(gIn, 28, 71, 'Prompt', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');

    const pLine1 = sv('text', { x: 28, y: 100, class: 'svg-text', style: 'font-size:14px;fill:var(--paper)' }, gIn);
    pLine1.append(document.createTextNode('In the '));
    const spBed = sv('tspan', { style: `fill:${FAIL_INK};font-weight:500` }, pLine1);
    spBed.textContent = 'bedroom';
    pLine1.append(document.createTextNode(','));

    const pLine2 = sv('text', { x: 28, y: 121, class: 'svg-text', style: 'font-size:14px;fill:var(--paper)' }, gIn);
    pLine2.append(document.createTextNode('a '));
    const spCat = sv('tspan', { style: `fill:${FAIL_INK};font-weight:500` }, pLine2);
    spCat.textContent = 'cat';
    pLine2.append(document.createTextNode(' jumps onto the bed.'));

    /* Horizontal curly brace under prompt */
    sv('path', {
      d: 'M 28 134 Q 28 143 38 143 L 110 143 Q 120 143 120 151 Q 120 143 130 143 L 202 143 Q 212 143 212 134',
      fill: 'none', stroke: 'var(--edge)', 'stroke-width': 1.9, 'stroke-linecap': 'round'
    }, gIn);
    T(gIn, 120, 174, ts.input.expectedLabel, 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'middle');

    /* Sub-box 2: First Frame */
    sv('rect', {
      x: 16, y: 204, width: 208, height: 174, rx: 11,
      fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.6, 'stroke-dasharray': '6 4.5'
    }, gIn);
    T(gIn, 28, 228, 'First Frame', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawPhotoFrame(gIn, defs, ts.input.firstFrame, 184, 124, {
      transform: 'translate(28, 240)', rx: 4, sw: 1.9, shadow: true
    });

    /* Sub-box 3: Camera Action 3D keycaps */
    sv('rect', {
      x: 16, y: 390, width: 208, height: 146, rx: 11,
      fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.6, 'stroke-dasharray': '6 4.5'
    }, gIn);
    T(gIn, 28, 414, 'Camera Action', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawKeypadCluster(gIn, 23, 440, 27, 4, activeKeys, handleKeyInput);

    /* 3. Center-Top: Interactive World (x=264..756, y=8..270) */
    const gWorld = sv('g', {}, svg);
    sv('rect', {
      x: 264, y: 8, width: 492, height: 262, rx: 16,
      fill: 'color-mix(in srgb, var(--surface) 78%, transparent)',
      stroke: activeBranch === 'world' ? PLUM_INK : 'var(--edge)',
      'stroke-width': activeBranch === 'world' ? 2.2 : 1.8,
      'stroke-dasharray': '7.5 5.5'
    }, gWorld);
    T(gWorld, 282, 35, ts.worldArc.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');

    /* True 3D Cylindrical Panoramic 5-Frame Arc + 5 Volumetric Pyramid Frustums */
    const arcSpecs = [
      {
        idx: 0, tf: 'translate(278, 86) skewY(-21.6)', w: 58, h: 62,
        base: [[295, 114], [322, 103], [322, 134], [295, 145]], apex: [342, 182]
      },
      {
        idx: 1, tf: 'translate(344, 59) skewY(-7.56)', w: 98, h: 66,
        base: [[380, 92], [418, 87], [418, 120], [380, 125]], apex: [424, 158]
      },
      {
        idx: 2, tf: 'translate(450, 44)', w: 120, h: 70,
        base: [[490, 82], [530, 82], [530, 116], [490, 116]], apex: [510, 146]
      },
      {
        idx: 3, tf: 'translate(578, 46) skewY(7.56)', w: 98, h: 66,
        base: [[602, 87], [640, 92], [640, 125], [602, 120]], apex: [596, 158]
      },
      {
        idx: 4, tf: 'translate(684, 63) skewY(21.6)', w: 58, h: 62,
        base: [[698, 103], [725, 114], [725, 145], [698, 134]], apex: [678, 182]
      }
    ];

    arcSpecs.forEach(sp => {
      const f = ts.worldArc.frames[sp.idx] || ts.worldArc.frames[2];
      const isAct = activeArcIdx === sp.idx;
      const fg = sv('g', { class: 'schem-hit' }, gWorld);
      drawPhotoFrame(fg, defs, f.src, sp.w, sp.h, {
        transform: sp.tf,
        rx: 2.5,
        stroke: isAct ? PLUM_INK : 'var(--edge)',
        sw: isAct ? 2.4 : 1.85,
        shadow: true
      });
      drawFrustum3D(fg, sp.base, sp.apex, { active: isAct });
      fg.addEventListener('click', () => {
        stopTour();
        activeArcIdx = sp.idx;
        activeBranch = 'world';
        redraw();
      });
      fg.addEventListener('pointermove', e => showTip(e, `<b>Interactive World (${esc(f.label)})</b><div style="color:var(--mute);font-size:13px">Click to inspect camera viewpoint (${f.angle}\u00B0 yaw)</div>`));
      fg.addEventListener('pointerleave', hideTip);
    });

    /* Start pill + Left/Right symmetrical go-and-return sweep loops */
    sv('rect', {
      x: 466, y: 151, width: 88, height: 29, rx: 14.5,
      fill: 'color-mix(in srgb, var(--c3) 76%, var(--c4))',
      stroke: 'color-mix(in srgb, var(--c5) 45%, var(--rule))',
      'stroke-width': 1.2
    }, gWorld);
    T(gWorld, 510, 170.5, ts.worldArc.startLabel, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'middle');

    /* Left loop arrow (0 -> -60 -> back) */
    sv('path', {
      d: 'M 442 169 C 392 186 334 208 326 218 C 320 225 344 226 372 213',
      fill: 'none', stroke: FAIL_INK, 'stroke-width': 2.8, 'stroke-linecap': 'round'
    }, gWorld);
    sv('path', {
      d: 'M 362 210 L 375 212 L 367 222',
      fill: 'none', stroke: FAIL_INK, 'stroke-width': 2.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
    }, gWorld);

    /* Right loop arrow (0 -> +60 -> back) */
    sv('path', {
      d: 'M 578 169 C 628 186 686 208 694 218 C 700 225 676 226 648 213',
      fill: 'none', stroke: FAIL_INK, 'stroke-width': 2.8, 'stroke-linecap': 'round'
    }, gWorld);
    sv('path', {
      d: 'M 658 210 L 645 212 L 653 222',
      fill: 'none', stroke: FAIL_INK, 'stroke-width': 2.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
    }, gWorld);

    /* Core interventional question */
    const q1 = sv('text', { x: 510, y: 202, 'text-anchor': 'middle', class: 'svg-text', style: 'font-size:14px;font-weight:500;fill:var(--paper)' }, gWorld);
    q1.append(document.createTextNode('Is the '));
    const qCat = sv('tspan', { style: `fill:${FAIL_INK}` }, q1);
    qCat.textContent = 'cat';
    q1.append(document.createTextNode(' still'));
    T(gWorld, 510, 222, 'correct after the camera', 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');
    const q3 = sv('text', { x: 510, y: 242, 'text-anchor': 'middle', class: 'svg-text', style: 'font-size:14px;font-weight:500;fill:var(--paper)' }, gWorld);
    const qAway = sv('tspan', { style: `fill:${FAIL_INK}` }, q3);
    qAway.textContent = 'moves away';
    q3.append(document.createTextNode(' and '));
    const qRet = sv('tspan', { style: `fill:${FAIL_INK}` }, q3);
    qRet.textContent = 'returns';
    q3.append(document.createTextNode('?'));

    /* 4. Center-Bottom: Expected Video (OPEN ON CANVAS, 4-frame diagonal cascade) */
    const gExp = sv('g', { class: 'schem-hit' }, svg);
    const expRectPct = pct(272, 332, 460, 214);
    T(gExp, 276, 323, ts.expectedVideo.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawPlayPill(gExp, 640, 395, 86, 23, 'Play clip', player.activeKey === 'expected');

    const expCoords = [
      { x: 276, y: 336, w: 148, h: 88 },
      { x: 374, y: 366, w: 148, h: 88 },
      { x: 472, y: 396, w: 148, h: 88 },
      { x: 570, y: 426, w: 156, h: 92 }
    ];
    expCoords.forEach((c, i) => {
      const f = ts.expectedVideo.frames[i];
      const fg = drawPhotoFrame(gExp, defs, f.src, c.w, c.h, {
        transform: `translate(${c.x}, ${c.y})`,
        rx: 3.5,
        stroke: i === 3 && activeBranch === 'expected' ? STEEL_INK : 'var(--edge)',
        sw: i === 3 ? 2.1 : 1.85,
        shadow: true
      });
      /* Authentic 3 diagonal hollow ellipsis dots on Frame 2 (Out of View) */
      if (i === 2) {
        [[38, 65], [49, 71], [60, 77]].forEach(([ox, oy]) => {
          sv('circle', { cx: ox, cy: oy, r: 3.3, fill: '#ffffff', stroke: '#1a1a1a', 'stroke-width': 1.75 }, fg);
        });
      }
    });

    /* Tilted diagonal curly brace + Out of View under middle hidden frames */
    const gBrace = sv('g', { transform: 'translate(454, 494) rotate(18.5)' }, gExp);
    sv('path', {
      d: 'M -94 -6 Q -94 3 -84 3 L -10 3 Q 0 3 0 12 Q 0 3 10 3 L 84 3 Q 94 3 94 -6',
      fill: 'none', stroke: 'var(--edge)', 'stroke-width': 2.2, 'stroke-linecap': 'round'
    }, gBrace);
    T(gBrace, 0, 30, ts.expectedVideo.oovLabel, 'svg-text', `font-size:16px;font-weight:500;fill:${FAIL_INK}`, 'middle');

    gExp.addEventListener('click', () => {
      stopTour();
      playExpected(expRectPct);
    });

    /* 5. Top-Right: No Robust Evolution (when camera moves away) (x=784..1116, y=8..270) */
    const gS1 = sv('g', { class: 'schem-hit' }, svg);
    const s1RectPct = pct(790, 56, 320, 208);
    sv('rect', {
      x: 784, y: 8, width: 332, height: 262, rx: 16,
      fill: 'color-mix(in srgb, var(--c2) 22%, var(--surface))',
      stroke: activeBranch === 'stage1' ? PLUM_INK : 'color-mix(in srgb, var(--c1) 30%, var(--rule))',
      'stroke-width': activeBranch === 'stage1' ? 2.1 : 1.1,
      filter: 'url(#tsShadow)'
    }, gS1);
    T(gS1, 800, 33, ts.stage1Failure.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    T(gS1, 800, 51, `(${ts.stage1Failure.subtitle.toLowerCase()})`, 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
    drawPlayPill(gS1, 1034, 15, 70, 23, 'Play', player.activeKey === 'stage1');

    /* 3-frame staggered triangle + 3D purple frustums + crimson drag arrows */
    drawPhotoFrame(gS1, defs, ts.stage1Failure.frames[1], 134, 76, {
      transform: 'translate(966, 58)', rx: 3, sw: 1.8, shadow: true
    });
    drawFrustum3D(gS1, [[1024, 104], [1058, 104], [1058, 132], [1024, 132]], [1068, 152]);

    drawPhotoFrame(gS1, defs, ts.stage1Failure.frames[0], 132, 76, {
      transform: 'translate(798, 102)', rx: 3, sw: 1.8, shadow: true
    });
    drawFrustum3D(gS1, [[858, 148], [892, 148], [892, 176], [858, 176]], [902, 200]);

    drawPhotoFrame(gS1, defs, ts.stage1Failure.frames[2], 134, 76, {
      transform: 'translate(966, 150)', rx: 3, sw: 1.8, shadow: true
    });
    drawFrustum3D(gS1, [[1024, 196], [1058, 196], [1058, 224], [1024, 224]], [1068, 246]);

    /* Crimson camera-drag block arrows between frames */
    drawBlockArrow(gS1, 964, 86, 934, 103, { solid: true, shaftHalf: 3.4, headHalf: 7.5, headLen: 9.5 });
    drawBlockArrow(gS1, 932, 148, 962, 165, { solid: true, shaftHalf: 3.4, headHalf: 7.5, headLen: 9.5 });

    T(gS1, 800, 226, 'Dragged by camera', 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'start');
    T(gS1, 800, 245, 'Never leaves view', 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'start');

    gS1.addEventListener('click', () => {
      stopTour();
      playStage1(s1RectPct);
    });

    /* 6. Bottom-Right: No Reobserved Consistency (when camera returns) (x=784..1116, y=284..550) */
    const gS2 = sv('g', {}, svg);
    const s2RectPct = pct(790, 334, 320, 210);
    sv('rect', {
      x: 784, y: 284, width: 332, height: 266, rx: 16,
      fill: 'color-mix(in srgb, var(--c3) 48%, var(--surface))',
      stroke: activeBranch === 'stage2' ? PLUM_INK : 'color-mix(in srgb, var(--c5) 28%, var(--rule))',
      'stroke-width': activeBranch === 'stage2' ? 2.1 : 1.1,
      filter: 'url(#tsShadow)'
    }, gS2);
    T(gS2, 800, 309, ts.stage2Failure.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    T(gS2, 800, 327, `(${ts.stage2Failure.subtitle.toLowerCase()})`, 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');

    /* 2x2 clickable failure-mode tiles backed by authentic server MP4s */
    ts.stage2Failure.modes.forEach((mode, mi) => {
      const col = mi % 2;
      const row = Math.floor(mi / 2);
      const tx = col === 0 ? 800 : 958;
      const ty = row === 0 ? 338 : 442;
      const tw = 142, th = 78;
      const isHit = activeFailId === mode.id;

      const mg = sv('g', {
        class: 'schem-hit',
        tabindex: 0,
        role: 'button',
        'aria-label': `Play ${mode.label} failure video`
      }, gS2);

      drawPhotoFrame(mg, defs, mode.src, tw, th, {
        transform: `translate(${tx}, ${ty})`,
        rx: 3.5,
        stroke: isHit ? PLUM_INK : 'var(--edge)',
        sw: isHit ? 2.4 : 1.8,
        shadow: true
      });

      /* Translucent top-right play badge on every tile */
      sv('circle', {
        cx: tx + tw - 13, cy: ty + 13, r: 9,
        fill: 'rgba(10,12,18,0.68)', stroke: 'rgba(255,255,255,0.45)', 'stroke-width': 0.9
      }, mg);
      sv('polygon', {
        points: `${tx + tw - 15.5},${ty + 9.2} ${tx + tw - 15.5},${ty + 16.8} ${tx + tw - 9},${ty + 13}`,
        fill: '#ffffff'
      }, mg);

      T(
        mg, tx + tw / 2, ty + th + 16, mode.label, 'svg-text',
        `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'middle'
      );

      mg.addEventListener('click', e => {
        e.stopPropagation();
        stopTour();
        playStage2Mode(mode, s2RectPct);
      });
      mg.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          stopTour();
          playStage2Mode(mode, s2RectPct);
        }
      });
      mg.addEventListener('pointermove', e => {
        if (player.activeKey) { hideTip(); return; }
        showTip(e, `<b>${esc(mode.label)}</b>${mode.paradigmLabel ? `<div style="color:var(--mute);font-size:13px">${esc(mode.paradigmLabel)}</div>` : ''}<div style="margin-top:2px;font-size:13px">${esc(mode.cue)} Click to play video.</div>`);
      });
      mg.addEventListener('pointerleave', hideTip);
    });
  }

  /* ---- Mobile / Narrow 1:1 Pixel-Scale Stacked SVG (<920px, >=13.5px text, zero overflow) ---- */
  function drawMobile(W) {
    const pad = 10;
    const iw = W - pad * 2;
    const activeKeys = new Set(ARC_KEY_MAP[activeArcIdx] || []);

    /* Dynamic vertical cursor computation (input panel hugs its first frame) */
    const ffW = Math.min(136, Math.round(iw * 0.42));
    const ffH = Math.round(ffW * 0.64);
    const yIn = 6, hIn = 78 + ffH + 14;
    const yW = yIn + hIn + 22, hW = 204;
    const yExp = yW + hW + 22, hExp = 152;
    const yS1 = yExp + hExp + 22, hS1 = 156;
    const tileW = Math.floor((iw - 28) / 2);
    const tileH = Math.round(tileW * 0.56);
    const yS2 = yS1 + hS1 + 22;
    const hS2 = 52 + (tileH + 24) * 2;
    const H = yS2 + hS2 + 8;

    const svg = svgAt(svgMount, W, H, 'AAAI-27 Figure 1 teaser schematic mobile layout');
    const defs = sv('defs', {}, svg);
    addCardShadowFilter(defs, 'tsShadowM');
    const pct = (x, y, w, h) => ({
      left: (x / W) * 100,
      top: (y / H) * 100,
      width: (w / W) * 100,
      height: (h / H) * 100
    });

    /* Vertical block arrows between stacked regions */
    drawBlockArrow(svg, W / 2, yIn + hIn + 2, W / 2, yW - 2, { active: activeBranch === 'world' });
    drawBlockArrow(svg, W / 2, yW + hW + 2, W / 2, yExp - 2, { active: activeBranch === 'expected' });
    drawBlockArrow(svg, W / 2, yExp + hExp + 2, W / 2, yS1 - 2, { active: activeBranch === 'stage1' });
    drawBlockArrow(svg, W / 2, yS1 + hS1 + 2, W / 2, yS2 - 2, { active: activeBranch === 'stage2' });

    /* 1. Model Input */
    sv('rect', {
      x: pad, y: yIn, width: iw, height: hIn, rx: 14,
      fill: 'color-mix(in srgb, var(--c3) 34%, var(--surface))',
      stroke: 'var(--rule)', 'stroke-width': 1.1
    }, svg);
    T(svg, pad + 12, yIn + 24, 'Model Input', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    T(svg, pad + 12, yIn + 46, '"In the bedroom, a cat jumps onto the bed."', 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
    T(svg, pad + 12, yIn + 65, ts.input.expectedLabel, 'svg-text', `font-size:13px;font-weight:500;fill:${FAIL_INK}`, 'start');

    drawPhotoFrame(svg, defs, ts.input.firstFrame, ffW, ffH, {
      transform: `translate(${pad + 12}, ${yIn + 78})`, rx: 4, sw: 1.6
    });
    const kpX = pad + 22 + ffW;
    const keySz = Math.max(21, Math.min(25, Math.floor((W - kpX - pad - 14) / 6.6)));
    drawKeypadCluster(svg, kpX, yIn + 92, keySz, 3, activeKeys, handleKeyInput);

    /* 2. Interactive World */
    sv('rect', {
      x: pad, y: yW, width: iw, height: hW, rx: 14,
      fill: 'color-mix(in srgb, var(--surface) 80%, transparent)',
      stroke: 'var(--edge)', 'stroke-width': 1.6, 'stroke-dasharray': '6 4.5'
    }, svg);
    T(svg, pad + 12, yW + 24, ts.worldArc.title, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    const arcGap = 5;
    const arcFw = Math.floor((iw - 24 - arcGap * 4) / 5);
    const arcFh = Math.round(arcFw * 0.66);
    ts.worldArc.frames.forEach((f, idx) => {
      const fx = pad + 12 + idx * (arcFw + arcGap);
      const fy = yW + 38 + Math.abs(idx - 2) * 5;
      const fg = sv('g', { class: 'schem-hit' }, svg);
      drawPhotoFrame(fg, defs, f.src, arcFw, arcFh, {
        transform: `translate(${fx}, ${fy})`,
        rx: 2.5,
        stroke: activeArcIdx === idx ? PLUM_INK : 'var(--edge)',
        sw: activeArcIdx === idx ? 2.2 : 1.4
      });
      const cxF = fx + arcFw / 2;
      drawFrustum3D(
        fg,
        [[cxF - arcFw * 0.22, fy + arcFh * 0.58], [cxF + arcFw * 0.22, fy + arcFh * 0.58], [cxF + arcFw * 0.22, fy + arcFh], [cxF - arcFw * 0.22, fy + arcFh]],
        [cxF + (2 - idx) * 6, fy + arcFh + 22],
        { active: activeArcIdx === idx }
      );
      fg.addEventListener('click', () => { stopTour(); activeArcIdx = idx; redraw(); });
    });
    sv('rect', {
      x: W / 2 - 36, y: yW + 126, width: 72, height: 24, rx: 12,
      fill: 'color-mix(in srgb, var(--c3) 76%, var(--c4))', stroke: 'var(--rule)'
    }, svg);
    T(svg, W / 2, yW + 142.5, 'Start', 'svg-text', `font-size:14px;font-weight:500;fill:${PLUM_INK}`, 'middle');
    T(svg, W / 2, yW + 168, 'Is the cat still correct after camera', 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');
    T(svg, W / 2, yW + 186, 'moves away and returns?', 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'middle');

    /* 3. Expected Video */
    const gExp = sv('g', { class: 'schem-hit' }, svg);
    const expPct = pct(pad, yExp, iw, hExp);
    T(gExp, pad + 4, yExp + 20, ts.expectedVideo.title, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawPlayPill(gExp, W - pad - 86, yExp + 3, 84, 23, 'Play clip', player.activeKey === 'expected');
    const efW = Math.floor((iw - 8 - 18) / 4);
    const efH = Math.round(efW * 0.64);
    ts.expectedVideo.frames.forEach((f, idx) => {
      const fx = pad + 4 + idx * (efW + 6);
      const fy = yExp + 32 + idx * 6;
      drawPhotoFrame(gExp, defs, f.src, efW, efH, { transform: `translate(${fx}, ${fy})`, rx: 3, sw: 1.5 });
    });
    T(gExp, W / 2, yExp + hExp - 10, `${ts.expectedVideo.oovLabel} \u2192 Reobserved on bed`, 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'middle');
    gExp.addEventListener('click', () => { stopTour(); playExpected(expPct); });

    /* 4. Failure 1: no robust evolution */
    const gS1 = sv('g', { class: 'schem-hit' }, svg);
    const s1Pct = pct(pad, yS1, iw, hS1);
    sv('rect', {
      x: pad, y: yS1, width: iw, height: hS1, rx: 14,
      fill: 'color-mix(in srgb, var(--c2) 22%, var(--surface))',
      stroke: 'color-mix(in srgb, var(--c1) 30%, var(--rule))'
    }, gS1);
    T(gS1, pad + 12, yS1 + 23, ts.stage1Failure.title, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawPlayPill(gS1, W - pad - 80, yS1 + 7, 68, 22, 'Play', player.activeKey === 'stage1');
    const dfW = Math.floor((iw - 24 - 12) / 3);
    const dfH = Math.round(dfW * 0.62);
    ts.stage1Failure.frames.forEach((src, idx) => {
      drawPhotoFrame(gS1, defs, src, dfW, dfH, {
        transform: `translate(${pad + 12 + idx * (dfW + 6)}, ${yS1 + 36})`, rx: 3, sw: 1.5
      });
    });
    T(gS1, pad + 12, yS1 + hS1 - 14, 'Dragged by camera, never leaves view', 'svg-text', `font-size:14px;font-weight:500;fill:${FAIL_INK}`, 'start');
    gS1.addEventListener('click', () => { stopTour(); playStage1(s1Pct); });

    /* 5. Failure 2: no reobserved consistency (2x2 video-backed failure modes) */
    const gS2 = sv('g', {}, svg);
    const s2Pct = pct(pad, yS2 + 38, iw, hS2 - 42);
    sv('rect', {
      x: pad, y: yS2, width: iw, height: hS2, rx: 14,
      fill: 'color-mix(in srgb, var(--c3) 48%, var(--surface))',
      stroke: 'color-mix(in srgb, var(--c5) 28%, var(--rule))'
    }, gS2);
    T(gS2, pad + 12, yS2 + 23, ts.stage2Failure.title, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    T(gS2, pad + 12, yS2 + 40, `(${ts.stage2Failure.subtitle.toLowerCase()})`, 'svg-text', 'font-size:13px;fill:var(--paper)', 'start');

    ts.stage2Failure.modes.forEach((mode, mi) => {
      const col = mi % 2;
      const row = Math.floor(mi / 2);
      const tx = pad + 10 + col * (tileW + 8);
      const ty = yS2 + 50 + row * (tileH + 24);
      const mg = sv('g', { class: 'schem-hit' }, gS2);
      drawPhotoFrame(mg, defs, mode.src, tileW, tileH, { transform: `translate(${tx}, ${ty})`, rx: 3, sw: 1.5 });
      sv('circle', { cx: tx + tileW - 12, cy: ty + 12, r: 8, fill: 'rgba(10,12,18,0.68)' }, mg);
      sv('polygon', { points: `${tx + tileW - 14.2},${ty + 8.6} ${tx + tileW - 14.2},${ty + 15.4} ${tx + tileW - 8.5},${ty + 12}`, fill: '#fff' }, mg);
      T(mg, tx + tileW / 2, ty + tileH + 15, mode.label, 'svg-text', `font-size:13px;font-weight:500;fill:${FAIL_INK}`, 'middle');
      mg.addEventListener('click', () => { stopTour(); playStage2Mode(mode, s2Pct); });
    });
  }

  function redraw() {
    if (lastW < 60) return;
    svgMount.replaceChildren();
    if (lastW >= 920) drawDesktop();
    else drawMobile(lastW);
  }

  /* 5-step interactive guided tour (#gapTourBtn) */
  function startTour() {
    stopTour();
    player.close();
    touring = true;
    syncTourBtn();

    const steps = [
      () => { activeBranch = 'input'; activeArcIdx = 2; redraw(); },
      () => { activeBranch = 'world'; activeArcIdx = 3; redraw(); },
      () => { activeBranch = 'world'; activeArcIdx = 4; redraw(); },
      () => { activeBranch = 'expected'; activeArcIdx = 2; redraw(); },
      () => { activeBranch = 'stage1'; activeArcIdx = 4; redraw(); },
      () => { activeBranch = 'stage2'; activeArcIdx = 2; redraw(); }
    ];
    steps.forEach((fn, i) => {
      tourTimers.push(setTimeout(fn, i * 1350));
    });
    tourTimers.push(setTimeout(() => {
      activeBranch = null;
      activeArcIdx = 2;
      stopTour();
      redraw();
    }, steps.length * 1350 + 400));
  }

  if (tourBtn) {
    tourBtn.addEventListener('click', () => {
      if (touring) {
        activeBranch = null;
        stopTour();
        redraw();
      } else {
        startTour();
      }
    });
  }

  new ResizeObserver(() => {
    requestAnimationFrame(() => {
      const W = Math.floor(wrap.getBoundingClientRect().width);
      if (W >= 60 && W !== lastW) {
        lastW = W;
        player.close();
        redraw();
      }
    });
  }).observe(wrap);

  onTheme(() => requestAnimationFrame(redraw));
  if (fig) {
    watch(fig, vis => {
      if (!vis) {
        if (touring) stopTour();
        player.close();
      }
    }, 0.1);
  }

  syncTourBtn();
  const initW = Math.floor(wrap.getBoundingClientRect().width);
  if (initW >= 60) {
    lastW = initW;
    redraw();
  }
});

/* ============================================================================
 * 2. AAAI-27 Fig. 2 Dynamic Protocol Overview (#protoFig)
 *    Faithfully anchored to aaai27/figures/Overview.pdf (ref_overview.png)
 * ============================================================================ */
run('protoFig', function protoFig() {
  const fig = $('#protoFig');
  const ov = D.overviewSchematic;
  if (!fig || !ov) return;

  fig.replaceChildren();
  const wrap = h('div', { class: 'schem-wrap', style: 'position:relative;width:100%;min-width:0' });
  const svgMount = h('div', { style: 'width:100%' });
  const foot = h('div', { class: 'schem-foot' });
  const capEl = h('p', { class: 'schem-cap', 'aria-live': 'polite' });

  const ctl = h('div', { style: 'display:flex;align-items:center;gap:6px;flex-wrap:wrap' });
  const stageTabs = h('div', { class: 'ov-stages', role: 'group', 'aria-label': 'Overview stages' });
  [
    [1, 'Input'],
    [2, 'Unified control'],
    [3, 'WRBench metric']
  ].forEach(([n, lbl]) => {
    const b = h('button', { type: 'button', dataset: { n: String(n) }, 'aria-pressed': 'false' });
    b.innerHTML = `<b>${n}</b>${esc(lbl)}`;
    stageTabs.appendChild(b);
  });
  const playBtn = h('button', { type: 'button', class: 'tbtn', style: 'padding:5.5px 12px;font-size:13px' });
  ctl.append(stageTabs, playBtn);
  foot.append(capEl, ctl);
  wrap.append(svgMount, foot);
  fig.appendChild(wrap);

  const stageBtns = $$('button', stageTabs);

  const IFACE_META = {
    explicit: { count: 12, lines: ['Explicit Camera', 'Parameters'], note: 'Explicit 3D camera trajectories or extrinsics, 12 configurations.' },
    actions: { count: 2, lines: ['Native Action Signals'], note: 'Discrete native action signals such as WASD or turn codes, 2 configurations.' },
    geometry: { count: 2, lines: ['Rendered Geometric', 'Conditions'], note: 'Rendered depth, point-cloud, or 3D cache guidance, 2 configurations.' },
    prompt: { count: 7, lines: ['Camera Prompt for', 'API Models'], note: 'Natural-language camera prompts for commercial TI2V APIs, 7 configurations.' }
  };

  const EVAL_META = {
    qwen35: 'Visible Spatial and State Consistency on all 9,600 clips (2 fps); Reobserved Spatial and State Consistency only on the 2,073 judgeable clips.',
    qwen3vl: 'Selects 2,073 of 9,600 judgeable clips; human balanced accuracy 0.954 spatial, 0.943 state.',
    dinov2: 'Visual Integrity over all 9,600 clips at 3 fps (Spearman \u03C1 = 0.709).',
    vggt: 'Requested-Camera Precision on 7,500 certified local rows; Prompt-Camera Alignment on 7,800 common-yaw rows.'
  };

  const CAM_MODES = {
    yaw_rl: { label: '30\u00B0 or 60\u00B0 R\u2192L yaw', keys: ['D', '\u2192'], clips: '3,900', support: '40.2%' },
    yaw_lr: { label: '30\u00B0 or 60\u00B0 L\u2192R yaw', keys: ['A', '\u2190'], clips: '3,900', support: '12.9%' },
    static: { label: 'a static camera', keys: ['W', 'S', '\u2191', '\u2193'], clips: '1,800', support: '0.1%' }
  };

  const KEY_TO_CAM = {
    D: 'yaw_rl', '\u2192': 'yaw_rl',
    A: 'yaw_lr', '\u2190': 'yaw_lr',
    W: 'static', S: 'static', '\u2191': 'static', '\u2193': 'static'
  };

  let activeStage = 0;
  let activeCond = 'full';
  let activeCam = 'yaw_rl';
  let activeIface = 'explicit';
  let activeFanIdx = 0;
  let activeEval = null;
  let touring = false;
  let timers = [];
  let lastW = 0;

  /* Official icons reused from the paper's Overview figure source (assets/icons/) */
  const ICON = {
    clapper: 'assets/icons/clapper.svg',
    gears: 'assets/icons/gears.svg',
    checklist: 'assets/icons/checklist.svg',
    qwen: 'assets/icons/qwen.svg',
    dino: 'assets/icons/dino_cap.svg',
    vggt: 'assets/icons/vggt_cam.svg'
  };
  function iconAt(parent, href, x, y, size) {
    return sv('image', { href, x, y, width: size, height: size, preserveAspectRatio: 'xMidYMid meet' }, parent);
  }
  function drawClapperIcon(parent, x, y) { iconAt(parent, ICON.clapper, x - 1, y - 1, 34); }
  function drawTwinGears(parent, x, y) { iconAt(parent, ICON.gears, x - 2, y - 3, 32); }
  function drawChecklistIcon(parent, x, y) { iconAt(parent, ICON.checklist, x - 3, y - 1, 32); }

  function drawEvalEmblem(parent, id, cx, cy) {
    const href = (id === 'qwen35' || id === 'qwen3vl') ? ICON.qwen : id === 'dinov2' ? ICON.dino : ICON.vggt;
    const size = href === ICON.qwen ? 28 : 32;
    iconAt(parent, href, cx - size / 2, cy - size / 2, size);
  }

  function stageCaption() {
    const evObj = ov.input.eventMatrix.find(c => c.id === activeCond) || ov.input.eventMatrix[1];
    const camObj = CAM_MODES[activeCam] || CAM_MODES.yaw_rl;
    const ifcMeta = IFACE_META[activeIface] || IFACE_META.explicit;
    if (activeStage === 1) {
      return `<b>1. Input.</b> ${esc(evObj.label)} event, ${esc(evObj.verb)}, under ${esc(camObj.label)}.`;
    }
    if (activeStage === 2) {
      return `<b>2. Unified control.</b> ${esc(ifcMeta.lines.join(' '))}, used by ${ifcMeta.count} configurations.`;
    }
    if (activeStage === 3) {
      return `<b>3. WRBench metric.</b> Qwen 3 VL keeps the 2,073 judgeable clips of 9,600 for reobserved scoring.`;
    }
    return `Click any part of the figure to inspect it.`;
  }

  function updateFooter() {
    fig.dataset.stage = String(activeStage);
    setTab(stageTabs, activeStage ? stageBtns[activeStage - 1] : null);
    capEl.innerHTML = stageCaption();
  }

  function handleKeyClick(k) {
    stopTour();
    activeCam = KEY_TO_CAM[k.toUpperCase()] || KEY_TO_CAM[k] || 'yaw_rl';
    activeStage = 1;
    updateFooter();
    redraw();
  }

  /* ---- Desktop Proportional SVG Canvas (1120 x 400, exact ref_overview.png geometry) ---- */
  function drawDesktop() {
    const W = 1120, H = 400;
    const svg = svgAt(svgMount, W, H, 'AAAI-27 Figure 2 WRBench protocol overview: input camera, 2 by 2 event axes, scene, unified camera control, 3D yaw trajectory fan, and four open-weight evaluators');
    const defs = sv('defs', {}, svg);
    addCardShadowFilter(defs, 'ovShadow');

    const camMode = CAM_MODES[activeCam] || CAM_MODES.yaw_rl;
    const activeKeys = new Set(camMode.keys);
    const dimOp = st => (activeStage === 0 || activeStage === st) ? '1' : '0.46';

    /* 1. Top-Left Panel: Input (x=4..668, y=6..158) */
    const gIn = sv('g', { style: `opacity:${dimOp(1)};transition:opacity .22s` }, svg);
    sv('rect', {
      x: 4, y: 6, width: 664, height: 152, rx: 13,
      fill: 'var(--surface)',
      stroke: activeStage === 1 ? PLUM_INK : 'var(--rule)',
      'stroke-width': activeStage === 1 ? 2.1 : 1.15,
      filter: 'url(#ovShadow)'
    }, gIn);

    T(gIn, 20, 32, ov.input.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    T(gIn, 115, 32, 'Camera', 'svg-text', 'font-size:16px;font-weight:500;fill:var(--paper)', 'middle');
    T(gIn, 352, 32, 'Event', 'svg-text', 'font-size:16px;font-weight:500;fill:var(--paper)', 'middle');
    T(gIn, 554, 32, 'Scene', 'svg-text', 'font-size:16px;font-weight:500;fill:var(--paper)', 'middle');
    drawClapperIcon(gIn, 624, 10);

    /* Camera 3D keycaps */
    drawKeypadCluster(gIn, 22, 52, 27, 4, activeKeys, handleKeyClick);

    /* Event 2x2 matrix inside State (up) x Spatial (right) Cartesian axes */
    sv('line', { x1: 248, y1: 133, x2: 248, y2: 45, stroke: 'var(--edge)', 'stroke-width': 2 }, gIn);
    sv('polygon', { points: '248,38 244,46 252,46', fill: 'var(--edge)' }, gIn);
    sv('line', { x1: 248, y1: 133, x2: 452, y2: 133, stroke: 'var(--edge)', 'stroke-width': 2 }, gIn);
    sv('polygon', { points: '459,133 451,129 451,137', fill: 'var(--edge)' }, gIn);

    const yAxLbl = T(gIn, 0, 0, ov.input.yAxis, 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');
    yAxLbl.setAttribute('transform', 'translate(235, 76) rotate(-90)');
    T(gIn, 430, 149, ov.input.xAxis, 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');

    ov.input.eventMatrix.forEach((ev, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const ex = 256 + col * 99;
      const ey = 45 + row * 43;
      const ew = 93, eh = 38;
      const isOn = activeCond === ev.id;
      const eg = sv('g', {
        class: 'schem-hit',
        tabindex: 0,
        role: 'button',
        'aria-label': `${ev.label} event: ${ev.verb}`
      }, gIn);
      sv('rect', {
        x: ex, y: ey, width: ew, height: eh, rx: 6.5,
        fill: ev.accent ? 'color-mix(in srgb, var(--c4) 56%, var(--surface))' : 'var(--panel)',
        stroke: isOn ? PLUM_INK : 'var(--rule)',
        'stroke-width': isOn ? 2 : 1
      }, eg);
      T(eg, ex + ew / 2, ey + 15.5, ev.label, 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');
      T(eg, ex + ew / 2, ey + 31, ev.verb, 'svg-text', 'font-size:13px;font-style:italic;fill:var(--text)', 'middle');

      const pickEv = () => {
        stopTour();
        activeCond = ev.id;
        activeStage = 1;
        updateFooter();
        redraw();
      };
      eg.addEventListener('click', pickEv);
      eg.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickEv(); }
      });
    });

    /* Scene frame */
    drawPhotoFrame(gIn, defs, ov.input.sceneFrame, 144, 90, {
      transform: 'translate(482, 43)', rx: 3, sw: 2, shadow: true
    });

    /* 2. Bottom-Left Panel: Unified Camera Control (x=4..308, y=186..394) */
    const gCtrl = sv('g', { style: `opacity:${dimOp(2)};transition:opacity .22s` }, svg);
    sv('rect', {
      x: 4, y: 186, width: 304, height: 208, rx: 13,
      fill: 'var(--surface)',
      stroke: activeStage === 2 ? STEEL_INK : 'var(--rule)',
      'stroke-width': activeStage === 2 ? 2.1 : 1.15,
      filter: 'url(#ovShadow)'
    }, gCtrl);
    T(gCtrl, 20, 213, ov.unifiedControl.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawTwinGears(gCtrl, 268, 194);

    /* Dashed inner stack of 4 camera-control interfaces */
    sv('rect', {
      x: 16, y: 223, width: 184, height: 161, rx: 10,
      fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.6, 'stroke-dasharray': '6 4.5'
    }, gCtrl);

    ov.unifiedControl.interfaces.forEach((ifc, idx) => {
      const meta = IFACE_META[ifc.id] || { count: 0, lines: [ifc.label], note: '' };
      const ix = 24;
      const iy = 230 + idx * 37.5;
      const iw = 168, ih = 33.5;
      const isOn = activeIface === ifc.id;
      const ig = sv('g', { class: 'schem-hit', tabindex: 0, role: 'button' }, gCtrl);
      sv('rect', {
        x: ix, y: iy, width: iw, height: ih, rx: 6.5,
        fill: ifc.accent ? 'color-mix(in srgb, var(--c4) 56%, var(--surface))' : 'var(--panel)',
        stroke: isOn ? STEEL_INK : 'var(--rule2)',
        'stroke-width': isOn ? 1.9 : 1
      }, ig);
      if (meta.lines.length === 2) {
        T(ig, ix + iw / 2, iy + 13.5, meta.lines[0], 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
        T(ig, ix + iw / 2, iy + 27.5, meta.lines[1], 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
      } else {
        T(ig, ix + iw / 2, iy + 21, meta.lines[0], 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
      }
      ig.addEventListener('click', () => {
        stopTour();
        activeIface = ifc.id;
        activeStage = 2;
        updateFooter();
        redraw();
      });
      ig.addEventListener('pointermove', e => showTip(e, `<b>${esc(ifc.label)}</b><div style="color:var(--mute);font-size:13px;margin-top:2px">${esc(meta.note)}</div>`));
      ig.addEventListener('pointerleave', hideTip);
    });

    /* Companion Unified OpenCV C2W Sidecar (bottom-right, leaving channel above for wavy arrow) */
    const gSide = sv('g', { style: 'cursor:help' }, gCtrl);
    sv('rect', {
      x: 212, y: 288, width: 84, height: 96, rx: 10,
      fill: 'color-mix(in srgb, var(--c2) 34%, var(--surface))',
      stroke: 'var(--c1)', 'stroke-width': 1.5, 'stroke-dasharray': '5.5 4'
    }, gSide);
    ['Unified', 'OpenCV', 'C2W', 'Sidecar'].forEach((ln, li) => {
      T(gSide, 254, 313 + li * 17, ln, 'svg-text', `font-size:13px;font-weight:500;fill:${STEEL_INK}`, 'middle');
    });
    gSide.addEventListener('pointermove', e => showTip(e, '<b>Unified OpenCV C2W Sidecar</b><div style="color:var(--mute);font-size:13px;margin-top:2px">Canonical camera-to-world pose specification shared across all local backends.</div>'));
    gSide.addEventListener('pointerleave', hideTip);

    /* 3. Bottom-Center: 3D Perspective Yaw Trajectory Fan (OPEN ON CANVAS, x=328..674, y=194..394) */
    const gFan = sv('g', { style: `opacity:${dimOp(2)};transition:opacity .22s` }, svg);
    const isStatic = activeCam === 'static';
    const isRev = activeCam === 'yaw_lr';
    const fanSpecs = [
      {
        idx: 0, tf: 'translate(332, 208)', w: 134, h: 82,
        label: '0\u00B0 Start view',
        base: [[374, 264], [424, 264], [424, 298], [374, 298]], apex: [399, 342]
      },
      {
        idx: 1, tf: 'translate(476, 212) skewY(8.5)', w: 118, h: 80,
        label: isStatic ? '0\u00B0 Static hold' : (isRev ? '30\u00B0 Left yaw' : '30\u00B0 Right yaw'),
        base: [[508, 276], [554, 284], [548, 316], [502, 308]], apex: [492, 356]
      },
      {
        idx: 2, tf: 'translate(604, 244) skewY(25)', w: 64, h: 82,
        label: isStatic ? '0\u00B0 Static hold' : '60\u00B0 Out-of-view peak',
        base: [[614, 308], [646, 324], [636, 356], [604, 340]], apex: [578, 384]
      }
    ];

    fanSpecs.forEach(sp => {
      const f = ov.trajectoryFan.frames[isStatic ? 0 : sp.idx] || ov.trajectoryFan.frames[0];
      const isHit = activeFanIdx === sp.idx;
      const fg = sv('g', { class: 'schem-hit' }, gFan);
      drawPhotoFrame(fg, defs, f.src, sp.w, sp.h, {
        transform: sp.tf,
        rx: 3,
        stroke: isHit ? PLUM_INK : 'var(--edge)',
        sw: isHit ? 2.4 : 1.9,
        shadow: true
      });
      drawFrustum3D(fg, sp.base, sp.apex, { active: isHit });
      fg.addEventListener('click', () => {
        stopTour();
        activeFanIdx = sp.idx;
        activeStage = 2;
        updateFooter();
        redraw();
      });
      fg.addEventListener('pointermove', e => showTip(e, `<b>${esc(sp.label)}</b><div style="color:var(--mute);font-size:13px">${esc(camMode.label)}</div>`));
      fg.addEventListener('pointerleave', hideTip);
    });

    /* Start pill + bold curved go-and-return sweep arrow */
    sv('rect', {
      x: 356, y: 350, width: 86, height: 32, rx: 16,
      fill: 'color-mix(in srgb, var(--c3) 76%, var(--c4))',
      stroke: 'color-mix(in srgb, var(--c5) 45%, var(--rule))',
      'stroke-width': 1.2, filter: 'url(#ovShadow)'
    }, gFan);
    T(gFan, 399, 371, ov.trajectoryFan.startLabel, 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'middle');

    if (!isStatic) {
      const arcId = 'wrbOvSweepArc';
      /* One continuous go-and-return sweep: out along the fan, a wide rounded turn, back with an arrowhead */
      const mk = sv('marker', {
        id: 'wrbOvSweepHead', viewBox: '0 0 10 10', refX: 6.5, refY: 5,
        markerWidth: 3.4, markerHeight: 3.4, orient: 'auto', markerUnits: 'strokeWidth'
      }, sv('defs', {}, gFan));
      sv('path', {
        d: 'M 1.5 1.2 L 7.5 5 L 1.5 8.8', fill: 'none', stroke: FAIL_INK,
        'stroke-width': 1.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
      }, mk);
      sv('path', {
        id: arcId,
        d: 'M 452 362 C 486 368, 518 375, 536 383 C 553 391, 549 404, 528 404 C 515 404, 503 401, 493 397',
        fill: 'none', stroke: FAIL_INK, 'stroke-width': 2.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
        'marker-end': 'url(#wrbOvSweepHead)'
      }, gFan);
      if (!RM) {
        const dot = sv('circle', { r: 3.6, fill: FAIL_INK }, gFan);
        const am = sv('animateMotion', { dur: '2.3s', repeatCount: 'indefinite', keyPoints: '0;1', keyTimes: '0;1', calcMode: 'spline', keySplines: '0.4 0 0.2 1' }, dot);
        sv('mpath', { href: `#${arcId}` }, am);
      }
    } else {
      T(gFan, 514, 374, 'Static hold (0\u00B0 yaw)', 'svg-text', 'font-size:14px;font-weight:500;fill:var(--mute)', 'middle');
    }

    /* 4. Right Full-Height Panel: WRBench Metric (x=706..1116, y=6..394) */
    const gMet = sv('g', { style: `opacity:${dimOp(3)};transition:opacity .22s` }, svg);
    sv('rect', {
      x: 706, y: 6, width: 410, height: 388, rx: 13,
      fill: 'color-mix(in srgb, var(--c3) 42%, var(--surface))',
      stroke: activeStage === 3 ? PLUM_INK : 'color-mix(in srgb, var(--c5) 26%, var(--rule))',
      'stroke-width': activeStage === 3 ? 2.1 : 1.15,
      filter: 'url(#ovShadow)'
    }, gMet);
    T(gMet, 724, 35, ov.metrics.title, 'svg-text', `font-size:18px;font-weight:500;fill:${PLUM_INK}`, 'start');
    drawChecklistIcon(gMet, 1078, 12);

    const bandLayout = [
      { y: 52, h: 88 },
      { y: 152, h: 72 },
      { y: 236, h: 66 },
      { y: 314, h: 66 }
    ];

    ov.metrics.evaluators.forEach((ev, idx) => {
      const bl = bandLayout[idx];
      const bx = 719, bw = 384;
      const cy = bl.y + bl.h / 2;
      const isHit = activeEval === ev.id;
      const eg = sv('g', { class: 'schem-hit', tabindex: 0, role: 'button' }, gMet);
      sv('rect', {
        x: bx, y: bl.y, width: bw, height: bl.h, rx: 12,
        fill: 'var(--surface)',
        stroke: isHit ? PLUM_INK : 'var(--edge)',
        'stroke-width': isHit ? 2.1 : 1.6,
        'stroke-dasharray': '7 5'
      }, eg);

      const cleanSlash = s => String(s).replace(/\s*\/\s*/g, '/');
      T(eg, bx + 14, cy + 5, ev.model, 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'start');
      drawEvalEmblem(eg, ev.id, bx + 112, cy);

      const lx = bx + 138;
      if (ev.lines.length === 2) {
        T(eg, lx, cy - 8, cleanSlash(ev.lines[0]), 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
        T(eg, lx, cy + 15, cleanSlash(ev.lines[1]), 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
      } else if (ev.note) {
        T(eg, lx, cy - 6, cleanSlash(ev.lines[0]), 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
        sv('rect', {
          x: lx, y: cy + 4, width: 102, height: 20, rx: 10,
          fill: 'color-mix(in srgb, var(--c4) 44%, var(--surface))',
          stroke: 'color-mix(in srgb, var(--c5) 45%, transparent)'
        }, eg);
        T(eg, lx + 51, cy + 18.5, ev.note, 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
      } else {
        T(eg, lx, cy + 5, cleanSlash(ev.lines[0]), 'svg-text', 'font-size:14px;fill:var(--paper)', 'start');
      }

      eg.addEventListener('click', () => {
        stopTour();
        activeEval = activeEval === ev.id ? null : ev.id;
        activeStage = 3;
        updateFooter();
        redraw();
      });
      eg.addEventListener('pointermove', e => showTip(e, `<b>${esc(ev.model)}</b><div style="color:var(--mute);font-size:13px;margin-top:2px">${esc(EVAL_META[ev.id] || '')}</div>`));
      eg.addEventListener('pointerleave', hideTip);
    });

    /* 5. Four Paper Hollow Block Arrows Drawn on Top (exact ref_overview.png crossings) */
    drawBlockArrow(svg, 115, 134, 115, 190, { active: activeStage === 1 || activeStage === 2 });
    drawBlockArrow(svg, 542, 160, 542, 203, { active: activeStage === 1 || activeStage === 2 });
    drawBlockArrow(svg, 202, 255, 326, 255, { wavy: true, active: activeStage === 2 });
    drawBlockArrow(svg, 674, 252, 703, 252, { active: activeStage === 2 || activeStage === 3 });
  }

  /* ---- Mobile / Narrow 1:1 Pixel-Scale Stacked SVG (<920px, >=13.5px text, zero overflow) ---- */
  function drawMobile(W) {
    const pad = 10;
    const iw = W - pad * 2;
    const camMode = CAM_MODES[activeCam] || CAM_MODES.yaw_rl;
    const activeKeys = new Set(camMode.keys);

    const yIn = 6, hIn = 286;
    const yCtrl = yIn + hIn + 22, hCtrl = 212;
    const yFan = yCtrl + hCtrl + 22, hFan = 166;
    const yMet = yFan + hFan + 22, hMet = 332;
    const H = yMet + hMet + 8;

    const svg = svgAt(svgMount, W, H, 'AAAI-27 Figure 2 protocol overview mobile layout');
    const defs = sv('defs', {}, svg);

    drawBlockArrow(svg, W / 2, yIn + hIn + 2, W / 2, yCtrl - 2, { active: activeStage === 1 || activeStage === 2 });
    drawBlockArrow(svg, W / 2, yCtrl + hCtrl + 2, W / 2, yFan - 2, { active: activeStage === 2 });
    drawBlockArrow(svg, W / 2, yFan + hFan + 2, W / 2, yMet - 2, { active: activeStage === 2 || activeStage === 3 });

    /* 1. Input */
    sv('rect', { x: pad, y: yIn, width: iw, height: hIn, rx: 13, fill: 'var(--surface)', stroke: 'var(--rule)' }, svg);
    T(svg, pad + 12, yIn + 25, '1. Input (Camera, Event, Scene)', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');

    const scW = Math.min(132, Math.round(iw * 0.40));
    const scH = Math.round(scW * 0.63);
    drawPhotoFrame(svg, defs, ov.input.sceneFrame, scW, scH, { transform: `translate(${pad + 12}, ${yIn + 40})`, rx: 3, sw: 1.6 });
    const kpX = pad + 22 + scW;
    const keySz = Math.max(21, Math.min(25, Math.floor((W - kpX - pad - 12) / 6.6)));
    drawKeypadCluster(svg, kpX, yIn + 52, keySz, 3, activeKeys, handleKeyClick);

    /* 2x2 Event L-axis matrix */
    const axX = pad + 28, axY = yIn + 256, axW = iw - 44;
    const cellW = Math.floor((axW - 16) / 2);
    sv('line', { x1: axX, y1: axY, x2: axX, y2: yIn + 144, stroke: 'var(--edge)', 'stroke-width': 1.8 }, svg);
    sv('line', { x1: axX, y1: axY, x2: axX + axW, y2: axY, stroke: 'var(--edge)', 'stroke-width': 1.8 }, svg);
    const stL = T(svg, 0, 0, 'State \u2191', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
    stL.setAttribute('transform', `translate(${pad + 15}, ${yIn + 200}) rotate(-90)`);
    T(svg, axX + axW - 4, axY + 18, 'Spatial \u2192', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'end');

    ov.input.eventMatrix.forEach((ev, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const ex = axX + 7 + col * (cellW + 6);
      const ey = yIn + 146 + row * 52;
      const eg = sv('g', { class: 'schem-hit' }, svg);
      sv('rect', {
        x: ex, y: ey, width: cellW, height: 46, rx: 6,
        fill: ev.accent ? 'color-mix(in srgb, var(--c4) 56%, var(--surface))' : 'var(--panel)',
        stroke: activeCond === ev.id ? PLUM_INK : 'var(--rule)',
        'stroke-width': activeCond === ev.id ? 2 : 1
      }, eg);
      T(eg, ex + cellW / 2, ey + 19, ev.label, 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'middle');
      T(eg, ex + cellW / 2, ey + 36, ev.verb, 'svg-text', 'font-size:13px;font-style:italic;fill:var(--text)', 'middle');
      eg.addEventListener('click', () => { stopTour(); activeCond = ev.id; activeStage = 1; updateFooter(); redraw(); });
    });

    /* 2. Unified Camera Control */
    sv('rect', { x: pad, y: yCtrl, width: iw, height: hCtrl, rx: 13, fill: 'var(--surface)', stroke: 'var(--rule)' }, svg);
    T(svg, pad + 12, yCtrl + 25, '2. Unified Camera Control', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    const sideW = 76;
    const listW = iw - 24 - sideW - 8;
    ov.unifiedControl.interfaces.forEach((ifc, idx) => {
      const iy = yCtrl + 38 + idx * 40;
      const ig = sv('g', { class: 'schem-hit' }, svg);
      sv('rect', {
        x: pad + 12, y: iy, width: listW, height: 34, rx: 6,
        fill: ifc.accent ? 'color-mix(in srgb, var(--c4) 56%, var(--surface))' : 'var(--panel)',
        stroke: activeIface === ifc.id ? STEEL_INK : 'var(--rule2)',
        'stroke-width': activeIface === ifc.id ? 1.9 : 1
      }, ig);
      T(ig, pad + 12 + listW / 2, iy + 21.5, ifc.label, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
      ig.addEventListener('click', () => { stopTour(); activeIface = ifc.id; activeStage = 2; updateFooter(); redraw(); });
    });
    const sx = pad + 12 + listW + 8;
    sv('rect', {
      x: sx, y: yCtrl + 38, width: sideW, height: 154, rx: 9,
      fill: 'color-mix(in srgb, var(--c2) 34%, var(--surface))',
      stroke: 'var(--c1)', 'stroke-width': 1.4, 'stroke-dasharray': '5 4'
    }, svg);
    ['Unified', 'OpenCV', 'C2W', 'Sidecar'].forEach((ln, li) => {
      T(svg, sx + sideW / 2, yCtrl + 88 + li * 18, ln, 'svg-text', `font-size:13px;font-weight:500;fill:${STEEL_INK}`, 'middle');
    });

    /* 3. 3-Frame Yaw Trajectory Fan */
    const fw = Math.floor((iw - 20) / 3);
    const fh = Math.round(fw * 0.63);
    ov.trajectoryFan.frames.forEach((f, idx) => {
      const fx = pad + 4 + idx * (fw + 6);
      const fy = yFan + 8 + idx * 8;
      const fg = sv('g', { class: 'schem-hit' }, svg);
      drawPhotoFrame(fg, defs, (activeCam === 'static' ? ov.trajectoryFan.frames[0] : f).src, fw, fh, {
        transform: `translate(${fx}, ${fy})`, rx: 3, sw: 1.6
      });
      const cxF = fx + fw / 2;
      drawFrustum3D(
        fg,
        [[cxF - fw * 0.22, fy + fh * 0.58], [cxF + fw * 0.22, fy + fh * 0.58], [cxF + fw * 0.22, fy + fh], [cxF - fw * 0.22, fy + fh]],
        [cxF - idx * 8, fy + fh + 26],
        { active: activeFanIdx === idx }
      );
      fg.addEventListener('click', () => { stopTour(); activeFanIdx = idx; redraw(); });
    });
    sv('rect', { x: pad + 16, y: yFan + hFan - 30, width: 72, height: 26, rx: 13, fill: 'color-mix(in srgb, var(--c3) 76%, var(--c4))' }, svg);
    T(svg, pad + 52, yFan + hFan - 12.5, 'Start', 'svg-text', `font-size:14px;font-weight:500;fill:${PLUM_INK}`, 'middle');
    T(svg, pad + 102, yFan + hFan - 12.5, `${camMode.label} \u2192 Re-observe`, 'svg-text', `font-size:13px;font-weight:500;fill:${FAIL_INK}`, 'start');

    /* 4. WRBench Metric */
    sv('rect', {
      x: pad, y: yMet, width: iw, height: hMet, rx: 13,
      fill: 'color-mix(in srgb, var(--c3) 42%, var(--surface))',
      stroke: 'color-mix(in srgb, var(--c5) 26%, var(--rule))'
    }, svg);
    T(svg, pad + 12, yMet + 25, '3. WRBench Metric', 'svg-text', `font-size:16px;font-weight:500;fill:${PLUM_INK}`, 'start');
    const cleanSlashM = s => String(s).replace(/\s*\/\s*/g, '/');
    let curBandY = yMet + 38;
    ov.metrics.evaluators.forEach(ev => {
      const twoLine = ev.lines.length >= 2;
      const bh = twoLine ? 76 : 58;
      const by = curBandY;
      curBandY += bh + 8;
      sv('rect', {
        x: pad + 10, y: by, width: iw - 20, height: bh, rx: 10,
        fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4.5'
      }, svg);
      drawEvalEmblem(svg, ev.id, pad + 31, by + bh / 2);
      T(svg, pad + 54, by + 21, ev.model + (ev.note ? ` (${ev.note})` : ''), 'svg-text', 'font-size:14px;font-weight:500;fill:var(--paper)', 'start');
      if (twoLine) {
        T(svg, pad + 54, by + 41, cleanSlashM(ev.lines[0]), 'svg-text', 'font-size:13px;fill:var(--text)', 'start');
        T(svg, pad + 54, by + 59, cleanSlashM(ev.lines[1]), 'svg-text', 'font-size:13px;fill:var(--text)', 'start');
      } else {
        T(svg, pad + 54, by + 42, cleanSlashM(ev.lines[0]), 'svg-text', 'font-size:13px;fill:var(--text)', 'start');
      }
    });
  }

  function redraw() {
    if (lastW < 60) return;
    svgMount.replaceChildren();
    if (lastW >= 920) drawDesktop();
    else drawMobile(lastW);
  }

  function setPlayLabel() {
    playBtn.innerHTML = touring
      ? '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M4 2.5v9M10 2.5v9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>Pause'
      : '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3.5 2v10l8.5-5z" fill="currentColor"/></svg>Play pass';
    playBtn.setAttribute('aria-label', touring ? 'Pause overview pass' : 'Play overview pass');
  }

  function stopTour() {
    timers.forEach(clearTimeout);
    timers = [];
    touring = false;
    setPlayLabel();
  }

  function startTour() {
    stopTour();
    touring = true;
    setPlayLabel();
    const dwell = 2100;
    [1, 2, 3].forEach((n, idx) => {
      timers.push(setTimeout(() => {
        activeStage = n;
        activeFanIdx = idx;
        updateFooter();
        redraw();
      }, idx * dwell));
    });
    timers.push(setTimeout(() => {
      activeStage = 0;
      activeFanIdx = 0;
      stopTour();
      updateFooter();
      redraw();
    }, 3 * dwell + 200));
  }

  stageBtns.forEach(b => b.addEventListener('click', () => {
    stopTour();
    const n = +b.dataset.n;
    activeStage = activeStage === n ? 0 : n;
    updateFooter();
    redraw();
  }));

  playBtn.addEventListener('click', () => {
    if (touring) {
      activeStage = 0;
      stopTour();
      updateFooter();
      redraw();
    } else {
      startTour();
    }
  });

  new ResizeObserver(() => {
    requestAnimationFrame(() => {
      const W = Math.floor(wrap.getBoundingClientRect().width);
      if (W >= 60 && W !== lastW) {
        lastW = W;
        redraw();
      }
    });
  }).observe(wrap);

  onTheme(() => requestAnimationFrame(redraw));
  setPlayLabel();
  updateFooter();
  const initW = Math.floor(wrap.getBoundingClientRect().width);
  if (initW >= 60) {
    lastW = initW;
    redraw();
  }
});

/* ============================================================================
 * 3. Linked 2D Diagnostic Frontier Scatter (#pareto + #paretoTabs + #paretoCap)
 * ============================================================================ */
run('pareto', function pareto() {
  const host = $('#pareto');
  if (!host) return;
  const tabsEl = $('#paretoTabs');
  const capEl = $('#paretoCap');

  const VIEWS = {
    'support-state': {
      aria: 'Re-observation Support versus Reobserved State Consistency across 23 configurations',
      xLabel: 'Re-observation Support (%) \u2192',
      yLabel: 'Reobserved State Consistency \u2192',
      xDom: [0, 80],
      yDom: [0.40, 0.84],
      xTicksWide: [0, 20, 40, 60, 80],
      xTicksNarrow: [0, 20, 40, 60, 80],
      yTicks: [0.45, 0.55, 0.65, 0.75],
      fmtX: v => v + '%',
      fmtY: v => v.toFixed(2),
      fmtValX: v => v.toFixed(1) + '%',
      fmtValY: v => v.toFixed(3),
      getX: m => m.support,
      getY: m => m.reobsState,
      cap: 'Re-observation support ranges from 1.0% to 73.0% but correlates at <b>\u22120.15</b> with reobserved state. Hollow rings: support below 10%.',
      prefs: {
        inspatio_world_14b: [0, -14, 'middle'],
        gen3c: [-12, 4, 'end'],
        recammaster: [-12, 4, 'end'],
        liveworld: [12, 4, 'start'],
        wan22_fun_a14b_cam: [12, 14, 'start'],
        hailuo_2_3: [12, 16, 'start'],
        lingbot_world_act: [12, -8, 'start'],
        hydra: [12, 4, 'start']
      }
    },
    'align-vis': {
      aria: 'Prompt-Camera Alignment versus Visible State Consistency across 23 configurations',
      xLabel: 'Prompt-Camera Alignment \u2192',
      yLabel: 'Visible State Consistency \u2192',
      xDom: [-0.04, 1.02],
      yDom: [0.40, 0.84],
      xTicksWide: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
      xTicksNarrow: [0.0, 0.5, 1.0],
      yTicks: [0.45, 0.55, 0.65, 0.75],
      fmtX: v => v.toFixed(1),
      fmtY: v => v.toFixed(2),
      fmtValX: v => v.toFixed(3),
      fmtValY: v => v.toFixed(3),
      getX: m => m.camAlign,
      getY: m => m.visState,
      cap: 'Prompt-only APIs lead Visible State Consistency (up to <b>0.759</b>) at near-zero Prompt-Camera Alignment (<b>0.013 to 0.094</b>), at the cost of camera compliance.',
      prefs: {
        inspatio_world_14b: [0, -14, 'middle'],
        gen3c: [12, -6, 'start'],
        recammaster: [-12, 15, 'end'],
        liveworld: [-12, -8, 'end'],
        wan22_fun_a14b_cam: [-12, -8, 'end'],
        hailuo_2_3: [12, 4, 'start'],
        lingbot_world_act: [12, 4, 'start'],
        hydra: [-12, 16, 'end']
      }
    },
    'reobs-pair': {
      aria: 'Reobserved Spatial Consistency versus Reobserved State Consistency across 23 configurations',
      xLabel: 'Reobserved Spatial Consistency \u2192',
      yLabel: 'Reobserved State Consistency \u2192',
      xDom: [0.46, 0.90],
      yDom: [0.40, 0.85],
      xTicksWide: [0.50, 0.60, 0.70, 0.80, 0.90],
      xTicksNarrow: [0.50, 0.65, 0.80],
      yTicks: [0.45, 0.55, 0.65, 0.75, 0.85],
      fmtX: v => v.toFixed(2),
      fmtY: v => v.toFixed(2),
      fmtValX: v => v.toFixed(3),
      fmtValY: v => v.toFixed(3),
      getX: m => m.reobsSpatial,
      getY: m => m.reobsState,
      cap: 'All 23 configurations fall below <b>y = x</b> (r = 0.94): Reobserved State Consistency consistently trails Reobserved Spatial Consistency.',
      prefs: {
        inspatio_world_14b: [12, 4, 'start'],
        gen3c: [12, 15, 'start'],
        recammaster: [-12, 15, 'end'],
        liveworld: [-12, -9, 'end'],
        wan22_fun_a14b_cam: [12, -8, 'start'],
        hailuo_2_3: [-12, -10, 'end'],
        lingbot_world_act: [-12, -10, 'end'],
        hydra: [12, 4, 'start']
      }
    }
  };

  const FLAGSHIP_WIDE = [
    'inspatio_world_14b', 'gen3c', 'recammaster', 'liveworld',
    'wan22_fun_a14b_cam', 'hailuo_2_3', 'lingbot_world_act', 'hydra'
  ];
  const FLAGSHIP_NARROW = [
    'inspatio_world_14b', 'gen3c', 'liveworld', 'lingbot_world_act'
  ];

  let curView = 'support-state';
  let ptNodes = [];
  let svgRef = null;
  let ptsLayerRef = null;
  let crossLayerRef = null;
  let activeOverlayRef = null;
  let plotGeom = null;
  let labeledIds = new Set();

  function drawMarker(g, m, cx, cy) {
    const col = paradigmColor(m.paradigm);
    const hollow = Boolean(m.lowSupport);
    const isTop = m.id === 'inspatio_world_14b';

    if (isTop) {
      sv('circle', {
        cx, cy, r: 10.5,
        fill: 'none', stroke: col, 'stroke-opacity': 0.28, 'stroke-width': 4.5
      }, g);
    }

    if (m.paradigm === 'geometry') {
      const s = 11.4;
      if (hollow) {
        sv('rect', { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 2, fill: 'var(--ink)', stroke: col, 'stroke-width': 2.5 }, g);
        sv('rect', { x: cx - s / 2 - 0.8, y: cy - s / 2 - 0.8, width: s + 1.6, height: s + 1.6, rx: 2.4, fill: 'none', stroke: 'var(--edge)', 'stroke-width': 0.85, 'stroke-opacity': 0.65 }, g);
      } else {
        sv('rect', { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 2, fill: col, 'fill-opacity': 0.94, stroke: 'var(--edge)', 'stroke-width': 1.15 }, g);
      }
    } else if (m.paradigm === 'inferred') {
      const s = 10.2;
      const tf = `rotate(45 ${cx} ${cy})`;
      if (hollow) {
        sv('rect', { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 1.4, transform: tf, fill: 'var(--ink)', stroke: col, 'stroke-width': 2.5 }, g);
        sv('rect', { x: cx - s / 2 - 0.9, y: cy - s / 2 - 0.9, width: s + 1.8, height: s + 1.8, rx: 1.8, transform: tf, fill: 'none', stroke: 'var(--edge)', 'stroke-width': 0.85, 'stroke-opacity': 0.72 }, g);
      } else {
        sv('rect', { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 1.4, transform: tf, fill: col, 'fill-opacity': 0.95, stroke: 'var(--edge)', 'stroke-width': 1.15 }, g);
      }
    } else {
      const r = isTop ? 6.8 : 6.1;
      if (hollow) {
        sv('circle', { cx, cy, r, fill: 'var(--ink)', stroke: col, 'stroke-width': 2.5 }, g);
        sv('circle', { cx, cy, r: r + 1.1, fill: 'none', stroke: 'var(--edge)', 'stroke-width': 0.85, 'stroke-opacity': 0.65 }, g);
      } else {
        sv('circle', { cx, cy, r, fill: col, 'fill-opacity': 0.94, stroke: 'var(--edge)', 'stroke-width': isTop ? 1.35 : 1.15 }, g);
      }
    }
  }

  function markActive(activeId) {
    if (!ptNodes.length) return;
    let activeNode = null;
    ptNodes.forEach(n => {
      const hit = n.dataset.id === activeId;
      n.classList.toggle('hl', hit);
      n.classList.toggle('dim', Boolean(activeId) && !hit);
      if (hit) activeNode = n;
    });

    if (crossLayerRef) crossLayerRef.replaceChildren();
    if (activeOverlayRef) activeOverlayRef.replaceChildren();

    if (activeNode && svgRef && plotGeom) {
      if (ptsLayerRef) ptsLayerRef.appendChild(activeNode);
      const cx = Number(activeNode.dataset.cx);
      const cy = Number(activeNode.dataset.cy);
      const m = modelById(activeId);
      const cfg = VIEWS[curView] || VIEWS['support-state'];

      if (m && crossLayerRef) {
        const col = paradigmColor(m.paradigm);
        const { xL, xR, yT, yB, W } = plotGeom;

        sv('line', {
          x1: xL, x2: cx, y1: cy, y2: cy,
          stroke: col, 'stroke-width': 1.25, 'stroke-dasharray': '3.5 3', 'stroke-opacity': 0.85
        }, crossLayerRef);
        sv('line', {
          x1: cx, x2: cx, y1: cy, y2: yB,
          stroke: col, 'stroke-width': 1.25, 'stroke-dasharray': '3.5 3', 'stroke-opacity': 0.85
        }, crossLayerRef);

        sv('circle', {
          cx, cy, r: 12,
          fill: 'none', stroke: col, 'stroke-width': 2.2, 'stroke-opacity': 0.85
        }, activeOverlayRef);

        const xValTxt = cfg.fmtValX(cfg.getX(m));
        const yValTxt = cfg.fmtValY(cfg.getY(m));
        const clampedX = Math.max(xL + 22, Math.min(xR - 22, cx));
        T(activeOverlayRef, clampedX, yB - 6, xValTxt, 'svg-text', `font-size:13px;font-weight:500;fill:var(--paper);${HALO}`, 'middle');
        T(activeOverlayRef, xL + 6, Math.max(yT + 14, cy - 5), yValTxt, 'svg-text', `font-size:13px;font-weight:500;fill:var(--paper);${HALO}`, 'start');

        if (!labeledIds.has(activeId)) {
          const rightSide = cx < W * 0.62;
          const dx = rightSide ? 14 : -14;
          const an = rightSide ? 'start' : 'end';
          T(
            activeOverlayRef, cx + dx, Math.max(yT + 16, cy - 10),
            m.name + (m.lowSupport ? '\u2020' : ''),
            'svg-text',
            `font-size:13px;font-weight:500;fill:var(--paper);${HALO}`,
            an
          );
        }
      }
    }
  }

  function drawScatter(W) {
    const cfg = VIEWS[curView] || VIEWS['support-state'];
    const narrow = W < 440;
    const H = Math.round(Math.max(304, Math.min(368, W * 0.62)));
    const m = { l: 54, r: narrow ? 14 : 22, t: 18, b: 46 };
    const [x0, x1] = cfg.xDom;
    const [y0, y1] = cfg.yDom;
    const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);

    const svg = svgAt(host, W, H, cfg.aria);
    svgRef = svg;
    plotGeom = { xL: m.l, xR: W - m.r, yT: m.t, yB: H - m.b, W, H };

    gridX(svg, m.t, H - m.b, X, narrow ? cfg.xTicksNarrow : cfg.xTicksWide, cfg.fmtX, 18);
    gridY(svg, m.l, W - m.r, Y, cfg.yTicks, cfg.fmtY, -8);

    const ax = sv('g', { class: 'axis' }, svg);
    sv('path', { d: `M${m.l} ${m.t} V${H - m.b} H${W - m.r}`, fill: 'none' }, ax);
    T(ax, (m.l + W - m.r) / 2, H - 8, cfg.xLabel, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');
    const yTitle = T(ax, 0, 0, cfg.yLabel, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');
    yTitle.setAttribute('transform', `translate(15 ${(m.t + H - m.b) / 2}) rotate(-90)`);

    const guides = [];
    if (curView === 'support-state') {
      const x10 = X(10);
      guides.push(sv('line', {
        x1: x10, x2: x10, y1: m.t, y2: H - m.b,
        stroke: PLUM_INK, 'stroke-width': 1.2, 'stroke-dasharray': '4 3', 'stroke-opacity': 0.72
      }, svg));
      T(svg, x10 + 6, m.t + 14, '10% low-n cutoff', 'svg-text', `font-size:13px;fill:${PLUM_INK};${HALO}`, 'start');

      const xs = D.models.map(mod => mod.support);
      const ys = D.models.map(mod => mod.reobsState);
      const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
      const my = ys.reduce((a, b) => a + b, 0) / ys.length;
      const num = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0);
      const den = xs.reduce((s, x) => s + (x - mx) * (x - mx), 0) || 1;
      const slope = num / den;
      const inter = my - slope * mx;
      const tx0 = 2, tx1 = 76;
      guides.push(sv('line', {
        x1: X(tx0), y1: Y(inter + slope * tx0),
        x2: X(tx1), y2: Y(inter + slope * tx1),
        stroke: 'var(--mute)', 'stroke-width': 1.35, 'stroke-dasharray': '5 4', 'stroke-opacity': 0.58
      }, svg));
      T(svg, W - m.r - 4, m.t + 14, 'r = \u22120.15', 'svg-text', `font-size:13px;font-weight:500;fill:var(--mute);${HALO}`, 'end');
    } else if (curView === 'reobs-pair') {
      const dLo = Math.max(x0, y0);
      const dHi = Math.min(x1, y1);
      guides.push(sv('line', {
        x1: X(dLo), y1: Y(dLo), x2: X(dHi), y2: Y(dHi),
        stroke: 'var(--grey-b)', 'stroke-width': 1.35, 'stroke-dasharray': '5 4'
      }, svg));
      T(svg, X(0.51), Y(0.57), 'y = x (State = Spatial)', 'svg-text', `font-size:13px;fill:var(--mute);${HALO}`, 'start');
    }

    crossLayerRef = sv('g', { style: 'pointer-events:none' }, svg);

    const pts = D.models.map(mod => ({
      m: mod,
      cx: X(cfg.getX(mod)),
      cy: Y(cfg.getY(mod))
    }));

    ptNodes = [];
    const ptsLayer = sv('g', {}, svg);
    ptsLayerRef = ptsLayer;
    pts.forEach(({ m: mod, cx, cy }) => {
      const g = sv('g', {
        class: 'pt',
        tabindex: 0,
        'data-id': mod.id,
        'data-cx': cx.toFixed(1),
        'data-cy': cy.toFixed(1),
        role: 'button',
        'aria-label': `${mod.name}: Support ${mod.support.toFixed(1)}%, Reobs. State ${mod.reobsState.toFixed(3)}`
      }, ptsLayer);

      drawMarker(g, mod, cx, cy);

      const pm = paradigmMeta(mod.paradigm);
      const tipHtml = `<b>${esc(mod.name)}${mod.lowSupport ? '\u2020' : ''}</b>` +
        `<div style="color:var(--mute);font-size:13px;margin:1px 0 4px">${esc(pm.shortLabel)}, ${esc(mod.kn)} returns</div>` +
        `<table>` +
        `<tr><td>Reobs. Support</td><td>${mod.support.toFixed(1)}%</td></tr>` +
        `<tr><td>Cam Align.</td><td>${mod.camAlign.toFixed(3)}</td></tr>` +
        `<tr><td>Vis. State</td><td>${mod.visState.toFixed(3)}</td></tr>` +
        `<tr><td>Reobs. Spatial</td><td>${mod.reobsSpatial.toFixed(3)}</td></tr>` +
        `<tr><td>Reobs. State</td><td>${mod.reobsState.toFixed(3)}</td></tr>` +
        `<tr><td>Overall / Supp.-Wtd.</td><td>${mod.overall.toFixed(3)} / ${mod.suppWtd.toFixed(3)}</td></tr>` +
        `</table>`;

      g.addEventListener('pointermove', e => showTip(e, tipHtml));
      g.addEventListener('pointerenter', () => pick.emit(mod.id));
      g.addEventListener('pointerleave', () => { hideTip(); pick.emit(null); });
      g.addEventListener('click', () => {
        if (pick.pinned === mod.id) pick.emit(null, false);
        else pick.emit(mod.id, true);
      });
      g.addEventListener('focus', () => {
        const r = g.getBoundingClientRect();
        showTip({ clientX: r.right, clientY: r.top }, tipHtml);
        pick.emit(mod.id);
      });
      g.addEventListener('blur', () => { hideTip(); pick.emit(null); });
      g.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          if (pick.pinned === mod.id) pick.emit(null, false);
          else pick.emit(mod.id, true);
        }
      });
      ptNodes.push(g);
    });

    /* Collision-aware direct labels for key anchor models */
    const lblLayer = sv('g', { style: 'pointer-events:none' }, svg);
    const wanted = narrow ? FLAGSHIP_NARROW : FLAGSHIP_WIDE;
    const placed = [];
    labeledIds = new Set();

    const makeBox = (x, y, text, anchor) => {
      const w = text.length * 7.2 + 6;
      const h = 15;
      const x0b = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
      return [x0b, x0b + w, y - h + 3, y + 3];
    };
    const overlaps = (a, b) => !(a[1] + 2 < b[0] || a[0] > b[1] + 2 || a[3] + 2 < b[2] || a[2] > b[3] + 2);
    const inPlot = b => b[0] >= m.l + 2 && b[1] <= W - m.r - 2 && b[2] >= m.t + 16 && b[3] <= H - m.b - 3;

    wanted.forEach(id => {
      const pt = pts.find(p => p.m.id === id);
      if (!pt) return;
      const text = pt.m.name + (pt.m.lowSupport ? '\u2020' : '');
      const pref = cfg.prefs[id] || [12, 4, 'start'];
      const candidates = [
        pref,
        [12, 4, 'start'],
        [-12, 4, 'end'],
        [0, -14, 'middle'],
        [0, 19, 'middle'],
        [12, -10, 'start'],
        [-12, -10, 'end'],
        [12, 16, 'start'],
        [-12, 16, 'end']
      ];

      let chosen = null;
      for (const [dx, dy, an] of candidates) {
        const bx = makeBox(pt.cx + dx, pt.cy + dy, text, an);
        if (!inPlot(bx)) continue;
        if (placed.some(ob => overlaps(bx, ob))) continue;
        const hitsDot = pts.some(other => {
          if (other.m.id === id) return false;
          return other.cx >= bx[0] - 8 && other.cx <= bx[1] + 8 && other.cy >= bx[2] - 8 && other.cy <= bx[3] + 8;
        });
        if (!hitsDot) {
          chosen = { dx, dy, an, bx };
          break;
        }
      }
      if (!chosen && ['inspatio_world_14b', 'gen3c'].includes(id)) {
        for (const [dx, dy, an] of candidates) {
          const bx = makeBox(pt.cx + dx, pt.cy + dy, text, an);
          if (inPlot(bx) && !placed.some(ob => overlaps(bx, ob))) {
            chosen = { dx, dy, an, bx };
            break;
          }
        }
      }
      if (!chosen) return;

      placed.push(chosen.bx);
      labeledIds.add(id);
      const isTop = id === 'inspatio_world_14b';
      T(
        lblLayer,
        pt.cx + chosen.dx,
        pt.cy + chosen.dy,
        text,
        'svg-text',
        `font-size:13px;font-weight:${isTop ? 500 : 500};fill:${isTop ? STEEL_INK : 'var(--paper)'};${HALO}`,
        chosen.an
      );
    });

    activeOverlayRef = sv('g', { style: 'pointer-events:none' }, svg);
    markActive(pick.current || pick.pinned || null);

    return () => {
      guides.forEach(g => drawLine(g, 0, 240));
      pop(ptNodes, 15, 6);
      fadeIn([lblLayer], 35, 0);
    };
  }

  chart(host, W => drawScatter(W));
  pick.on(activeId => markActive(activeId));

  if (tabsEl) {
    $$('button', tabsEl).forEach(btn => {
      btn.addEventListener('click', () => {
        const nextView = btn.dataset.view;
        if (!nextView || !VIEWS[nextView] || nextView === curView) return;
        curView = nextView;
        setTab(tabsEl, btn);
        if (capEl) capEl.innerHTML = VIEWS[curView].cap;
        const W = Math.floor(host.getBoundingClientRect().width);
        if (W >= 60) {
          host.replaceChildren();
          const anim = drawScatter(W);
          if (!RM && anim) anim();
        }
      });
    });
  }
});

/* ============================================================================
 * 4. Finding 1 (#f1Chart) — Anchored to Paper Fig. 4 (camera_interventions_lr.png)
 *    Left: Support Delta (pp, C3) + Visible Delta (C1 Spatial, C5 State)
 *    Right: Pooled Regime Means (Static C4 / L->R C2 / R->L C5 across 8 metrics)
 * ============================================================================ */
run('f1Chart', function f1Chart() {
  const host = $('#f1Chart');
  const f1 = D.findings && D.findings.f1Camera;
  if (!host || !f1) return;

  chart(host, W => {
    const stacked = W < 510;
    const gapX = stacked ? 0 : 16;
    const leftW = stacked ? W : Math.round((W - gapX) * 0.468);
    const rightW = stacked ? W : (W - gapX - leftW);
    const rightX0 = stacked ? 0 : (leftW + gapX);

    const panelH = 336;
    const H = stacked ? (panelH * 2 + 28) : panelH;
    const svg = svgAt(host, W, H, 'Finding 1: Camera direction reversal shifts by event condition and pooled regime means across all eight metrics');

    const vBarsAnim = [];
    const hBarsAnim = [];
    const whiskAnim = [];
    const labelsAnim = [];

    /* ---- LEFT COLUMN: Support Delta (top, C3) + Visible Delta (bottom, C1 & C5) ---- */
    drawLegend(svg, 0, 15, [
      { shape: 'rect', fill: 'var(--c3)', label: 'Support' },
      { shape: 'rect', fill: 'var(--c1)', label: 'Spatial' },
      { shape: 'rect', fill: 'var(--c5)', label: 'State' }
    ]);

    const lm = { l: 60, r: 4, t: 30, b: 42 };
    const topY0 = lm.t;
    const topH = 104;
    const splitGap = 20;
    const botY0 = topY0 + topH + splitGap;
    const botH = panelH - lm.b - botY0;

    const events = f1.directionByEvent;
    const plotW = Math.max(120, leftW - lm.l - lm.r);
    const gw = plotW / events.length;
    const cxEv = i => lm.l + i * gw + gw / 2;

    /* Top subplot: Support Delta (pp) in canonical C3 cream + dark edge */
    const ySup = v => topY0 + topH - (v / 78) * topH;
    gridY(svg, lm.l, leftW - lm.r, ySup, [0, 25, 50], v => String(v), -6);
    sv('path', { d: `M${lm.l} ${topY0} V${topY0 + topH} H${leftW - lm.r}`, stroke: 'var(--edge)', fill: 'none' }, svg);
    const yTitleSup = T(svg, 0, 0, 'Support \u0394 (pp)', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');
    yTitleSup.setAttribute('transform', `translate(11 ${topY0 + topH / 2}) rotate(-90)`);

    const bwSup = Math.min(26, gw * 0.48);
    events.forEach((ev, i) => {
      const cx = cxEv(i);
      const x = cx - bwSup / 2;
      const yTop = ySup(ev.supportPp);
      const yBase = ySup(0);
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      vBarsAnim.push(sv('rect', {
        x, y: yTop, width: bwSup, height: Math.max(2, yBase - yTop), rx: 1.8,
        fill: 'var(--c3)', stroke: 'var(--edge)', 'stroke-width': 1.05
      }, g));
      const yLo = ySup(ev.supportCi[0]);
      const yHi = ySup(ev.supportCi[1]);
      whiskAnim.push(sv('path', {
        d: `M${cx} ${yLo} V${yHi} M${cx - 3.5} ${yLo} h7 M${cx - 3.5} ${yHi} h7`,
        stroke: 'var(--edge)', 'stroke-width': 1.15, fill: 'none'
      }, g));
      labelsAnim.push(T(
        g, cx, Math.max(topY0 + 10, yHi - 4),
        '+' + ev.supportPp.toFixed(1),
        'svg-text', `font-size:13px;font-weight:500;fill:var(--paper);${HALO}`, 'middle'
      ));
      g.addEventListener('pointermove', e => showTip(e, `<b>${esc(ev.event)} event (R\u2192L minus L\u2192R)</b><table><tr><td>Support \u0394</td><td>${fmtSignedPp(ev.supportPp, 1)} pp</td></tr><tr><td>95% CI</td><td>[${ev.supportCi[0].toFixed(1)}, ${ev.supportCi[1].toFixed(1)}] pp</td></tr><tr><td>Matched pairs</td><td>${ev.n}</td></tr></table>`));
      g.addEventListener('pointerleave', hideTip);
    });

    /* Bottom subplot: Visible Spatial (C1) & Visible State (C5) diverging bars */
    const yVisMin = -0.076, yVisMax = 0.072;
    const yVis = v => botY0 + botH - ((v - yVisMin) / (yVisMax - yVisMin)) * botH;
    gridY(svg, lm.l, leftW - lm.r, yVis, [-0.04, 0, 0.04], v => fmtTick(v, 2), -6);
    sv('line', { x1: lm.l, x2: leftW - lm.r, y1: yVis(0), y2: yVis(0), stroke: 'var(--edge)', 'stroke-width': 1 }, svg);
    sv('path', { d: `M${lm.l} ${botY0} V${botY0 + botH} H${leftW - lm.r}`, stroke: 'var(--edge)', fill: 'none' }, svg);
    const yTitleVis = T(svg, 0, 0, 'Visible \u0394', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');
    yTitleVis.setAttribute('transform', `translate(11 ${botY0 + botH / 2}) rotate(-90)`);

    const bwVis = Math.min(18, gw * 0.30);
    events.forEach((ev, i) => {
      const cx = cxEv(i);
      T(svg, cx, botY0 + botH + 18, ev.event, 'svg-text', 'font-size:13px;fill:var(--paper)', 'middle');

      [
        { key: 'Visible Spatial', val: ev.visSpatial, ci: ev.visSpatialCi, col: 'var(--c1)', off: -bwVis - 1.5 },
        { key: 'Visible State', val: ev.visState, ci: ev.visStateCi, col: 'var(--c5)', off: 1.5 }
      ].forEach(s => {
        const bx = cx + s.off;
        const y0 = yVis(0);
        const yv = yVis(s.val);
        const top = Math.min(y0, yv);
        const hBar = Math.max(2, Math.abs(yv - y0));
        const g = sv('g', { style: 'cursor:pointer' }, svg);
        vBarsAnim.push(sv('rect', {
          x: bx, y: top, width: bwVis, height: hBar, rx: 1.4,
          fill: s.col, stroke: 'var(--edge)', 'stroke-width': 0.9
        }, g));
        const mx = bx + bwVis / 2;
        const yLo = yVis(s.ci[0]);
        const yHi = yVis(s.ci[1]);
        whiskAnim.push(sv('path', {
          d: `M${mx} ${yLo} V${yHi} M${mx - 3} ${yLo} h6 M${mx - 3} ${yHi} h6`,
          stroke: 'var(--edge)', 'stroke-width': 1.05, fill: 'none'
        }, g));
        g.addEventListener('pointermove', e => showTip(e, `<b>${esc(ev.event)} event: ${esc(s.key)}</b><table><tr><td>R\u2192L minus L\u2192R</td><td>${fmtSigned(s.val, 3)}</td></tr><tr><td>95% CI</td><td>[${fmtSigned(s.ci[0], 3)}, ${fmtSigned(s.ci[1], 3)}]</td></tr><tr><td>Matched pairs</td><td>${ev.n}</td></tr></table>`));
        g.addEventListener('pointerleave', hideTip);
      });

      if (ev.event === 'State') {
        labelsAnim.push(T(svg, cx, yVis(ev.visStateCi[0]) + 13, fmtSigned(ev.visState, 3), 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK};${HALO}`, 'middle'));
      } else if (ev.event === 'Full') {
        labelsAnim.push(T(svg, cx, yVis(ev.visStateCi[1]) - 4, fmtSigned(ev.visSpatial, 3), 'svg-text', `font-size:13px;font-weight:500;fill:${STEEL_INK};${HALO}`, 'middle'));
      }
    });
    T(svg, lm.l + plotW / 2, panelH - 5, 'Event condition', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');

    /* ---- RIGHT COLUMN: Pooled Regime Means (Stacked: Static C4 / L->R C2 / R->L C5) ---- */
    const rYOff = stacked ? (panelH + 28) : 0;
    drawLegend(svg, rightX0 + (stacked ? 0 : 8), rYOff + 15, [
      { shape: 'rect', fill: 'var(--c4)', label: 'Static' },
      { shape: 'rect', fill: 'var(--c2)', label: 'L\u2192R' },
      { shape: 'rect', fill: 'var(--c5)', label: 'R\u2192L' }
    ]);

    const rm = { l: stacked ? 112 : 104, r: 6, t: rYOff + 30, b: 42 };
    const rPlotL = rightX0 + rm.l;
    const rPlotR = rightX0 + rightW - rm.r;
    const rPlotW = Math.max(110, rPlotR - rPlotL);
    const rBotY = rYOff + panelH - rm.b;

    const regimeRows = f1.regimeMeans || [];
    const xMaxR = 2.65;
    const Xr = v => rPlotL + (v / xMaxR) * rPlotW;

    gridX(svg, rm.t, rBotY, Xr, [0, 1, 2], v => String(v), 18);
    sv('path', { d: `M${rPlotL} ${rm.t} V${rBotY} H${rPlotR}`, stroke: 'var(--edge)', fill: 'none' }, svg);

    const rowH = (rBotY - rm.t) / Math.max(1, regimeRows.length);
    const barH = Math.min(20, rowH * 0.64);

    regimeRows.forEach((row, idx) => {
      const cy = rm.t + idx * rowH + rowH / 2;
      const isSup = row.metric === 'Reobs. Support';
      T(svg, rPlotL - 7, cy + 4.5, row.metric, 'svg-text', `font-size:13px;font-weight:${isSup ? 500 : 400};fill:var(--paper)`, 'end');

      const segs = [
        { key: 'Static', val: row.static, n: row.nStatic, col: 'var(--c4)', sparse: row.sparseStatic },
        { key: 'Yaw L\u2192R', val: row.yawLr, n: row.nYawLr, col: 'var(--c2)', sparse: false },
        { key: 'Yaw R\u2192L', val: row.yawRl, n: row.nYawRl, col: 'var(--c5)', sparse: false }
      ];

      let acc = 0;
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      segs.forEach(s => {
        const x0s = Xr(acc);
        const x1s = Xr(acc + s.val);
        const wSeg = Math.max(0.8, x1s - x0s);
        hBarsAnim.push(sv('rect', {
          x: x0s, y: cy - barH / 2, width: wSeg, height: barH,
          fill: s.col, stroke: 'var(--edge)', 'stroke-width': 0.9
        }, g));
        if (s.sparse && wSeg >= 16) {
          labelsAnim.push(T(g, x0s + wSeg / 2, cy + 4.5, '\u2020', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle'));
        }
        acc += s.val;
      });

      if (isSup) {
        labelsAnim.push(T(
          g, Xr(acc) + 7, cy + 4.5,
          '0.1 / 12.9 / 40.2%',
          'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK};${HALO}`, 'start'
        ));
      }

      const fmtCell = (v, isSupport, sp) => (isSupport ? (v * 100).toFixed(1) + '%' : v.toFixed(3)) + (sp ? '\u2020' : '');
      g.addEventListener('pointermove', e => showTip(e, `<b>${esc(row.metric)} by camera regime</b><table>` +
        `<tr><td>Static (n=${row.nStatic})</td><td>${fmtCell(row.static, isSup, row.sparseStatic)}</td></tr>` +
        `<tr><td>Yaw L\u2192R (n=${row.nYawLr})</td><td>${fmtCell(row.yawLr, isSup, false)}</td></tr>` +
        `<tr><td>Yaw R\u2192L (n=${row.nYawRl})</td><td>${fmtCell(row.yawRl, isSup, false)}</td></tr>` +
        `</table>`));
      g.addEventListener('pointerleave', hideTip);
    });

    T(svg, rPlotL + rPlotW / 2, rYOff + panelH - 5, 'Mean by regime', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');

    return () => {
      grow(vBarsAnim, 'bottom', 10, 6);
      grow(hBarsAnim, 'left', 12, 4);
      fadeIn(whiskAnim, 30, 4);
      fadeIn(labelsAnim, 30, 4);
    };
  });
});

/* ============================================================================
 * 5. Finding 2 (#f2Chart) — Anchored to Paper Fig. 5 (event_reobserved_lr.png)
 *    Top: Box-and-Mean (white diamond) plots for Reobserved Spatial & State
 *    Bottom: Universal 23/23 Visible State-on-Spatial coupling & yaw amplification
 * ============================================================================ */
run('f2Chart', function f2Chart() {
  const host = $('#f2Chart');
  const f2 = D.findings && D.findings.f2Coupling;
  if (!host || !f2 || !f2.reobsBoxplots) return;

  const COND_COLOR = {
    c3: 'var(--c3)',
    c2: 'var(--c2)',
    c4: 'var(--c4)',
    c5: 'var(--c5)'
  };

  chart(host, W => {
    const boxStacked = W < 470;
    const boxH = 198;
    const topZoneH = boxStacked ? (boxH * 2 + 24) : boxH;
    const stripH = 138;
    const H = topZoneH + 16 + stripH;
    const svg = svgAt(host, W, H, 'Finding 2: Reobserved Spatial and State box-and-mean distributions across 2 by 2 events and universal visible coupling');

    const boxesAnim = [];
    const diamondsAnim = [];
    const barsAnim = [];

    /* ---- TOP ZONE: Side-by-Side Box-and-Mean (diamond) Plots ---- */
    const panels = [
      { key: 'spatial', label: 'Reobserved Spatial', levels: f2.reobsBoxplots.spatial.levels },
      { key: 'state', label: 'Reobserved State', levels: f2.reobsBoxplots.state.levels }
    ];

    const gapB = boxStacked ? 0 : 18;
    const subW = boxStacked ? W : Math.round((W - gapB) / 2);
    const yMin = 0.37, yMax = 0.95;

    panels.forEach((pan, pi) => {
      const ox = boxStacked ? 0 : pi * (subW + gapB);
      const oy = boxStacked ? pi * (boxH + 24) : 0;
      const showYLabels = boxStacked || pi === 0;
      const ml = showYLabels ? 44 : 18;
      const mr = 8, mt = 24, mb = 28;
      const xL = ox + ml;
      const xR = ox + subW - mr;
      const yT = oy + mt;
      const yB = oy + boxH - mb;
      const Y = v => yB - ((v - yMin) / (yMax - yMin)) * (yB - yT);

      T(svg, (xL + xR) / 2, oy + 15, pan.label, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');

      const grid = sv('g', { class: 'grid' }, svg);
      const ax = sv('g', { class: 'axis' }, svg);
      [0.45, 0.60, 0.75, 0.90].forEach(tv => {
        const yy = Y(tv);
        sv('line', { x1: xL, x2: xR, y1: yy, y2: yy }, grid);
        if (showYLabels) {
          T(ax, xL - 6, yy + 4.5, tv.toFixed(2), 'svg-text', 'font-size:13px;fill:var(--mute)', 'end');
        }
      });
      sv('path', { d: `M${xL} ${yT} V${yB} H${xR}`, stroke: 'var(--edge)', fill: 'none' }, ax);

      const cw = (xR - xL) / pan.levels.length;
      const bw = Math.min(28, cw * 0.50);

      pan.levels.forEach((lv, li) => {
        const cx = xL + li * cw + cw / 2;
        const fillCol = COND_COLOR[lv.colorKey] || 'var(--c3)';
        const isStateOnly = lv.event === 'State';

        T(
          svg, cx, yB + 18, lv.event, 'svg-text',
          `font-size:13px;font-weight:${isStateOnly ? 500 : 400};fill:${isStateOnly ? PLUM_INK : 'var(--paper)'}`,
          'middle'
        );

        const g = sv('g', { style: 'cursor:pointer' }, svg);
        const yWLo = Y(lv.whiskerLo);
        const yWHi = Y(lv.whiskerHi);
        const yQ1 = Y(lv.q1);
        const yQ3 = Y(lv.q3);
        const yMed = Y(lv.median);
        const yMean = Y(lv.mean);

        /* Whisker stem & end caps */
        sv('path', {
          d: `M${cx} ${yWHi} V${yQ3} M${cx} ${yQ1} V${yWLo} M${cx - bw * 0.34} ${yWHi} H${cx + bw * 0.34} M${cx - bw * 0.34} ${yWLo} H${cx + bw * 0.34}`,
          stroke: 'var(--edge)', 'stroke-width': 1.2, fill: 'none'
        }, g);

        /* IQR box */
        boxesAnim.push(sv('rect', {
          x: cx - bw / 2, y: yQ3, width: bw, height: Math.max(2, yQ1 - yQ3), rx: 1.5,
          fill: fillCol, stroke: 'var(--edge)', 'stroke-width': 1.2
        }, g));

        /* Thick median line */
        sv('line', {
          x1: cx - bw / 2, x2: cx + bw / 2, y1: yMed, y2: yMed,
          stroke: 'var(--paper)', 'stroke-width': 2.2
        }, g);

        /* White mean diamond (plain polygon without transform so WAAPI pop() stays centered) */
        const dr = 5.2;
        diamondsAnim.push(sv('polygon', {
          points: `${cx},${yMean - dr} ${cx + dr},${yMean} ${cx},${yMean + dr} ${cx - dr},${yMean}`,
          fill: 'var(--surface)', stroke: 'var(--edge)', 'stroke-width': 1.5
        }, g));

        g.addEventListener('pointermove', e => showTip(e, `<b>${esc(pan.label)}: ${esc(lv.event)}</b><table>` +
          `<tr><td>Per-model mean (\u25C7)</td><td>${lv.mean.toFixed(3)}</td></tr>` +
          `<tr><td>Median</td><td>${lv.median.toFixed(3)}</td></tr>` +
          `<tr><td>IQR [Q1, Q3]</td><td>[${lv.q1.toFixed(3)}, ${lv.q3.toFixed(3)}]</td></tr>` +
          `<tr><td>Models / returns</td><td>${lv.models} / ${lv.returns}</td></tr>` +
          `</table>`));
        g.addEventListener('pointerleave', hideTip);
      });
    });

    /* ---- BOTTOM COMPACT STRIP: Universal 23/23 Visible Coupling & Motion Amplification ---- */
    const sy0 = topZoneH + 12;
    sv('line', { x1: 0, x2: W, y1: sy0, y2: sy0, stroke: 'var(--rule)', 'stroke-dasharray': '3.5 3.5' }, svg);
    T(svg, 0, sy0 + 18, 'Paired 2\u00D72 effect on Visible Spatial (2,400 units)', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'start');

    const vEf = f2.visibleEffects;
    const bL = 106;
    const bR = W - 102;
    const xMinB = -0.18, xMaxB = 0.04;
    const Xb = v => bL + ((v - xMinB) / (xMaxB - xMinB)) * Math.max(90, bR - bL);
    const xZ = Xb(0);

    sv('line', { x1: xZ, x2: xZ, y1: sy0 + 28, y2: sy0 + 82, stroke: 'var(--edge)', 'stroke-width': 1.15, 'stroke-dasharray': '3 2.5' }, svg);

    [
      {
        label: '+ State change',
        val: vEf.stateOnSpatial,
        ci: vEf.stateOnSpatialCi,
        col: 'var(--c5)',
        tag: `${fmtSigned(vEf.stateOnSpatial, 3)} (23/23)`,
        bold: true,
        cy: sy0 + 42,
        note: 'Negative in all 23 configurations and 23 of 25 scene families.'
      },
      {
        label: '+ Relocation',
        val: vEf.relocationOnSpatial,
        ci: vEf.relocationOnSpatialCi,
        col: 'var(--c2)',
        tag: fmtSigned(vEf.relocationOnSpatial, 3),
        bold: false,
        cy: sy0 + 68,
        note: 'Relocation alone changes it by only −0.006.'
      }
    ].forEach(r => {
      const xv = Xb(r.val);
      const bx = Math.min(xv, xZ);
      const bw = Math.max(2, Math.abs(xZ - xv));
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      T(g, bL - 8, r.cy + 4.5, r.label, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'end');
      barsAnim.push(sv('rect', {
        x: bx, y: r.cy - 7, width: bw, height: 14, rx: 2,
        fill: r.col, stroke: 'var(--edge)', 'stroke-width': 0.9
      }, g));
      const xLo = Xb(r.ci[0]);
      const xHi = Xb(r.ci[1]);
      sv('path', {
        d: `M${xLo} ${r.cy} H${xHi} M${xLo} ${r.cy - 3.5} v7 M${xHi} ${r.cy - 3.5} v7`,
        stroke: 'var(--edge)', 'stroke-width': 1.1, fill: 'none'
      }, g);
      T(
        g, bR + 8, r.cy + 4.5, r.tag, 'svg-text',
        `font-size:13px;font-weight:${r.bold ? 500 : 400};fill:${r.bold ? PLUM_INK : 'var(--mute)'}`,
        'start'
      );
      g.addEventListener('pointermove', e => showTip(e, `<b>${esc(r.label)} on Visible Spatial</b><table><tr><td>Paired \u0394</td><td>${fmtSigned(r.val, 3)}</td></tr><tr><td>95% CI</td><td>[${fmtSigned(r.ci[0], 3)}, ${fmtSigned(r.ci[1], 3)}]</td></tr></table><div style="margin-top:3px;color:var(--mute);font-size:13px">${esc(r.note)}</div>`));
      g.addEventListener('pointerleave', hideTip);
    });

    /* Camera-motion amplification 3-pill strip */
    const amp = f2.cameraAmplification;
    const py = sy0 + 98;
    const pillGap = 6;
    const pillW = Math.floor((W - pillGap * 2) / 3);
    sv('line', { x1: 0, x2: W, y1: py, y2: py, stroke: 'var(--rule2)', 'stroke-width': 1 }, svg);
    sv('line', { x1: 0, x2: W, y1: py + 32, y2: py + 32, stroke: 'var(--rule2)', 'stroke-width': 1 }, svg);
    amp.forEach((p, idx) => {
      const px = idx * (pillW + pillGap);
      const isMax = idx === amp.length - 1;
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      sv('rect', { x: px, y: py, width: pillW, height: 32, fill: 'transparent' }, g);
      if (idx > 0) sv('line', { x1: px - pillGap / 2, x2: px - pillGap / 2, y1: py + 7, y2: py + 25, stroke: 'var(--rule)', 'stroke-width': 1 }, g);
      const shortProg = p.program.replace('Yaw ', '');
      T(
        g, px + pillW / 2, py + 20.5,
        `${shortProg}: ${fmtSigned(p.deltaSpatial, 3)}`,
        'svg-text',
        `font-size:13px;font-weight:${isMax ? 500 : 500};fill:${isMax ? PLUM_INK : 'var(--paper)'}`,
        'middle'
      );
      g.addEventListener('pointermove', e => showTip(e, `<b>${esc(p.program)} camera amplification</b><table><tr><td>State \u0394 on Vis. Spatial</td><td>${fmtSigned(p.deltaSpatial, 3)}</td></tr><tr><td>State \u0394 on Vis. State</td><td>${fmtSigned(p.deltaState, 3)}</td></tr><tr><td>Matched units</td><td>${p.units} (11 local systems)</td></tr></table>`));
      g.addEventListener('pointerleave', hideTip);
    });

    return () => {
      grow(boxesAnim, 'bottom', 10, 6);
      pop(diamondsAnim, 25, 6);
      grow(barsAnim, 'left', 20, 8);
    };
  });
});

/* ============================================================================
 * 6. Finding 3 (#f3Chart) — Anchored to Paper Table 4 Spatial-vs-State Gap
 *    7-row paired dumbbell with right-aligned --plum-ink drop pills (-0.152..-0.061)
 * ============================================================================ */
run('f3Chart', function f3Chart() {
  const host = $('#f3Chart');
  const f3 = D.findings && D.findings.f3Gap;
  if (!host || !f3 || !f3.table4) return;

  chart(host, W => {
    const narrow = W < 500;
    const rows = f3.table4;
    const rowH = narrow ? 56 : 39;
    const m = {
      l: narrow ? 14 : 150,
      r: narrow ? 68 : 74,
      t: 42,
      b: 40
    };
    const H = m.t + rows.length * rowH + m.b;
    const svg = svgAt(host, W, H, 'Finding 3: Reobserved State Consistency under Spatial relocation versus in-place State events across seven high-access configurations');

    const xMin = narrow ? 0.29 : 0.33;
    const xMax = narrow ? 0.81 : 0.79;
    const X = v => m.l + ((v - xMin) / (xMax - xMin)) * (W - m.l - m.r);
    const yBot = H - m.b;

    drawLegend(svg, 0, 15, narrow
      ? [
          { shape: 'circle', fill: 'var(--c1)', label: 'Spatial' },
          { shape: 'circle', fill: 'var(--c5)', label: 'In-place State' }
        ]
      : [
          { shape: 'circle', fill: 'var(--c1)', label: 'Spatial event' },
          { shape: 'circle', fill: 'var(--c5)', label: 'In-place State event' }
        ]);
    T(svg, W - 4, 15, 'State lag', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'end');

    gridX(svg, m.t - 8, yBot, X, narrow ? [0.40, 0.55, 0.70] : [0.40, 0.50, 0.60, 0.70], v => v.toFixed(2), 18);
    sv('line', { x1: m.l, x2: W - m.r, y1: yBot, y2: yBot, stroke: 'var(--edge)', 'stroke-width': 1 }, svg);
    T(svg, (m.l + W - m.r) / 2, H - 5, 'Reobserved State Consistency \u2192', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--text)', 'middle');

    const connectors = [];
    const dots = [];
    const labels = [];

    rows.forEach((row, i) => {
      const yRowTop = m.t + i * rowH;
      const cy = narrow ? (yRowTop + 35) : (yRowTop + rowH / 2);
      const xState = X(row.stateEvent);
      const xSpat = X(row.spatialEvent);
      const mod = modelById(row.id);
      const pm = paradigmMeta(row.paradigm);

      const g = sv('g', { style: 'cursor:pointer' }, svg);

      const hitBg = sv('rect', {
        x: 0, y: yRowTop + 1, width: W, height: rowH - 2, rx: 6,
        fill: 'color-mix(in srgb, var(--c1) 12%, transparent)', opacity: 0
      }, g);

      sv('line', { x1: m.l, x2: W - m.r, y1: cy, y2: cy, stroke: 'var(--rule2)', 'stroke-width': 1 }, g);

      if (narrow) {
        sv('circle', { cx: 6, cy: yRowTop + 13, r: 4.2, fill: paradigmColor(row.paradigm), stroke: 'var(--edge)', 'stroke-width': 0.9 }, g);
        T(g, 15, yRowTop + 17, row.name, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'start');
      } else {
        sv('circle', { cx: 6, cy, r: 4.3, fill: paradigmColor(row.paradigm), stroke: 'var(--edge)', 'stroke-width': 0.9 }, g);
        T(g, 15, cy + 4.5, row.name, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'start');
      }

      connectors.push(sv('rect', {
        x: Math.min(xState, xSpat),
        y: cy - 3.5,
        width: Math.max(2, Math.abs(xSpat - xState)),
        height: 7,
        rx: 3.5,
        fill: 'var(--c4)',
        'fill-opacity': 0.72,
        stroke: PLUM_INK,
        'stroke-width': 0.85
      }, g));

      dots.push(sv('circle', { cx: xState, cy, r: 6.0, fill: 'var(--c5)', stroke: 'var(--edge)', 'stroke-width': 1.2 }, g));
      dots.push(sv('circle', { cx: xSpat, cy, r: 6.0, fill: 'var(--c1)', stroke: 'var(--edge)', 'stroke-width': 1.2 }, g));

      labels.push(T(g, xState - 9, cy + 4.5, row.stateEvent.toFixed(3), 'svg-text', `font-size:13px;fill:${PLUM_INK};${HALO}`, 'end'));
      labels.push(T(g, xSpat + 9, cy + 4.5, row.spatialEvent.toFixed(3), 'svg-text', `font-size:13px;fill:${STEEL_INK};${HALO}`, 'start'));

      /* Right-aligned --plum-ink drop pill (-0.152 .. -0.061) */
      labels.push(T(g, W - 4, cy + 4.5, MINUS + row.gap.toFixed(3), 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'end'));

      const tipHtml = `<b>${esc(row.name)}</b>` +
        `<div style="color:var(--mute);font-size:13px;margin:1px 0 4px">${esc(pm.label)}</div>` +
        `<table>` +
        `<tr><td>Spatial relocation</td><td>${row.spatialEvent.toFixed(3)}</td></tr>` +
        `<tr><td>In-place State event</td><td>${row.stateEvent.toFixed(3)}</td></tr>` +
        `<tr><td>State drop (State \u2212 Spatial)</td><td>${MINUS}${row.gap.toFixed(3)}</td></tr>` +
        (mod ? `<tr><td>Reobs. Support</td><td>${mod.support.toFixed(1)}% (${esc(mod.kn)})</td></tr>` : '') +
        `</table>`;

      g.addEventListener('pointerenter', () => { hitBg.setAttribute('opacity', '1'); });
      g.addEventListener('pointermove', e => showTip(e, tipHtml));
      g.addEventListener('pointerleave', () => { hitBg.setAttribute('opacity', '0'); hideTip(); });
    });

    return () => {
      grow(connectors, 'left', 10, 8);
      pop(dots, 20, 6);
      fadeIn(labels, 35, 4);
    };
  });
});

/* ============================================================================
 * 7. Finding 4 (#f4Chart) — Anchored to Paper Fig. 7 (series_diagnostics_A_scale.png)
 *    Top: Exact 7-metric diverging grouped bars (Wan 2.1 C4 vs Wan 2.2 C1)
 *    Bottom: Matched-task 95% CIs (n=53 vs n=51) & Wan 2.1->2.2 release jump
 * ============================================================================ */
run('f4Chart', function f4Chart() {
  const host = $('#f4Chart');
  const f4 = D.findings && D.findings.f4Upgrades;
  if (!host || !f4) return;

  const SHORT_LINES = {
    'Cam Prec.': ['Cam', 'Prec.'],
    'Integ.': ['Visual', 'Integ.'],
    'Vis. Spatial': ['Vis.', 'Spatial'],
    'Vis. State': ['Vis.', 'State'],
    'Reobs. Spatial': ['Reobs.', 'Spatial'],
    'Reobs. State': ['Reobs.', 'State'],
    'Reobs. Support': ['Reobs.', 'Support']
  };

  const COMPACT_LINES = {
    'Cam Prec.': ['Cam.', 'Prec.'],
    'Integ.': ['Vis.', 'Integ.'],
    'Vis. Spatial': ['Vis.', 'Spat.'],
    'Vis. State': ['Vis.', 'State'],
    'Reobs. Spatial': ['Re.', 'Spat.'],
    'Reobs. State': ['Re.', 'State'],
    'Reobs. Support': ['Re.', 'Supp.']
  };

  chart(host, W => {
    const narrowX = W < 470;
    const botStacked = W < 500;
    const topH = 242;
    const botH = botStacked ? 216 : 126;
    const H = topH + 14 + botH;
    const svg = svgAt(host, W, H, 'Finding 4: Seven-metric Wan-Fun within-release scaling deltas, matched-task 95 percent confidence intervals, and cross-release jump');

    const barsAnim = [];
    const dotsAnim = [];
    const whiskAnim = [];
    const labelsAnim = [];

    /* ---- TOP ZONE: 7-Metric Diverging Grouped Bar Chart (Paper Fig. 7A) ---- */
    drawLegend(svg, 0, 15, [
      { shape: 'rect', fill: 'var(--c4)', label: 'Wan 2.1 (1.3B\u219214B)' },
      { shape: 'rect', fill: 'var(--c1)', label: 'Wan 2.2 (5B\u2192A14B)' }
    ]);

    const tm = { l: narrowX ? 44 : 46, r: 6, t: 30, b: 46 };
    const tBot = topH - tm.b;
    const tPlotW = Math.max(180, W - tm.l - tm.r);
    const yMin = -0.074, yMax = 0.074;
    const Y = v => tBot - ((v - yMin) / (yMax - yMin)) * (tBot - tm.t);
    const yZero = Y(0);

    const rows7 = f4.scaleBars7 || [];
    const gw = tPlotW / Math.max(1, rows7.length);

    /* Soft blush highlight zone behind Reobs. Spatial & Reobs. State (indices 4 & 5) */
    if (rows7.length >= 6) {
      sv('rect', {
        x: tm.l + gw * 4 + 2,
        y: tm.t,
        width: gw * 2 - 4,
        height: tBot - tm.t,
        rx: 5,
        fill: 'color-mix(in srgb, var(--c4) 24%, transparent)'
      }, svg);
      if (narrowX) {
        T(svg, tm.l + gw * 5, tm.t + 26, 'Endpoints', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
        T(svg, tm.l + gw * 5, tm.t + 43, 'drop', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
      } else {
        T(svg, tm.l + gw * 5, tm.t + 22, 'Endpoints drop', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
      }
    }

    gridY(svg, tm.l, W - tm.r, Y, [-0.05, 0.00, 0.05], v => fmtTick(v, 2), -6);
    sv('line', { x1: tm.l, x2: W - tm.r, y1: yZero, y2: yZero, stroke: 'var(--edge)', 'stroke-width': 1.15 }, svg);
    sv('path', { d: `M${tm.l} ${tm.t} V${tBot} H${W - tm.r}`, stroke: 'var(--edge)', fill: 'none' }, svg);

    const bw = Math.min(22, Math.max(9, (gw - 10) / 2));

    rows7.forEach((r, idx) => {
      const cx = tm.l + idx * gw + gw / 2;
      const lns = (narrowX ? COMPACT_LINES[r.metric] : SHORT_LINES[r.metric]) || [r.metric, ''];
      const isReobsDrop = idx === 4 || idx === 5;

      T(svg, cx, tBot + 17, lns[0], 'svg-text', `font-size:13px;font-weight:${isReobsDrop ? 500 : 400};fill:${isReobsDrop ? PLUM_INK : 'var(--paper)'}`, 'middle');
      if (lns[1]) {
        T(svg, cx, tBot + 34, lns[1], 'svg-text', `font-size:13px;font-weight:${isReobsDrop ? 500 : 400};fill:${isReobsDrop ? PLUM_INK : 'var(--paper)'}`, 'middle');
      }

      [
        { label: 'Wan-Fun 2.1 (1.3B\u219214B)', val: r.wan21, pp: r.wan21Pp, col: 'var(--c4)', off: -bw - 1 },
        { label: 'Wan-Fun 2.2 (5B\u2192A14B)', val: r.wan22, pp: r.wan22Pp, col: 'var(--c1)', off: 1 }
      ].forEach(s => {
        const bx = cx + s.off;
        const yv = Y(s.val);
        const top = Math.min(yZero, yv);
        const hBar = Math.max(1.8, Math.abs(yZero - yv));
        const g = sv('g', { style: 'cursor:pointer' }, svg);
        barsAnim.push(sv('rect', {
          x: bx, y: top, width: bw, height: hBar, rx: 1.5,
          fill: s.col, stroke: 'var(--edge)', 'stroke-width': 0.9
        }, g));
        const valStr = s.pp != null ? `${fmtSignedPp(s.pp, 1)} pp` : fmtSigned(s.val, 3);
        g.addEventListener('pointermove', e => showTip(e, `<b>${esc(s.label)}</b><table><tr><td>Metric</td><td>${esc(r.metric)}</td></tr><tr><td>Scale shift (\u0394)</td><td>${valStr}</td></tr></table>`));
        g.addEventListener('pointerleave', hideTip);
      });

      if (idx === 4) {
        labelsAnim.push(T(svg, cx, Y(r.wan21) + 14, fmtSigned(r.wan21, 3), 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK};${HALO}`, 'middle'));
      } else if (idx === 6) {
        const supX = narrowX ? (W - 3) : cx;
        const supAnchor = narrowX ? 'end' : 'middle';
        labelsAnim.push(T(svg, supX, Y(r.wan22) - 5, '+5.6 pp', 'svg-text', `font-size:13px;font-weight:500;fill:${STEEL_INK};${HALO}`, supAnchor));
      }
    });

    /* ---- BOTTOM BAND: Matched-Task 95% CIs (left) + Wan 2.1->2.2 Release Jump (right) ---- */
    const by0 = topH + 10;
    sv('line', { x1: 0, x2: W, y1: by0, y2: by0, stroke: 'var(--rule)', 'stroke-dasharray': '3.5 3.5' }, svg);

    const colGap = botStacked ? 0 : 22;
    const leftBW = botStacked ? W : Math.round((W - colGap) * 0.54);
    const rightBW = botStacked ? W : (W - colGap - leftBW);
    const rightBX = botStacked ? 0 : (leftBW + colGap);
    const rightBY = botStacked ? (by0 + 112) : by0;

    /* Bottom-Left: Matched-task reobserved 95% CIs (n=53 vs n=51) */
    const [w21, w22] = f4.withinRelease;
    T(svg, 0, by0 + 18, 'Matched-task reobserved 95% CI', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'start');
    const mlL = 94, mrL = 56;
    const Xm = v => mlL + ((v - (-0.085)) / (0.040 - (-0.085))) * Math.max(70, leftBW - mlL - mrL);
    const xm0 = Xm(0);
    sv('line', { x1: xm0, x2: xm0, y1: by0 + 26, y2: by0 + 106, stroke: 'var(--edge)', 'stroke-width': 1.1, 'stroke-dasharray': '3 2.5' }, svg);

    const ciRows = [
      { label: '2.1 Spatial', val: w21.matched.reobsSpatial, ci: w21.matched.reobsSpatialCi, col: 'var(--c5)', txt: PLUM_INK, n: w21.matchedTasks, note: w21.matched.note },
      { label: '2.1 State', val: w21.matched.reobsState, ci: w21.matched.reobsStateCi, col: 'var(--c5)', txt: PLUM_INK, n: w21.matchedTasks, note: w21.matched.note },
      { label: '2.2 Spatial', val: w22.matched.reobsSpatial, ci: w22.matched.reobsSpatialCi, col: 'var(--c1)', txt: STEEL_INK, n: w22.matchedTasks, note: w22.matched.note },
      { label: '2.2 State', val: w22.matched.reobsState, ci: w22.matched.reobsStateCi, col: 'var(--c1)', txt: STEEL_INK, n: w22.matchedTasks, note: w22.matched.note }
    ];

    ciRows.forEach((cr, idx) => {
      const cy = by0 + 36 + idx * 19.5;
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      T(g, mlL - 7, cy + 4.5, cr.label, 'svg-text', 'font-size:13px;fill:var(--paper)', 'end');
      const xLo = Xm(cr.ci[0]);
      const xHi = Xm(cr.ci[1]);
      const xv = Xm(cr.val);
      whiskAnim.push(sv('path', {
        d: `M${xLo} ${cy} H${xHi} M${xLo} ${cy - 3.5} v7 M${xHi} ${cy - 3.5} v7`,
        stroke: cr.col, 'stroke-width': 1.8, fill: 'none'
      }, g));
      dotsAnim.push(sv('circle', { cx: xv, cy, r: 4.5, fill: cr.col, stroke: 'var(--edge)', 'stroke-width': 1.05 }, g));
      T(g, leftBW - 2, cy + 4.5, fmtSigned(cr.val, 3), 'svg-text', `font-size:13px;font-weight:${idx < 2 ? 500 : 400};fill:${cr.txt}`, 'end');
      g.addEventListener('pointermove', e => showTip(e, `<b>${esc(cr.label)} (n=${cr.n} matched tasks)</b><table><tr><td>Matched \u0394</td><td>${fmtSigned(cr.val, 3)}</td></tr><tr><td>95% CI</td><td>[${fmtSigned(cr.ci[0], 3)}, ${fmtSigned(cr.ci[1], 3)}]</td></tr></table><div style="margin-top:3px;color:var(--mute);font-size:13px">${esc(cr.note)}</div>`));
      g.addEventListener('pointerleave', hideTip);
    });

    /* Bottom-Right: Cross-release Wan 2.1 -> 2.2 Visible vs Reobserved jump */
    T(svg, rightBX, rightBY + 18, 'Wan 2.1 \u2192 2.2 release jump', 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'start');
    const [smT, lgT] = f4.crossRelease.pairs;
    const jumpRows = [
      { label: 'Vis. State', v: lgT.visState, sub: '+.095 / +.095', col: 'var(--c1)', txt: STEEL_INK, raw: [smT.visState, lgT.visState] },
      { label: 'Vis. Spatial', v: smT.visSpatial, sub: '+.080 / +.077', col: 'var(--c1)', txt: STEEL_INK, raw: [smT.visSpatial, lgT.visSpatial] },
      { label: 'Reobs. Spatial', v: lgT.reobsSpatial, sub: '.000 / +.039', col: 'var(--c5)', txt: PLUM_INK, raw: [smT.reobsSpatial, lgT.reobsSpatial] },
      { label: 'Reobs. State', v: lgT.reobsState, sub: '+.007 / +.028', col: 'var(--c5)', txt: PLUM_INK, raw: [smT.reobsState, lgT.reobsState] }
    ];
    const jL = rightBX + 88;
    const jR = rightBX + rightBW - 84;
    const Xj = v => jL + (v / 0.105) * Math.max(50, jR - jL);

    jumpRows.forEach((jr, idx) => {
      const cy = rightBY + 36 + idx * 19.5;
      const bwJ = Math.max(3, Xj(jr.v) - jL);
      const g = sv('g', { style: 'cursor:pointer' }, svg);
      T(g, jL - 7, cy + 4.5, jr.label, 'svg-text', 'font-size:13px;fill:var(--paper)', 'end');
      barsAnim.push(sv('rect', {
        x: jL, y: cy - 5.5, width: bwJ, height: 11, rx: 2,
        fill: jr.col, stroke: 'var(--edge)', 'stroke-width': 0.85
      }, g));
      T(g, rightBX + rightBW - 2, cy + 4.5, jr.sub, 'svg-text', `font-size:13px;font-weight:500;fill:${jr.txt}`, 'end');
      g.addEventListener('pointermove', e => showTip(e, `<b>Wan 2.1 \u2192 2.2: ${esc(jr.label)}</b><table><tr><td>Small (1.3B\u21925B)</td><td>${fmtSigned(jr.raw[0], 3)}</td></tr><tr><td>Large (14B\u2192A14B)</td><td>${fmtSigned(jr.raw[1], 3)}</td></tr></table>`));
      g.addEventListener('pointerleave', hideTip);
    });

    return () => {
      grow(barsAnim, 'bottom', 10, 5);
      fadeIn(whiskAnim, 25, 4);
      pop(dotsAnim, 20, 5);
      fadeIn(labelsAnim, 30, 4);
    };
  });
});

/* ============================================================================
 * 8. Design Prescriptions Mini-Schematics (#rx1Svg & #rx2Svg in #prescriptions)
 *    1:1 container-width SVG viewBoxes guaranteeing >=13.0px true screen pixels
 * ============================================================================ */
run('rxSchematics', function rxSchematics() {
  const host1 = $('#rx1Svg');
  const host2 = $('#rx2Svg');

  /* Helper: typographic math formula with >=13px <tspan> subscripts and zero raw LaTeX */
  function mathText(parent, x, y, parts, fill) {
    const MATH = "font-family:'STIX Two Text','Cambria Math','Times New Roman',serif";
    const el = sv('text', {
      x, y, 'text-anchor': 'middle', class: 'svg-text',
      style: `${MATH};font-size:17px;font-weight:400;fill:${fill || 'var(--paper)'}`
    }, parent);
    let shifted = false;
    parts.forEach(p => {
      if (p.sub != null) {
        /* subscript: ~70% size, lowered; letters italic, digits and operators upright */
        const ts = sv('tspan', { dy: shifted ? 0 : 4, style: 'font-size:13px' }, el);
        String(p.sub).split(/([a-z])/).filter(Boolean).forEach(ch => {
          const c = sv('tspan', /[a-z]/.test(ch) ? { style: 'font-style:italic' } : {}, ts);
          c.textContent = ch;
        });
        shifted = true;
      } else {
        const attrs = p.i != null ? { style: 'font-style:italic' } : (/[A-Za-z]{2,}/.test(p.t) ? { style: 'font-family:var(--body);font-size:14px' } : {});
        if (shifted) attrs.dy = -4;
        const ts = sv('tspan', attrs, el);
        ts.textContent = p.i != null ? p.i : p.t;
        shifted = false;
      }
    });
    return el;
  }

  /* Prescription 1: Separate Scene Context (Where) from Evolving State Core (What) */
  if (host1) {
    chart(host1, W => {
      const compact = W < 420;
      const H = 142;
      const svg = svgAt(host1, W, H, 'Architecture prescription: separate scene context from a view-independent evolving state core queried without camera leakage');

      const leftW = Math.round(W * (compact ? 0.45 : 0.44));
      const rightW = Math.round(W * (compact ? 0.39 : 0.37));
      const rightX = W - rightW - 2;
      const midX = (2 + leftW + rightX) / 2;

      /* Top-Left: Scene Context (Where) */
      sv('rect', {
        x: 2, y: 6, width: leftW, height: 48, rx: 9,
        fill: 'color-mix(in srgb, var(--c2) 24%, var(--surface))',
        stroke: 'var(--c1)', 'stroke-width': 1.25
      }, svg);
      T(svg, 2 + leftW / 2, 25, compact ? 'Scene Context' : 'Scene Context (Where)', 'svg-text', `font-size:13px;font-weight:500;fill:${STEEL_INK}`, 'middle');
      T(svg, 2 + leftW / 2, 43, compact ? '3D cache / video' : '3D cache / source video', 'svg-text', 'font-size:13px;fill:var(--mute)', 'middle');

      /* Bottom-Left: Shared Evolving State Core (What) */
      sv('rect', {
        x: 2, y: 64, width: leftW, height: 58, rx: 9,
        fill: 'color-mix(in srgb, var(--c4) 36%, var(--surface))',
        stroke: PLUM_INK, 'stroke-width': 1.6
      }, svg);
      T(svg, 2 + leftW / 2, 84, compact ? 'Evolving State' : 'Evolving State (What)', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
      mathText(svg, 2 + leftW / 2, 106, [
        { i: 'z' }, { sub: 't+1' }, { t: ' = ' }, { i: 'T' }, { t: '(' }, { i: 'z' }, { sub: 't' }, { t: ', ' }, { i: 'e' }, { sub: 't' }, { t: ')' }
      ]);

      /* Right: View Renderer o_t = R(z_t, c_t) */
      sv('rect', {
        x: rightX, y: 12, width: rightW, height: 64, rx: 10,
        fill: 'var(--surface)', stroke: STEEL_INK, 'stroke-width': 1.5
      }, svg);
      T(svg, rightX + rightW / 2, 35, 'View Renderer', 'svg-text', `font-size:14px;font-weight:500;fill:${STEEL_INK}`, 'middle');
      mathText(svg, rightX + rightW / 2, 57, [
        { i: 'o' }, { sub: 't' }, { t: ' = ' }, { i: 'R' }, { t: '(' }, { i: 'z' }, { sub: 't' }, { t: ', ' }, { i: 'c' }, { sub: 't' }, { t: ')' }
      ]);

      /* Bottom-Right: Camera Query pill spanning full rightW so text never touches border */
      const camY = 92;
      sv('rect', {
        x: rightX, y: camY, width: rightW, height: 30, rx: 15,
        fill: 'var(--panel)', stroke: 'var(--edge)', 'stroke-width': 1.15
      }, svg);
      mathText(svg, rightX + rightW / 2, camY + 19, [
        { t: compact ? 'Camera ' : 'Camera query ' }, { i: 'c' }, { sub: 't' }
      ]);

      /* Forward read arrows into View Renderer */
      sv('path', {
        d: `M ${2 + leftW + 3} 30 L ${rightX - 5} 33`,
        fill: 'none', stroke: STEEL_INK, 'stroke-width': 1.6, 'stroke-linecap': 'round'
      }, svg);
      sv('polygon', { points: `${rightX - 3},33 ${rightX - 10},29 ${rightX - 10},37`, fill: STEEL_INK }, svg);

      sv('path', {
        d: `M ${2 + leftW + 3} 86 C ${midX} 86, ${midX} 55, ${rightX - 5} 55`,
        fill: 'none', stroke: PLUM_INK, 'stroke-width': 1.8, 'stroke-linecap': 'round'
      }, svg);
      sv('polygon', { points: `${rightX - 3},55 ${rightX - 10},51 ${rightX - 10},59`, fill: PLUM_INK }, svg);

      /* Camera query up into Renderer */
      const cxR = rightX + rightW / 2;
      sv('line', { x1: cxR, y1: camY - 1, x2: cxR, y2: 79, stroke: 'var(--edge)', 'stroke-width': 1.6 }, svg);
      sv('polygon', { points: `${cxR},76 ${cxR - 4},83 ${cxR + 4},83`, fill: 'var(--edge)' }, svg);

      /* Blocked dashed camera-leak path (c_t -x-> State Core) */
      const leakY = 107;
      sv('line', {
        x1: rightX - 2, y1: leakY, x2: 2 + leftW + 4, y2: leakY,
        stroke: PLUM_INK, 'stroke-width': 1.3, 'stroke-dasharray': '3.5 3', 'stroke-opacity': 0.78
      }, svg);
      sv('circle', { cx: midX, cy: leakY, r: 7.5, fill: 'var(--ink)', stroke: PLUM_INK, 'stroke-width': 1.4 }, svg);
      sv('path', {
        d: `M${midX - 3.2} ${leakY - 3.2} L${midX + 3.2} ${leakY + 3.2} M${midX + 3.2} ${leakY - 3.2} L${midX - 3.2} ${leakY + 3.2}`,
        stroke: PLUM_INK, 'stroke-width': 1.6, 'stroke-linecap': 'round'
      }, svg);
      T(svg, midX, 136, 'no leak', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
    });
  }

  /* Prescription 2: Long-to-Short Intervention-Consistent Curriculum */
  if (host2) {
    chart(host2, W => {
      const compact = W < 420;
      const H = 136;
      const svg = svgAt(host2, W, H, 'Training prescription: multi-view, long-trajectory, and hidden-rollout supervision compiled via a long-to-short curriculum into intervention-consistent outcomes');

      const col1W = Math.round(W * (compact ? 0.305 : 0.31));
      const col2W = Math.round(W * (compact ? 0.31 : 0.27));
      const col3W = Math.round(W * (compact ? 0.305 : 0.32));
      const gap = (W - col1W - col2W - col3W - 4) / 2;
      const x1 = 2;
      const x2 = x1 + col1W + gap;
      const x3 = x2 + col2W + gap;

      const sources = compact
        ? ['Multi-view', 'Long paths', 'Hidden state']
        : ['Multi-view sync', 'Long trajectories', 'Hidden rollouts'];
      const targets = compact
        ? ['Invariance', 'Selectivity', 'Endpoints']
        : ['Camera invariance', 'Selective updates', 'Endpoint accuracy'];

      sources.forEach((lbl, idx) => {
        const y = 8 + idx * 42;
        sv('rect', {
          x: x1, y, width: col1W, height: 34, rx: 7,
          fill: 'color-mix(in srgb, var(--c2) 26%, var(--surface))',
          stroke: 'var(--rule)', 'stroke-width': 1.1
        }, svg);
        T(svg, x1 + col1W / 2, y + 21.5, lbl, 'svg-text', 'font-size:13px;font-weight:500;fill:var(--paper)', 'middle');
      });

      /* Center curriculum hub */
      sv('rect', {
        x: x2, y: 24, width: col2W, height: 86, rx: 10,
        fill: 'color-mix(in srgb, var(--c4) 38%, var(--surface))',
        stroke: PLUM_INK, 'stroke-width': 1.5, 'stroke-dasharray': '5.5 4'
      }, svg);
      T(svg, x2 + col2W / 2, 59, compact ? 'Long\u2192Short' : 'Long-to-Short', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');
      T(svg, x2 + col2W / 2, 80, 'Curriculum', 'svg-text', `font-size:13px;font-weight:500;fill:${PLUM_INK}`, 'middle');

      targets.forEach((lbl, idx) => {
        const y = 8 + idx * 42;
        const isEnd = idx === 2;
        sv('rect', {
          x: x3, y, width: col3W, height: 34, rx: 7,
          fill: isEnd ? 'color-mix(in srgb, var(--c4) 32%, var(--surface))' : 'var(--surface)',
          stroke: isEnd ? PLUM_INK : STEEL_INK,
          'stroke-width': isEnd ? 1.45 : 1.15
        }, svg);
        T(svg, x3 + col3W / 2, y + 21.5, lbl, 'svg-text', `font-size:13px;font-weight:${isEnd ? 500 : 500};fill:${isEnd ? PLUM_INK : STEEL_INK}`, 'middle');
      });

      const hl = compact ? 6.2 : 8.5;
      const hh = compact ? 6.2 : 7.2;
      drawBlockArrow(svg, x1 + col1W + 1.5, 67, x2 - 1.5, 67, { active: true, shaftHalf: 2.8, headHalf: hh, headLen: hl });
      drawBlockArrow(svg, x2 + col2W + 1.5, 67, x3 - 1.5, 67, { active: true, shaftHalf: 2.8, headHalf: hh, headLen: hl });
    });
  }
});

})();
