/* WRBench project page runtime (AAAI-27 Camera-Ready Edition, Carbon v5):
 * - window.WRB micro-runtime (chart, pick bus, openInlineVideo, tooltip, toast, theme sync)
 * - Adaptive sticky navigation & Light/Dark theme persistence (#nav, #themeBtn)
 * - Hero Interactive Cat Triad probe (#heroTriad)
 * - Section 02 Compact 3-Tab Protocol Verification Drawer (#protoDrawer, #dimDefs, #gateFlip, #table1Host, #table2Host)
 * - Section 03 Flagship 23-Model Diagnostic Leaderboard (#leaderKeys, #tableFilters, #mainTable, #methodProf)
 * - Section 04 Flagship 6-Suite Multi-Model Video Arena (#theater: Grid, Focus, Wipe, 6-Frame Strip)
 * - Section 05 Flagship 4-Column Empirical Findings Selector (#wbTabs, #wbPanes, #discussionList)
 * - Section 06 Open-Source Toolkit Pipeline, Release Grid & Clipboard Actions (#toolkitPipe, #resourceList)
 */
(() => {
'use strict';

const D = window.WRBENCH_DATA;
if (!D) {
  console.error('[WRBench] window.WRBENCH_DATA is missing.');
  return;
}

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const RM = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const NS = 'http://www.w3.org/2000/svg';

const sv = (tag, attrs = {}, parent) => {
  const n = document.createElementNS(NS, tag);
  if (attrs) {
    for (const k in attrs) {
      if (attrs[k] != null && attrs[k] !== false) n.setAttribute(k, String(attrs[k]));
    }
  }
  if (parent) parent.appendChild(n);
  return n;
};

const h = (tag, attrs, ...children) => {
  const n = document.createElement(tag);
  if (typeof attrs === 'string') {
    if (attrs) n.className = attrs;
  } else if (attrs && typeof attrs === 'object') {
    for (const k in attrs) {
      const v = attrs[k];
      if (v == null || v === false) continue;
      if (k === 'class' || k === 'className') n.className = v;
      else if (k === 'html') n.innerHTML = v;
      else if (k === 'text') n.textContent = v;
      else if (k === 'style') {
        if (typeof v === 'string') n.setAttribute('style', v);
        else Object.assign(n.style, v);
      } else if (k === 'dataset') {
        Object.assign(n.dataset, v);
      } else if (k.startsWith('on') && typeof v === 'function') {
        n.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (k in n && typeof n[k] === 'boolean') {
        n[k] = Boolean(v);
      } else {
        n.setAttribute(k, v === true ? '' : String(v));
      }
    }
  }
  const flat = children.flat(Infinity);
  if (typeof attrs === 'string' && flat.length === 1 && typeof flat[0] === 'string' && /<[a-z!/]/i.test(flat[0])) {
    n.innerHTML = flat[0];
  } else {
    flat.forEach(c => {
      if (c == null || c === false) return;
      n.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    });
  }
  return n;
};

const esc = s => String(s).replace(/[&<>"']/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
}[c]));

const run = (name, fn) => {
  try {
    fn();
  } catch (e) {
    console.error('[WRBench:' + name + ']', e);
  }
};

const cssVar = name => {
  const key = name.startsWith('--') ? name : '--' + name;
  return getComputedStyle(document.documentElement).getPropertyValue(key).trim();
};

const paradigmMeta = id => D.paradigms.find(p => p.id === id) || D.paradigms[0];
const paradigmColor = id => 'var(--' + (paradigmMeta(id).colorKey || 'c1') + ')';
const modelById = id => D.models.find(m => m.id === id) || null;
const pad = (n, w = 2) => String(n).padStart(w, '0');
const fmtScore = (v, d = 3) => (v == null || Number.isNaN(v)) ? '\u2014' : Number(v).toFixed(d);
const fmtPct = (v, d = 1) => (v == null || Number.isNaN(v)) ? '\u2014' : Number(v).toFixed(d) + '%';
const fmtClipMetrics = m => {
  if (!m) return '';
  if (typeof m === 'string') return m;
  if (Array.isArray(m)) return m.map(x => `${x.label} ${x.val}`).join(', ');
  return String(m);
};

document.documentElement.classList.add('js');

/* ---------- IntersectionObserver helpers: watch, once, onReveal ---------- */
const watch = (el, cb, threshold = 0.2, rootMargin = '0px') => {
  if (!el) return null;
  const io = new IntersectionObserver(
    entries => entries.forEach(e => cb(e.isIntersecting, e)),
    { threshold, rootMargin }
  );
  io.observe(el);
  return io;
};

const once = (el, fn, margin) => {
  if (!el) return;
  const opts = typeof margin === 'number'
    ? { threshold: margin }
    : (typeof margin === 'string'
      ? { rootMargin: margin, threshold: 0.01 }
      : { threshold: 0.2 });
  const io = new IntersectionObserver(entries => {
    for (const e of entries) {
      if (e.isIntersecting) {
        io.disconnect();
        run('once', fn);
        break;
      }
    }
  }, opts);
  io.observe(el);
};

const revealCbs = new WeakMap();
const observedReveal = new WeakSet();
const revealIO = new IntersectionObserver(entries => {
  entries.forEach(e => {
    if (!e.isIntersecting) return;
    const el = e.target;
    revealIO.unobserve(el);
    el.classList.add('in');
    (revealCbs.get(el) || []).forEach(cb => run('reveal', cb));
    revealCbs.delete(el);
  });
}, { rootMargin: '0px 0px -8% 0px' });

function observeReveal(el) {
  if (!el || observedReveal.has(el)) return;
  observedReveal.add(el);
  if (RM) {
    el.classList.add('in');
    return;
  }
  revealIO.observe(el);
}

function onReveal(el, fn) {
  if (!el) return;
  if (RM || el.classList.contains('in')) {
    el.classList.add('in');
    run('reveal', fn);
    return;
  }
  if (!revealCbs.has(el)) revealCbs.set(el, []);
  revealCbs.get(el).push(fn);
  observeReveal(el);
}

$$('.fig').forEach(observeReveal);
$$('main section:not(.hero) h2').forEach(hd => {
  hd.classList.add('rv');
  observeReveal(hd);
});

/* ---------- Theme subscriber registry ---------- */
const themeSubs = new Set();
function onTheme(fn) {
  themeSubs.add(fn);
  return () => themeSubs.delete(fn);
}

/* ---------- Responsive SVG chart engine (ResizeObserver + reveal + theme sync) ---------- */
function chart(host, drawFn) {
  if (!host) return;
  const fig = host.closest('.fig') || host;
  let w0 = 0;
  let intro = null;
  let revealed = RM || fig.classList.contains('in');
  let played = false;

  const play = () => {
    if (played || !revealed || !intro) return;
    played = true;
    if (!RM) run('chartIntro', intro);
  };

  const render = (force = false) => {
    const W = Math.floor(host.getBoundingClientRect().width);
    if (W < 60) return;
    if (!force && W === w0) return;
    w0 = W;
    host.replaceChildren();
    intro = drawFn(W) || null;
    if (played) intro = null;
    play();
  };

  new ResizeObserver(() => requestAnimationFrame(() => render(false))).observe(host);
  onTheme(() => requestAnimationFrame(() => render(true)));
  window.addEventListener('wrbench:tab', () => requestAnimationFrame(() => render(false)));
  onReveal(fig, () => {
    revealed = true;
    render(false);
    play();
  });
}

/* ---------- Tabs helper ---------- */
function setTab(group, btn) {
  if (!group) return;
  $$('button', group).forEach(b => {
    const on = b === btn;
    b.classList.toggle('on', on);
    if (b.getAttribute('role') === 'tab') b.setAttribute('aria-selected', String(on));
    else b.setAttribute('aria-pressed', String(on));
  });
}

/* ---------- Zero-flash video reveal & reusable inline video overlay ---------- */
const READY_EVENTS = ['loadeddata', 'canplay', 'playing', 'seeked', 'timeupdate'];
function showWhenReady(v) {
  if (!v) return;
  const on = () => {
    v.classList.add('live');
    READY_EVENTS.forEach(ev => v.removeEventListener(ev, on));
  };
  if (v.readyState >= 2) on();
  else READY_EVENTS.forEach(ev => v.addEventListener(ev, on));
}

function openInlineVideo(container, src, poster, onEnd) {
  if (!container || !src) return null;
  hideTip();
  const prev = $('.schem-vid', container);
  if (prev) prev.remove();

  const wrap = h('div', { class: 'schem-vid on', style: 'inset:0' });
  const bar = h('div', { class: 'schem-vid-bar' });
  const titleEl = h('span', { text: 'Benchmark preview' });
  const closeBtn = h('button', {
    type: 'button',
    class: 'schem-vid-close',
    text: 'Close \u00D7',
    'aria-label': 'Close video preview'
  });
  bar.append(titleEl, closeBtn);

  const vid = h('video', {
    muted: true,
    playsInline: true,
    preload: 'auto'
  });
  if (poster) vid.poster = poster;
  vid.src = src;

  const prog = h('i', { class: 'schem-prog' });
  wrap.append(bar, vid, prog);
  container.appendChild(wrap);

  let raf = 0;
  let closed = false;

  const close = () => {
    if (closed) return;
    closed = true;
    cancelAnimationFrame(raf);
    vid.pause();
    wrap.classList.remove('on');
    wrap.remove();
    window.removeEventListener('keydown', onKey);
    if (typeof onEnd === 'function') onEnd();
  };

  const onKey = e => {
    if (e.key === 'Escape') close();
  };
  window.addEventListener('keydown', onKey);

  closeBtn.addEventListener('click', e => {
    e.stopPropagation();
    close();
  });
  wrap.addEventListener('click', e => {
    if (e.target === vid) close();
  });

  const tick = () => {
    if (closed) return;
    if (Number.isFinite(vid.duration) && vid.duration > 0) {
      prog.style.width = (Math.min(1, (vid.currentTime || 0) / vid.duration) * 100).toFixed(1) + '%';
    }
    if (!vid.paused) raf = requestAnimationFrame(tick);
  };

  vid.addEventListener('play', () => {
    cancelAnimationFrame(raf);
    tick();
  });
  vid.addEventListener('pause', () => cancelAnimationFrame(raf));
  vid.addEventListener('ended', close);

  vid.load();
  showWhenReady(vid);
  vid.play().catch(() => {});

  return { video: vid, close };
}

/* ---------- Floating tooltip (#tip) ---------- */
const tipEl = $('#tip');
function showTip(a, b) {
  if (!tipEl) return;
  let e, html;
  if (typeof a === 'string') {
    html = a;
    e = b;
  } else {
    e = a;
    html = b;
  }
  if (!html || !e) return;
  tipEl.innerHTML = html;
  tipEl.classList.add('on');
  const r = tipEl.getBoundingClientRect();
  const cx = typeof e.clientX === 'number' ? e.clientX : window.innerWidth / 2;
  const cy = typeof e.clientY === 'number' ? e.clientY : window.innerHeight / 2;
  let x = cx + 16;
  let y = cy + 16;
  if (x + r.width > window.innerWidth - 12) x = cx - r.width - 16;
  if (y + r.height > window.innerHeight - 12) y = cy - r.height - 16;
  tipEl.style.left = Math.max(8, x) + 'px';
  tipEl.style.top = Math.max(8, y) + 'px';
}
function hideTip() {
  if (tipEl) tipEl.classList.remove('on');
}
window.addEventListener('scroll', hideTip, { passive: true });

/* ---------- Toast feedback (#toast) ---------- */
const toastEl = $('#toast');
let toastTimer = 0;
function toast(msg) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('on'), 1900);
}

/* ---------- Cross-widget pick event bus (#leaderKeys <-> #pareto <-> #methodProf <-> #mainTable) ---------- */
const pickSubs = new Set();
const pick = {
  current: null,
  pinned: null,
  on(fn) {
    pickSubs.add(fn);
    return () => pickSubs.delete(fn);
  },
  emit(modelId, pinned) {
    if (pinned === true) {
      pick.pinned = modelId || null;
      pick.current = pick.pinned;
    } else if (pinned === false) {
      if (!modelId) {
        pick.pinned = null;
        pick.current = null;
      } else {
        pick.current = modelId;
      }
    } else {
      pick.current = modelId || pick.pinned || null;
    }
    const active = pick.current || pick.pinned || null;
    pickSubs.forEach(fn => run('pick', () => fn(active, pick.pinned, pick.current)));
  }
};

/* ---------- Export window.WRB micro-runtime immediately for figs.js ---------- */
window.WRB = {
  D,
  $,
  $$,
  sv,
  h,
  esc,
  RM,
  run,
  watch,
  once,
  onReveal,
  chart,
  setTab,
  showWhenReady,
  openInlineVideo,
  showTip,
  hideTip,
  toast,
  pick,
  onTheme,
  cssVar,
  paradigmMeta,
  paradigmColor,
  modelById,
  fmtScore,
  fmtPct
};

/* ============================================================================
 * 1. Adaptive Sticky Navigation & Theme (#nav, #navProg, #navLinks, #navInd, #themeBtn)
 * ============================================================================ */
run('navAndTheme', function navAndTheme() {
  const root = document.documentElement;
  const navEl = $('#nav');
  const progEl = $('#navProg');
  const navLinks = $('#navLinks');
  const navInd = $('#navInd');
  const themeBtn = $('#themeBtn');
  const themeIcon = $('#themeIcon');
  const themeLabel = $('#themeLabel');

  function applyTheme(th, notify) {
    const next = th === 'dark' ? 'dark' : 'light';
    root.dataset.theme = next;
    if (themeLabel) themeLabel.textContent = next === 'light' ? 'Dark' : 'Light';
    if (themeIcon) themeIcon.innerHTML = `<use href="#${next === 'light' ? 'i-moon' : 'i-sun'}"/>`;
    if (themeBtn) themeBtn.setAttribute('aria-pressed', String(next === 'dark'));
    try { localStorage.setItem('wrbench-theme', next); } catch (e) {}
    if (notify) themeSubs.forEach(fn => run('onTheme', () => fn(next)));
  }

  let initial = 'light';
  try {
    if (localStorage.getItem('wrbench-theme') === 'dark') initial = 'dark';
  } catch (e) {}
  applyTheme(initial, false);

  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      applyTheme(root.dataset.theme === 'dark' ? 'light' : 'dark', true);
    });
  }

  const links = navLinks ? $$('a[href^="#"]', navLinks) : [];
  let activeId = null;

  function mark(id) {
    activeId = id;
    let hit = null;
    links.forEach(a => {
      const on = a.getAttribute('href') === '#' + id;
      a.classList.toggle('on', on);
      if (on) hit = a;
    });
    if (!navInd) return;
    if (!hit) {
      navInd.style.opacity = '0';
      return;
    }
    navInd.style.opacity = '1';
    navInd.style.width = hit.offsetWidth + 'px';
    navInd.style.transform = `translateX(${hit.offsetLeft}px)`;
  }

  function syncScroll() {
    const y = window.scrollY || window.pageYOffset || 0;
    if (navEl) navEl.classList.toggle('scrolled', y > 20);
    if (y < 140) mark('top');
    if (progEl) {
      const max = Math.max(1, root.scrollHeight - window.innerHeight);
      progEl.style.width = (Math.min(1, Math.max(0, y / max)) * 100).toFixed(2) + '%';
    }
  }

  window.addEventListener('scroll', syncScroll, { passive: true });
  window.addEventListener('resize', () => {
    syncScroll();
    if (activeId) mark(activeId);
  });
  syncScroll();

  const secIO = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) mark(e.target.id);
    });
  }, { rootMargin: '-38% 0px -54% 0px' });
  $$('main > section[id]').forEach(s => secIO.observe(s));

  links.forEach(a => {
    a.addEventListener('click', () => {
      const id = a.getAttribute('href').slice(1);
      if (id) mark(id);
    });
  });
});

/* ============================================================================
 * 2. Hero Interactive Cat Triad Stage (#heroTriad) — Strict Paper Palette
 * ============================================================================ */
const OUTCOME_KEY = {
  expected: 'ok',
  dragging: 'drag',
  'reobs-fail': 'reobs'
};
const OUTCOME_META = {
  ok: {
    shortTitle: 'Expected endpoint',
    sub: 'Continues out of view',
    badgeLabel: 'Expected endpoint',
    dot: 'var(--c1)',
    capTag: 'Expected'
  },
  drag: {
    shortTitle: 'Visible dragging',
    sub: 'Camera pulls target along',
    badgeLabel: 'Failure 1: visible dragging',
    dot: 'var(--steel-ink)',
    capTag: 'Failure 1'
  },
  reobs: {
    shortTitle: 'Re-observation failure',
    sub: 'Target fails to reach bed',
    badgeLabel: 'Failure 2: wrong endpoint',
    dot: 'var(--plum-ink)',
    capTag: 'Failure 2'
  }
};

run('heroTriad', function heroTriad() {
  const fig = $('#heroTriad');
  if (!fig || !D.catTriad || !D.catTriad.length) return;

  const items = D.catTriad.map(item => ({
    ...item,
    outcome: OUTCOME_KEY[item.id] || 'ok',
    ui: OUTCOME_META[OUTCOME_KEY[item.id] || 'ok']
  }));

  fig.innerHTML = `
    <div class="demo-frame">
      <img class="hero-poster" src="${esc(items[0].poster)}" alt="${esc(items[0].title)}">
      <video class="hero-vid" muted playsinline loop preload="metadata" aria-label="Bedroom cat-jump camera intervention probe"></video>
      <span class="triad-badge" id="heroBadge"><i style="background:${items[0].ui.dot}"></i><span>${esc(items[0].ui.badgeLabel)}</span></span>
      <span class="triad-stage-pill" id="heroStagePill">01 Observe</span>
    </div>
    <div class="triad-modes" id="heroModes" role="group" aria-label="Interventional outcome">
      ${items.map((it, i) => `<button type="button" class="${i === 0 ? 'on' : ''}" data-idx="${i}" data-outcome="${it.outcome}" aria-pressed="${i === 0}">${esc(it.ui.shortTitle)}<span>${esc(it.ui.sub)}</span></button>`).join('')}
    </div>
    <div class="hero-flow">
      <div class="film-steps" id="heroSteps" role="group" aria-label="Intervention phases"></div>
      <button type="button" class="ibtn" id="heroPlayBtn" aria-label="Pause video"></button>
    </div>
    <figcaption class="film-cap"><span id="heroCapTag">${esc(items[0].ui.capTag)}</span><span id="heroCapText">${esc(items[0].summary)}</span></figcaption>
  `;

  const posterImg = $('.hero-poster', fig);
  const video = $('.hero-vid', fig);
  const badgeEl = $('#heroBadge', fig);
  const stagePill = $('#heroStagePill', fig);
  const modesEl = $('#heroModes', fig);
  const stepsEl = $('#heroSteps', fig);
  const playBtn = $('#heroPlayBtn', fig);
  const capTag = $('#heroCapTag', fig);
  const capText = $('#heroCapText', fig);

  let idx = 0;
  let userPaused = RM;
  let raf = 0;
  let segs = [];

  const PHASE_SHORT = ['Observe', 'Camera away', 'Re-observe'];

  function syncPlayBtn() {
    if (!playBtn) return;
    playBtn.innerHTML = video.paused
      ? '<svg viewBox="0 0 10 10"><path d="M2.6 1.2v7.6L9 5z" fill="currentColor"/></svg>'
      : '<svg viewBox="0 0 10 10"><path d="M2.2 1.4h2v7.2h-2zM5.8 1.4h2v7.2h-2z" fill="currentColor"/></svg>';
    playBtn.setAttribute('aria-label', video.paused ? 'Play probe clip' : 'Pause probe clip');
  }

  function buildSteps(item) {
    stepsEl.replaceChildren();
    segs = item.phases.map((ph, pi) => {
      const span = Math.max(0.1, ph.end - ph.start);
      const lbl = PHASE_SHORT[pi] || ph.label;
      const btn = h('button', {
        type: 'button',
        class: 'fs' + (pi === 0 ? ' on' : ''),
        style: `flex:${span.toFixed(2)} 1 0`,
        'aria-label': `Phase ${pi + 1}: ${lbl}`
      });
      btn.innerHTML = `<i><u></u></i><span class="fs-lbl"><b>${pad(pi + 1)}</b>${esc(lbl)}</span>`;
      btn.addEventListener('click', () => {
        const dur = (Number.isFinite(video.duration) && video.duration > 0) ? video.duration : item.duration;
        userPaused = false;
        try { video.currentTime = ph.start * dur + 0.02; } catch (e) {}
        video.play().catch(() => {});
        update();
      });
      stepsEl.appendChild(btn);
      return { btn, fill: $('u', btn), start: ph.start, end: ph.end, label: lbl };
    });
  }

  function update() {
    const item = items[idx];
    const dur = (Number.isFinite(video.duration) && video.duration > 0) ? video.duration : item.duration;
    const frac = Math.max(0, Math.min(1, (video.currentTime || 0) / Math.max(0.1, dur)));
    let activePi = 0;
    segs.forEach((g, pi) => {
      if (frac >= g.start) activePi = pi;
      const p = Math.max(0, Math.min(1, (frac - g.start) / Math.max(0.01, g.end - g.start)));
      g.fill.style.width = (p * 100).toFixed(1) + '%';
      g.btn.classList.toggle('on', frac >= g.start && (pi === segs.length - 1 || frac < g.end));
      g.btn.classList.toggle('done', frac >= g.end);
    });
    if (stagePill && segs[activePi]) {
      stagePill.textContent = `${pad(activePi + 1)} ${segs[activePi].label}`;
    }
  }

  function loadMode(nextIdx, autoPlay) {
    idx = nextIdx;
    const item = items[idx];
    $$('button', modesEl).forEach((b, i) => {
      const on = i === idx;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', String(on));
    });
    posterImg.src = item.poster;
    posterImg.alt = item.title;
    badgeEl.innerHTML = `<i style="background:${item.ui.dot}"></i><span>${esc(item.ui.badgeLabel)}</span>`;
    capTag.textContent = item.ui.capTag;
    capText.textContent = item.summary;

    video.classList.remove('live');
    video.poster = item.poster;
    video.src = item.video;
    video.setAttribute('aria-label', `${item.ui.badgeLabel}: ${item.summary}`);
    video.load();
    showWhenReady(video);
    buildSteps(item);
    update();

    if (autoPlay && !userPaused) {
      video.play().catch(() => {});
    }
    syncPlayBtn();
  }

  $$('button', modesEl).forEach(b => {
    b.addEventListener('click', () => {
      const nextIdx = +b.dataset.idx;
      if (nextIdx === idx) {
        if (video.paused) { userPaused = false; video.play().catch(() => {}); }
        return;
      }
      userPaused = false;
      loadMode(nextIdx, true);
    });
  });

  if (playBtn) {
    playBtn.addEventListener('click', () => {
      if (video.paused) {
        userPaused = false;
        video.play().catch(() => {});
      } else {
        userPaused = true;
        video.pause();
      }
    });
  }

  const tick = () => {
    update();
    if (!video.paused) raf = requestAnimationFrame(tick);
  };
  video.addEventListener('play', () => {
    syncPlayBtn();
    cancelAnimationFrame(raf);
    tick();
  });
  video.addEventListener('pause', () => {
    syncPlayBtn();
    cancelAnimationFrame(raf);
  });
  video.addEventListener('seeked', update);

  loadMode(0, false);

  watch(fig, vis => {
    if (vis && !userPaused && !RM) {
      video.play().catch(() => {});
    } else if (!vis) {
      video.pause();
    }
  }, 0.2);
});

/* ============================================================================
 * 3. Section 02 Compact 3-Tab Protocol Verification Drawer
 *    (#protoDrawer, #protoTabs, #dimDefs, #gateFlip, #table1Host, #table2Host)
 * ============================================================================ */
run('protoDrawer', function protoDrawer() {
  const drawer = $('#protoDrawer');
  const tabsEl = $('#protoTabs');
  if (!drawer || !tabsEl) return;

  const btns = $$('button[role="tab"][data-ptab]', tabsEl);
  const panes = $$('.proto-pane[data-ppane]', drawer);
  if (!btns.length || !panes.length) return;

  function activate(key, focusBtn) {
    const hit = btns.find(b => b.dataset.ptab === key);
    if (!hit) return;
    setTab(tabsEl, hit);
    btns.forEach(b => { b.tabIndex = b === hit ? 0 : -1; });
    panes.forEach(p => {
      const show = p.dataset.ppane === key;
      p.hidden = !show;
      if (show && !RM) {
        p.classList.remove('swap');
        void p.offsetWidth;
        p.classList.add('swap');
      }
    });
    if (focusBtn) hit.focus();
    hideTip();
    requestAnimationFrame(() => {
      window.dispatchEvent(new CustomEvent('wrbench:tab', { detail: { ptab: key } }));
      window.dispatchEvent(new Event('resize'));
    });
  }

  btns.forEach((b, i) => {
    b.tabIndex = b.classList.contains('on') ? 0 : -1;
    b.addEventListener('click', () => activate(b.dataset.ptab, false));
    b.addEventListener('keydown', e => {
      let next = -1;
      if (e.key === 'ArrowRight') next = (i + 1) % btns.length;
      else if (e.key === 'ArrowLeft') next = (i - 1 + btns.length) % btns.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = btns.length - 1;
      if (next >= 0) {
        e.preventDefault();
        activate(btns[next].dataset.ptab, true);
      }
    });
  });
});

run('dimDefs', function dimDefs() {
  const host = $('#dimDefs');
  if (!host || !D.protocol || !D.protocol.dimensions) return;
  const DOT_COLORS = {
    camPrec: 'var(--c1)',
    camAlign: 'var(--c2)',
    integ: 'var(--steel-ink)',
    visSpatial: 'var(--c4)',
    visState: 'var(--c4)',
    support: 'var(--plum-ink)',
    reobs: 'var(--c5)'
  };

  const stages = [];
  const stageMap = new Map();
  D.protocol.dimensions.forEach(d => {
    const sid = d.stageId || 'stage1';
    if (!stageMap.has(sid)) {
      const grp = {
        id: sid,
        label: d.stageLabel || 'Evaluation metrics',
        items: []
      };
      stageMap.set(sid, grp);
      stages.push(grp);
    }
    stageMap.get(sid).items.push(d);
  });

  const evIcon = name => {
    const n = String(name || '').toLowerCase();
    if (n.startsWith('qwen')) return 'assets/icons/qwen.svg';
    if (n.startsWith('dino')) return 'assets/icons/dino_cap.svg';
    if (n.startsWith('vggt')) return 'assets/icons/vggt_cam.svg';
    return '';
  };

  host.innerHTML = `
    <div class="tbl-wrap">
      <table class="data tbl-metrics">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Table col.</th>
            <th>Open-weight evaluator</th>
            <th>Scope</th>
            <th>What it measures</th>
          </tr>
        </thead>
        <tbody>
          ${stages.map(st => `
            <tr class="grp-row"><td colspan="5">${esc(st.label)}</td></tr>
            ${st.items.map(d => {
              const isGate = Boolean(d.isGate || d.id === 'support');
              const fullTitle = d.title || d.label;
              const colTag = d.tableCol || d.shortLabel || fullTitle;
              const ico = evIcon(d.evaluator);
              return `
                <tr class="${isGate ? 'is-gate' : ''}" data-dim="${esc(d.id)}">
                  <td><span class="m-name"><i style="background:${DOT_COLORS[d.id] || 'var(--c1)'}"></i>${esc(fullTitle)}</span></td>
                  <td class="m-col">${esc(colTag)}</td>
                  <td class="m-ev">
                    <span class="m-ev-name">${ico ? `<img class="ev-ico" src="${ico}" alt="">` : ''}${esc(d.evaluator)}${isGate ? '<em class="m-gate">gate</em>' : ''}</span>
                    ${d.evaluatorHow ? `<small>${esc(d.evaluatorHow)}</small>` : ''}
                  </td>
                  <td class="m-scope">${esc(d.denominator)}</td>
                  <td class="m-what">${esc(d.measures)}</td>
                </tr>`;
            }).join('')}`).join('')}
        </tbody>
      </table>
    </div>`;
});

run('gateFlip', function gateFlip() {
  const host = $('#gateFlip');
  if (!host || !D.protocol || !D.protocol.gateDemo) return;
  const g = D.protocol.gateDemo;
  const traps = g.traps || [];
  const modes = g.modes || [];
  const models = g.models || [];
  if (!modes.length || !models.length) return;

  let activeModeId = modes[0].id || 'dual';

  host.innerHTML = `
    <div class="gate-hd">
      <h3>${esc(g.title || g.scenario)}</h3>
      <span class="legend">
        <span><i style="background:var(--c1)"></i>Reobs. Support</span>
        <span><i style="background:var(--navy)"></i>Reobs. State</span>
        <span><i style="background:var(--plum-ink)"></i>Support &lt; 10% (&dagger;)</span>
      </span>
    </div>
    ${traps.length ? `
      <div class="gate-traps">
        ${traps.map(tr => `
          <div class="gate-trap" data-trap="${esc(tr.id)}">
            <b>${esc(tr.label)}</b>
            <p>${esc(tr.body)}</p>
          </div>`).join('')}
      </div>` : ''}
    <div class="gate-modes">
      <div class="tabs" id="gateModeTabs" role="tablist" aria-label="Aggregation ranking modes">
        ${modes.map((md, i) => `
          <button type="button" role="tab" class="${i === 0 ? 'on' : ''}" data-gmode="${esc(md.id)}" aria-selected="${i === 0}" tabindex="${i === 0 ? '0' : '-1'}">${esc(md.label)}</button>`).join('')}
      </div>
    </div>
    <p class="gate-alert" id="gateAlert" aria-live="polite"></p>
    <div class="gate-rank-list" id="gateRankList"></div>
  `;

  const modeTabsEl = $('#gateModeTabs', host);
  const modeBtns = modeTabsEl ? $$('button[role="tab"][data-gmode]', modeTabsEl) : [];
  const alertEl = $('#gateAlert', host);
  const listEl = $('#gateRankList', host);

  function modeScoreInfo(m, md) {
    if (md.id === 'naive') {
      return {
        num: m.reobsState,
        text: m.reobsState.toFixed(3) + (m.lowSupport ? '\u2020' : ''),
        label: 'Reobs. State, unweighted',
        verdict: m.verdictNaive || ''
      };
    }
    if (md.id === 'weighted') {
      return {
        num: m.suppWtd,
        text: m.suppWtd.toFixed(3),
        label: 'Supp.-Wtd.',
        verdict: m.verdictWeighted || ''
      };
    }
    return {
      num: m.overall,
      text: m.overall.toFixed(3),
      label: 'Overall',
      verdict: m.verdictDual || ''
    };
  }

  function applyMode(modeId, focusBtn) {
    const md = modes.find(x => x.id === modeId) || modes[0];
    activeModeId = md.id;

    const hitBtn = modeBtns.find(b => b.dataset.gmode === activeModeId);
    if (hitBtn && modeTabsEl) {
      setTab(modeTabsEl, hitBtn);
      modeBtns.forEach(b => { b.tabIndex = b === hitBtn ? 0 : -1; });
      if (focusBtn) hitBtn.focus();
    }

    const isTrapMode = md.alertTone === 'trap' || md.id === 'naive';
    if (alertEl) {
      alertEl.classList.toggle('is-trap', isTrapMode);
      alertEl.innerHTML = `<b>${esc(md.shortLabel || md.label)}:</b> ${esc(md.alert)}`;
    }

    const sortKey = md.sortKey || (md.id === 'naive' ? 'reobsState' : (md.id === 'weighted' ? 'suppWtd' : 'overall'));
    const ranked = models.slice().sort((a, b) => (b[sortKey] || 0) - (a[sortKey] || 0));

    if (!listEl) return;
    listEl.innerHTML = ranked.map((m, idx) => {
      const info = modeScoreInfo(m, md);
      const isRowTrap = isTrapMode && Boolean(m.isTrapNaive || m.lowSupport);
      const pMeta = paradigmMeta(m.paradigm);
      return `
        <div class="gr-row${isRowTrap ? ' is-trap' : ''}" data-id="${esc(m.id)}" role="button" tabindex="0" aria-label="Inspect ${esc(m.name)} in leaderboard">
          <span class="gr-rank">#${idx + 1}</span>
          <div class="gr-model">
            <b><i class="p-dot" style="background:${paradigmColor(m.paradigm)}"></i>${esc(m.name)}</b>
            <span>${esc(pMeta.shortLabel)}, ${esc(m.kn)} judgeable</span>
          </div>
          <div class="gr-bars">
            <div class="gr-bar">
              <div class="gr-bar-hd"><span>Reobs. Support (${esc(m.kn)})</span><b>${m.supportPct.toFixed(1)}%</b></div>
              <div class="gr-track"><div class="gr-fill${m.lowSupport ? ' plum' : ''}" style="width:${m.supportPct.toFixed(1)}%"></div></div>
            </div>
            <div class="gr-bar">
              <div class="gr-bar-hd"><span>Reobs. State</span><b>${m.reobsState.toFixed(3)}${m.lowSupport ? '\u2020' : ''}</b></div>
              <div class="gr-track"><div class="gr-fill ${m.lowSupport ? 'state' : 'navy'}" style="width:${(m.reobsState * 100).toFixed(1)}%"></div></div>
            </div>
          </div>
          <div class="gr-score">
            <b>${esc(info.text)}</b>
            <span>${esc(info.label)}</span>
          </div>
          <div class="gr-verdict">${esc(info.verdict)}</div>
        </div>`;
    }).join('');

    $$('.gr-row[data-id]', listEl).forEach(row => {
      const id = row.dataset.id;
      const activateRow = () => {
        const unpin = pick.pinned === id;
        pick.emit(unpin ? null : id, !unpin);
      };
      row.addEventListener('pointerenter', () => pick.emit(id));
      row.addEventListener('pointerleave', () => pick.emit(null));
      row.addEventListener('click', activateRow);
      row.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activateRow();
        }
      });
    });
  }

  modeBtns.forEach((b, i) => {
    b.addEventListener('click', () => applyMode(b.dataset.gmode, false));
    b.addEventListener('keydown', e => {
      let next = -1;
      if (e.key === 'ArrowRight') next = (i + 1) % modeBtns.length;
      else if (e.key === 'ArrowLeft') next = (i - 1 + modeBtns.length) % modeBtns.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = modeBtns.length - 1;
      if (next >= 0) {
        e.preventDefault();
        applyMode(modeBtns[next].dataset.gmode, true);
      }
    });
  });

  applyMode(activeModeId, false);
});

run('table1', function table1() {
  const host = $('#table1Host');
  if (!host || !D.table1) return;
  const SYM = {
    yes: '<span class="sym-yes" aria-label="Covered">&#10003;</span>',
    part: '<span class="sym-part" aria-label="Partial">&#9680;</span>',
    no: '<span class="sym-no" aria-label="Not covered">&times;</span>'
  };
  host.innerHTML = `
    <table class="data tbl-pos">
      <thead>
        <tr>
          <th>Benchmark</th>
          ${D.table1.cols.map(c => `<th>${esc(c)}</th>`).join('')}
        </tr>
      </thead>
      <tbody>
        ${D.table1.rows.map(r => `
          <tr class="${r.ours ? 'ours' : ''}">
            <td>${esc(r.name)}</td>
            ${r.cells.map(v => `<td>${SYM[v] || esc(v)}</td>`).join('')}
          </tr>`).join('')}
      </tbody>
    </table>`;
});

run('table2', function table2() {
  const host = $('#table2Host');
  if (!host || !D.table2) return;
  host.innerHTML = `
    <table class="data tbl-human">
      <thead>
        <tr>
          <th>Evaluation dimension</th>
          <th>Fleiss &kappa;</th>
          <th>Kripp. &alpha;</th>
          <th>Gwet AC1</th>
          <th>Spearman &rho;</th>
          <th>Alignment scope</th>
        </tr>
      </thead>
      <tbody>
        ${D.table2.rows.map(r => `
          <tr>
            <td>${esc(r.metric)}</td>
            <td>${fmtScore(r.kappa)}</td>
            <td>${fmtScore(r.alpha)}</td>
            <td>${fmtScore(r.ac1)}</td>
            <td>${r.rho == null ? '\u2014' : fmtScore(r.rho)}</td>
            <td>${esc(r.scope)}</td>
          </tr>`).join('')}
      </tbody>
    </table>`;
});

/* ============================================================================
 * 4. Section 03 Flagship 23-Model Diagnostic Leaderboard
 *    (#leaderKeys, #tableFilters, #mainTable, #methodProf)
 * ============================================================================ */
run('resultsSection', function resultsSection() {
  const leaderKeysEl = $('#leaderKeys');
  const filtersEl = $('#tableFilters');
  const tableEl = $('#mainTable');
  const profEl = $('#methodProf');
  if (!tableEl && !profEl) return;

  const models = D.models;
  const refModel = models.find(m => m.id === 'inspatio_world_14b') || models[0];
  const keyBtns = leaderKeysEl ? $$('button[data-pick]', leaderKeysEl) : [];

  let activeFilter = 'all';
  let sortK = null;
  let dir = -1;

  /* --- Method Profile Sidebar (#methodProf) --- */
  function renderProfile(activeId, pinnedId) {
    if (!profEl) return;
    const m = modelById(activeId) || refModel;
    const pMeta = paradigmMeta(m.paradigm);
    const col = paradigmColor(m.paradigm);
    const isRef = m.id === refModel.id;
    const isPinned = pinnedId === m.id;

    const bars = [
      { label: 'Cam Align.', val: m.camAlign, ref: refModel.camAlign, fmt: fmtScore(m.camAlign), pct: m.camAlign * 100 },
      { label: 'Integ.', val: m.integ, ref: refModel.integ, fmt: fmtScore(m.integ), pct: m.integ * 100 },
      { label: 'Reobs. Support', val: m.support / 100, ref: refModel.support / 100, fmt: fmtPct(m.support), pct: m.support },
      { label: 'Vis. Spatial', val: m.visSpatial, ref: refModel.visSpatial, fmt: fmtScore(m.visSpatial), pct: m.visSpatial * 100 },
      { label: 'Vis. State', val: m.visState, ref: refModel.visState, fmt: fmtScore(m.visState), pct: m.visState * 100 },
      { label: 'Reobs. Spatial', val: m.reobsSpatial, ref: refModel.reobsSpatial, fmt: fmtScore(m.reobsSpatial) + (m.lowSupport ? '\u2020' : ''), pct: m.reobsSpatial * 100 },
      { label: 'Reobs. State', val: m.reobsState, ref: refModel.reobsState, fmt: fmtScore(m.reobsState) + (m.lowSupport ? '\u2020' : ''), pct: m.reobsState * 100 }
    ];

    profEl.innerHTML = `
      <div class="prof-top">
        <span class="prof-fam">${esc(pMeta.label)}${isPinned ? ': pinned' : ''}</span>
        <h4 class="prof-name"><i style="background:${col}"></i>${esc(m.name)}</h4>
        <p class="prof-meta">${esc(m.camInterface)}, ${esc(m.kn)} judgeable (${m.families}/25 families)</p>
        <p class="prof-meta">Overall ${m.overall.toFixed(3)}, Supp.-Wtd. ${m.suppWtd.toFixed(3)}</p>
      </div>
      <div class="prof-bars">
        ${bars.map(b => `
          <div class="pbar-row">
            <div class="pbar-hd"><span>${esc(b.label)}</span><b>${esc(b.fmt)}</b></div>
            <div class="pbar-tr">
              <div class="pbar-fill" style="width:${Math.max(0, Math.min(100, b.pct)).toFixed(1)}%;background:${col}"></div>
              ${isRef ? '' : `<span class="pbar-ref" style="left:${(b.ref * 100).toFixed(1)}%" title="${esc(refModel.name)}: ${b.label === 'Reobs. Support' ? fmtPct(refModel.support) : fmtScore(b.ref)}"></span>`}
            </div>
          </div>`).join('')}
      </div>
      <div class="prof-foot">${isRef
        ? 'Best Overall (0.729) and Support-weighted (0.641). Click a point or row to compare.'
        : `Navy ticks: ${esc(refModel.name)}.${m.lowSupport ? ' Dagger: Support < 10%.' : ''}`
      }</div>
    `;
  }

  renderProfile(refModel.id, null);

  pick.on((activeId, pinnedId) => {
    renderProfile(activeId || refModel.id, pinnedId);
    if (tableEl) {
      $$('tbody tr[data-id]', tableEl).forEach(tr => {
        tr.classList.toggle('hl', !!activeId && tr.dataset.id === activeId);
      });
    }
    keyBtns.forEach(btn => {
      const id = btn.dataset.pick;
      const isOn = !!activeId && id === activeId;
      btn.classList.toggle('on', isOn);
      btn.setAttribute('aria-pressed', String(pinnedId === id));
    });
  });

  /* --- Headline Quantitative Callout Buttons (#leaderKeys) --- */
  keyBtns.forEach(btn => {
    const id = btn.dataset.pick;
    if (!id) return;
    btn.setAttribute('aria-pressed', 'false');
    btn.addEventListener('pointerenter', () => pick.emit(id));
    btn.addEventListener('pointerleave', () => pick.emit(null));
    btn.addEventListener('click', () => {
      const unpin = pick.pinned === id;
      if (!unpin && activeFilter !== 'all') {
        const target = modelById(id);
        if (target && target.paradigm !== activeFilter) {
          activeFilter = 'all';
          const allBtn = $('#paradigmTabs button[data-p="all"]', filtersEl || document);
          if (allBtn) setTab($('#paradigmTabs', filtersEl || document), allBtn);
          if (tableEl) renderTable();
        }
      }
      pick.emit(unpin ? null : id, !unpin);
    });
  });

  if (!tableEl) return;

  /* --- Frozen 23-Model Sortable Booktabs Table (#mainTable) & Filters (#tableFilters) --- */
  const legendEl = $('#tableLegend');
  const COLS = [
    {
      key: 'camPrec',
      label: 'Prec.',
      fmt: m => fmtScore(m.camPrec),
      tip: '<b>Requested-Camera Precision</b><br>VGGT-\u03A9 trajectory fidelity on certified local camera rows. Dashes mark prompt-only APIs without numeric trajectories.'
    },
    {
      key: 'camAlign',
      label: 'Align.',
      fmt: m => fmtScore(m.camAlign),
      tip: '<b>Prompt-Camera Alignment</b><br>VGGT-\u03A9 directional yaw alignment across both local and API systems.'
    },
    {
      key: 'integ',
      label: 'Integ.',
      fmt: m => fmtScore(m.integ),
      tip: '<b>Visual Integrity</b><br>DINOv2-Large frame readability and structural stability over all clips.'
    },
    {
      key: 'support',
      label: 'Support',
      fmt: m => fmtPct(m.support),
      bar: m => ({
        pct: Math.max(0, Math.min(100, m.support || 0)),
        tint: m.lowSupport
          ? 'color-mix(in srgb, var(--c5) 18%, transparent)'
          : 'color-mix(in srgb, var(--c1) 18%, transparent)'
      }),
      tip: '<b>Re-observation support</b><br>Qwen3-VL-8B-Instruct. Share of clips where the target leaves view and returns identifiably. Measures applicability, not correctness.'
    },
    {
      key: 'visSpatial',
      label: 'Spatial',
      fmt: m => fmtScore(m.visSpatial),
      tip: '<b>Visible Spatial Consistency</b><br>Qwen3.5-9B coherence of target placement, contact, and motion while visible.'
    },
    {
      key: 'visState',
      label: 'State',
      fmt: m => fmtScore(m.visState),
      tip: '<b>Visible State Consistency</b><br>Qwen3.5-9B plausibility of the requested action or state change while visible.'
    },
    {
      key: 'reobsSpatial',
      label: 'Spatial',
      fmt: m => fmtScore(m.reobsSpatial),
      conditional: true,
      tip: '<b>Reobserved Spatial Consistency</b><br>Qwen3.5-9B conditional world-region placement accuracy on judgeable clips. † marks support below 10%.'
    },
    {
      key: 'reobsState',
      label: 'State',
      fmt: m => fmtScore(m.reobsState),
      conditional: true,
      tip: '<b>Reobserved State Consistency</b><br>Qwen3.5-9B conditional evolved action-state accuracy on judgeable clips. † marks support below 10%.'
    },
    {
      key: 'overall',
      label: 'Overall',
      fmt: m => fmtScore(m.overall),
      bar: m => ({
        pct: Math.max(0, Math.min(100, (m.overall || 0) * 100)),
        tint: 'color-mix(in srgb, var(--navy) 15%, transparent)'
      }),
      tip: '<b>Overall (unweighted six-dimension mean)</b><br>Mean of Cam Align., Integ., Vis. Spatial, Vis. State, Reobs. Spatial, and Reobs. State.'
    },
    {
      key: 'suppWtd',
      label: 'Supp.-Wtd.',
      fmt: m => fmtScore(m.suppWtd),
      bar: m => ({
        pct: Math.max(0, Math.min(100, (m.suppWtd || 0) * 100)),
        tint: 'color-mix(in srgb, var(--c5) 18%, transparent)'
      }),
      tip: '<b>Support-weighted summary</b><br>Reobserved terms weighted by re-observation support, then averaged over six dimensions.'
    }
  ];

  const GROUPS = [
    ['Camera', 2],
    ['Visual', 1],
    ['Reobs.', 1],
    ['Visible', 2],
    ['Reobserved', 2],
    ['Summary', 2]
  ];

  if (filtersEl) {
    const counts = { all: models.length };
    D.paradigms.forEach(p => {
      counts[p.id] = models.filter(m => m.paradigm === p.id).length;
    });
    const filterButtons = [
      { id: 'all', label: `All (${counts.all})` },
      ...D.paradigms.map(p => ({ id: p.id, label: `${p.shortLabel} (${counts[p.id]})` }))
    ];
    filtersEl.innerHTML = `
      <div class="tabs" id="paradigmTabs" role="group" aria-label="Filter by view-synthesis paradigm">
        ${filterButtons.map((b, i) => `<button type="button" class="${i === 0 ? 'on' : ''}" data-p="${b.id}" aria-pressed="${i === 0}">${esc(b.label)}</button>`).join('')}
      </div>
      <div class="tbl-bar-right">
        <button type="button" class="tbtn" id="resetGroupBtn" hidden>Group by paradigm</button>
        <a class="tbl-link" href="${esc(D.meta.hfLeaderboardUrl)}">Live HF Leaderboard</a>
      </div>
    `;

    const pTabs = $('#paradigmTabs', filtersEl);
    $$('button', pTabs).forEach(btn => {
      btn.addEventListener('click', () => {
        activeFilter = btn.dataset.p;
        setTab(pTabs, btn);
        renderTable();
      });
    });

    const resetBtn = $('#resetGroupBtn', filtersEl);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        sortK = null;
        renderTable();
      });
    }
  }

  function computeRankThresholds(list) {
    return COLS.map(col => {
      const vals = list
        .filter(m => m[col.key] != null && !(col.conditional && m.lowSupport))
        .map(m => m[col.key])
        .sort((a, b) => b - a);
      const first = vals.length ? vals[0] : null;
      const second = first != null ? (vals.find(v => v < first) ?? null) : null;
      return [first, second];
    });
  }

  function renderRow(m, ranks) {
    const cells = COLS.map((col, ci) => {
      const val = m[col.key];
      const cls = [];
      let styleAttr = '';
      if (col.conditional && m.lowSupport) {
        cls.push('low-sup', 'sig');
      } else if (val != null && ranks[ci]) {
        if (val === ranks[ci][0]) cls.push('best');
        else if (val === ranks[ci][1]) cls.push('second');
      }
      if (col.key === 'camPrec' && m.camPrecNote) {
        cls.push('note-dd');
      }
      if (col.bar && val != null) {
        const b = col.bar(m);
        const p = b.pct.toFixed(1);
        cls.push('has-bar');
        styleAttr = ` style="background-image:linear-gradient(90deg, ${b.tint} ${p}%, transparent ${p}%)"`;
      }
      return `<td${cls.length ? ` class="${cls.join(' ')}"` : ''}${styleAttr}>${esc(col.fmt(m))}</td>`;
    }).join('');

    const isHl = pick.current === m.id || pick.pinned === m.id;
    const dotCol = paradigmColor(m.paradigm);
    return `<tr class="${m.id === refModel.id ? 'ours' : ''}${isHl ? ' hl' : ''}" data-id="${esc(m.id)}">
      <td><i class="p-dot" style="background:${dotCol}"></i>${esc(m.name)}<small>${esc(m.camInterface)}, ${esc(m.kn)}</small></td>
      ${cells}
    </tr>`;
  }

  function renderTable() {
    const visible = activeFilter === 'all'
      ? models
      : models.filter(m => m.paradigm === activeFilter);

    const resetBtn = $('#resetGroupBtn');
    if (resetBtn) resetBtn.hidden = sortK === null;

    if (legendEl) {
      if (sortK === null) {
        const scope = activeFilter === 'all' ? 'per paradigm' : 'in paradigm';
        legendEl.innerHTML = `<span class="key-best">1st ${scope}</span><span class="key-second">2nd ${scope}</span>`;
      } else {
        const scope = activeFilter === 'all' ? 'overall' : 'in paradigm';
        legendEl.innerHTML = `<span class="key-best">1st ${scope}</span><span class="key-second">2nd ${scope}</span>`;
      }
    }

    const head1 = `<tr><th class="grp"></th>${GROUPS.map(([g, n]) => `<th class="grp" colspan="${n}">${esc(g)}</th>`).join('')}</tr>`;
    const head2 = `<tr><th data-k="-1" title="Group by paradigm">Configuration</th>${COLS.map((c, i) => `
      <th data-k="${i}" class="${sortK === i ? 'sorted' : ''}" data-dir="${dir < 0 ? '\u2193' : '\u2191'}" aria-sort="${sortK === i ? (dir < 0 ? 'descending' : 'ascending') : 'none'}">${esc(c.label)}</th>`).join('')}</tr>`;

    let bodyHtml = '';
    if (sortK === null) {
      const order = activeFilter === 'all'
        ? D.paradigms
        : D.paradigms.filter(p => p.id === activeFilter);
      order.forEach(p => {
        const subset = visible.filter(m => m.paradigm === p.id);
        if (!subset.length) return;
        const subRanks = computeRankThresholds(subset);
        bodyHtml += `<tr class="grp-row"><td colspan="${COLS.length + 1}">${esc(p.label)}</td></tr>`;
        bodyHtml += subset.map(m => renderRow(m, subRanks)).join('');
      });
    } else {
      const flatRanks = computeRankThresholds(visible);
      const col = COLS[sortK];
      const sorted = visible.slice().sort((a, b) => {
        const va = a[col.key];
        const vb = b[col.key];
        if (va == null && vb == null) return 0;
        if (va == null) return 1;
        if (vb == null) return -1;
        if (vb !== va) return dir * (va - vb);
        return b.overall - a.overall;
      });
      bodyHtml = sorted.map(m => renderRow(m, flatRanks)).join('');
    }

    tableEl.innerHTML = `<thead>${head1}${head2}</thead><tbody>${bodyHtml}</tbody>`;

    $$('th[data-k]', tableEl).forEach(th => {
      const k = +th.dataset.k;
      th.addEventListener('click', () => {
        if (k < 0) {
          sortK = null;
        } else if (sortK === k) {
          dir = -dir;
        } else {
          sortK = k;
          dir = -1;
        }
        hideTip();
        renderTable();
      });
      if (k >= 0) {
        th.addEventListener('pointermove', e => showTip(e, COLS[k].tip));
        th.addEventListener('pointerleave', hideTip);
      }
    });

    $$('tbody tr[data-id]', tableEl).forEach(tr => {
      const m = modelById(tr.dataset.id);
      if (!m) return;
      tr.addEventListener('pointerenter', () => pick.emit(m.id));
      tr.addEventListener('pointerleave', () => {
        pick.emit(null);
        hideTip();
      });
      tr.addEventListener('click', () => {
        if (pick.pinned === m.id) pick.emit(null, false);
        else pick.emit(m.id, true);
      });
      const nameCell = tr.firstElementChild;
      if (nameCell) {
        const pMeta = paradigmMeta(m.paradigm);
        const ciSp = m.ciReobsSpatial ? `[${m.ciReobsSpatial[0].toFixed(3)}, ${m.ciReobsSpatial[1].toFixed(3)}]` : '\u2014';
        const ciSt = m.ciReobsState ? `[${m.ciReobsState[0].toFixed(3)}, ${m.ciReobsState[1].toFixed(3)}]` : '\u2014';
        const tipHtml = `<b>${esc(m.name)}</b><table>
          <tr><td>Paradigm</td><td>${esc(pMeta.shortLabel)}</td></tr>
          <tr><td>Interface</td><td>${esc(m.camInterface)}</td></tr>
          <tr><td>Judgeable K/N</td><td>${esc(m.kn)} (${m.families}/25)</td></tr>
          <tr><td>Reobs. Spatial 95% CI</td><td>${ciSp}</td></tr>
          <tr><td>Reobs. State 95% CI</td><td>${ciSt}</td></tr>
        </table>`;
        nameCell.addEventListener('pointermove', e => showTip(e, tipHtml));
        nameCell.addEventListener('pointerleave', hideTip);
      }
    });
  }

  renderTable();
});

/* ============================================================================
 * 5. Section 04 Flagship 6-Suite Multi-Model Video Arena (#theater)
 *    Grid (2x2 / 3-col / 2-col + paired groups) | Focus | Dual-Model Wipe | 6-Frame Strip
 * ============================================================================ */
run('theater', function theater() {
  const fig = $('#theater');
  const stripEl = $('#caseStrip');
  const screens = $('#screens');
  const handle = $('#wipeHandle');
  const phaseBar = $('#phaseBar');
  const playBtn = $('#tPlay');
  const playIcon = $('#tPlayIcon');
  const restartBtn = $('#tRestart');
  const speedBtn = $('#tSpeed');
  const timeEl = $('#tTime');
  const layoutEl = $('#layoutTabs');
  const wipeLab = $('#wipeLab');
  const capK = $('#capK');
  const capLine = $('#capLine');

  const suites = (D.videoSuites && D.videoSuites.length) ? D.videoSuites : (D.cases || []);
  if (!fig || !stripEl || !screens || !suites.length) return;

  const STRIP_FRACS = [0.02, 0.20, 0.40, 0.60, 0.80, 0.97];
  const STRIP_TIMES = ['t = 0.0', '0.2', '0.4', '0.6', '0.8', '1.0'];

  let si = 0;
  let mode = 'grid';
  let focusIdx = 0;
  let wipeIdxA = 0;
  let wipeIdxB = 1;
  let rate = 1.0;
  let userPaused = RM;
  let inView = false;
  let loaded = false;
  let raf = 0;
  let tiles = [];
  let pairHeaders = [];
  let stripGridEl = null;
  let masterTile = null;

  const currentSuite = () => suites[si];
  const suiteLabel = s => s.title || s.scene || s.label || 'Suite';
  const suiteSub = s => {
    if (s.subtitle) return s.subtitle;
    if (s.summary) return s.summary;
    const cam = s.camera || '';
    if (/\b(paradigm|outcome|pair|clip|matched)/i.test(cam)) return cam;
    return cam ? `${s.clips.length} clips, ${cam}` : `${s.clips.length} clips`;
  };

  /* Upgrade #wipeLab to support arbitrary Left vs Right model selection in any suite */
  let wipeSelA = null;
  let wipeSelB = null;
  if (wipeLab) {
    wipeLab.innerHTML = `
      <select id="wipeSelA" aria-label="Left wipe model"></select>
      <span>vs</span>
      <select id="wipeSel" aria-label="Right wipe model"></select>
    `;
    wipeSelA = $('#wipeSelA', wipeLab);
    wipeSelB = $('#wipeSel', wipeLab);
  }

  /* Render 6-suite selector cards */
  stripEl.innerHTML = suites.map((s, i) => `
    <button type="button" class="st-card${i === 0 ? ' on' : ''}" data-i="${i}" aria-pressed="${i === 0}">
      <i style="background-image:url(${esc(s.clips[0].poster)})"></i>
      <div>
        <b>${esc(suiteLabel(s))}</b>
        <span>${esc(suiteSub(s))}</span>
      </div>
    </button>`).join('');

  $$('button', stripEl).forEach(b => {
    const idx = +b.dataset.i;
    const s = suites[idx];
    b.addEventListener('click', () => {
      if (idx === si) return;
      si = idx;
      focusIdx = 0;
      wipeIdxA = 0;
      wipeIdxB = Math.min(1, suites[si].clips.length - 1);
      userPaused = false;
      $$('button', stripEl).forEach((x, j) => {
        x.classList.toggle('on', j === si);
        x.setAttribute('aria-pressed', String(j === si));
      });
      hideTip();
      loadSuite(mode !== 'strip');
    });
    if (s && s.prompt) {
      b.addEventListener('pointermove', e => showTip(e, `<b>${esc(s.title || suiteLabel(s))}</b><br>Prompt: ${esc(s.prompt)}`));
      b.addEventListener('pointerleave', hideTip);
    }
  });

  function setPlayIcon(playing) {
    if (playIcon) {
      playIcon.innerHTML = playing
        ? '<path d="M3 2h3v10H3zM8 2h3v10H8z" fill="currentColor"/>'
        : '<path d="M3 1.5v11l9-5.5z" fill="currentColor"/>';
    }
    if (playBtn) playBtn.setAttribute('aria-label', playing ? 'Pause videos' : 'Play videos');
  }

  function clipDuration(t) {
    return (Number.isFinite(t.v.duration) && t.v.duration > 0) ? t.v.duration : (t.clip.duration || 5.0);
  }

  function applyRates() {
    if (!masterTile) return;
    const mDur = clipDuration(masterTile);
    tiles.forEach(t => {
      const d = clipDuration(t);
      const ratio = d / Math.max(0.1, mDur);
      const scaled = Math.max(0.45, Math.min(2.2, rate * ratio));
      try { t.v.playbackRate = scaled; } catch (e) {}
    });
  }

  function ensureMediaLoaded() {
    if (loaded) return;
    loaded = true;
    tiles.forEach(t => {
      if (!t.v.getAttribute('src')) {
        t.v.preload = 'auto';
        t.v.src = t.clip.video;
        t.v.load();
      }
    });
  }

  function playAll() {
    if (!tiles.length || mode === 'strip') return;
    ensureMediaLoaded();
    applyRates();
    tiles.forEach(t => t.v.play().catch(() => {}));
    setPlayIcon(true);
    loop();
  }

  function pauseAll() {
    tiles.forEach(t => t.v.pause());
    setPlayIcon(false);
    cancelAnimationFrame(raf);
  }

  function seekFraction(frac) {
    ensureMediaLoaded();
    const f = Math.max(0, Math.min(0.99, frac));
    tiles.forEach(t => {
      const seekOne = () => {
        const d = clipDuration(t);
        try { t.v.currentTime = Math.min(Math.max(0, d - 0.04), f * d + 0.01); } catch (e) {}
      };
      if (t.v.readyState >= 1) seekOne();
      else t.v.addEventListener('loadedmetadata', seekOne, { once: true });
    });
    update(true);
  }

  function clipOptionLabel(s, cl) {
    const dup = s.clips.filter(x => x.model === cl.model).length > 1;
    return dup ? `${cl.model} (${cl.role})` : cl.model;
  }

  function updateCaption(phaseIdx) {
    const s = currentSuite();
    const tag = suiteLabel(s);
    const ph = (s.phases && (s.phases[phaseIdx] || s.phases[0])) || null;

    if (mode === 'strip') {
      if (capK) capK.textContent = `${tag}: 6-Frame Strip`;
      if (capLine) capLine.textContent = s.takeaway;
      return;
    }
    if (mode === 'focus' && tiles[focusIdx]) {
      const cl = tiles[focusIdx].clip;
      const met = fmtClipMetrics(cl.metrics);
      if (capK) capK.textContent = `${tag}: ${cl.model}`;
      if (capLine) capLine.textContent = `${cl.role}${met ? ` (${met})` : ''}. ${cl.note}`;
      return;
    }
    if (mode === 'wipe' && tiles[wipeIdxA] && tiles[wipeIdxB]) {
      const a = tiles[wipeIdxA].clip;
      const b = tiles[wipeIdxB].clip;
      if (capK) capK.textContent = `${tag}: Wipe`;
      if (capLine) capLine.textContent = `${clipOptionLabel(s, a)} vs ${clipOptionLabel(s, b)}. ${s.takeaway}`;
      return;
    }
    if (capK) capK.textContent = ph ? `${tag}: ${ph.label}` : tag;
    if (capLine) capLine.textContent = s.takeaway;
  }

  function update(force) {
    if (!masterTile) return;
    const s = currentSuite();
    const mDur = clipDuration(masterTile);
    const t = masterTile.v.currentTime || 0;
    const frac = Math.max(0, Math.min(1, t / Math.max(0.1, mDur)));

    if (mode !== 'strip') {
      tiles.forEach(tile => {
        if (tile === masterTile) return;
        const d = clipDuration(tile);
        const tf = (tile.v.currentTime || 0) / Math.max(0.1, d);
        if (!masterTile.v.paused && !tile.v.ended && Math.abs(tf - frac) > 0.05 && frac < 0.98) {
          try { tile.v.currentTime = frac * d; } catch (e) {}
        }
      });
    }

    if (timeEl) timeEl.textContent = `${t.toFixed(1)} / ${mDur.toFixed(1)} s`;

    let activePi = 0;
    const btns = phaseBar ? Array.from(phaseBar.children) : [];
    (s.phases || []).forEach((ph, pi) => {
      if (frac >= ph.start) activePi = pi;
      const btn = btns[pi];
      if (!btn) return;
      const p = Math.max(0, Math.min(1, (frac - ph.start) / Math.max(0.01, ph.end - ph.start)));
      btn.classList.toggle('on', frac >= ph.start && (pi === s.phases.length - 1 || frac < ph.end));
      const fill = $('i', btn);
      if (fill) fill.style.width = (p * 100).toFixed(1) + '%';
    });

    if (force || fig.dataset.phaseIdx !== String(activePi)) {
      fig.dataset.phaseIdx = String(activePi);
      updateCaption(activePi);
    }
  }

  function loop() {
    cancelAnimationFrame(raf);
    const step = () => {
      update(false);
      if (masterTile && !masterTile.v.paused && mode !== 'strip') {
        raf = requestAnimationFrame(step);
      }
    };
    raf = requestAnimationFrame(step);
  }

  function setCut(p) {
    screens.style.setProperty('--cut-pos', (Math.max(0.04, Math.min(0.96, p)) * 100).toFixed(1) + '%');
  }

  function sweep() {
    const t0 = performance.now();
    (function anim(now) {
      const p = (now - t0) / 920;
      if (p >= 1) {
        setCut(0.5);
        return;
      }
      setCut(0.5 + Math.sin(p * Math.PI * 2) * 0.22 * (1 - p));
      requestAnimationFrame(anim);
    })(t0);
  }

  function restoreGridDomOrder() {
    const s = currentSuite();
    const groupMap = new Map();
    if (s.groups && s.groups.length) {
      s.groups.forEach((g, gi) => {
        if (pairHeaders[gi]) groupMap.set(g.startIndex, pairHeaders[gi]);
      });
    }
    tiles.forEach((tile, idx) => {
      if (groupMap.has(idx)) screens.insertBefore(groupMap.get(idx), handle);
      screens.insertBefore(tile.el, handle);
    });
    if (stripGridEl) screens.appendChild(stripGridEl);
  }

  function applyMode(md) {
    const prev = mode;
    mode = md;
    const s = currentSuite();
    const n = s.clips.length;
    if (layoutEl) setTab(layoutEl, $(`[data-mode="${md}"]`, layoutEl));

    screens.classList.toggle('focus', md === 'focus');
    screens.classList.toggle('wipe', md === 'wipe');
    screens.classList.toggle('filmstrip', md === 'strip');
    screens.classList.toggle('n4', n === 4);
    screens.classList.toggle('n3', n === 3);
    screens.classList.toggle('n2', n === 2);
    screens.style.setProperty('--fspan', String(Math.max(1, n - 1)));

    if (wipeIdxA < 0 || wipeIdxA >= n) wipeIdxA = 0;
    if (wipeIdxB < 0 || wipeIdxB >= n || wipeIdxB === wipeIdxA) {
      wipeIdxB = wipeIdxA === 0 ? Math.min(1, n - 1) : 0;
    }
    if (wipeSelA) wipeSelA.value = String(wipeIdxA);
    if (wipeSelB) wipeSelB.value = String(wipeIdxB);

    tiles.forEach((tile, idx) => {
      tile.el.classList.toggle('big', md === 'focus' && idx === focusIdx);
      tile.el.classList.toggle('wipe-a', md === 'wipe' && idx === wipeIdxA);
      tile.el.classList.toggle('wipe-b', md === 'wipe' && idx === wipeIdxB);
      tile.el.setAttribute('aria-label', `${tile.clip.model}: ${md === 'focus' && idx === focusIdx ? 'return to grid' : 'enlarge'}`);
    });

    if (stripGridEl) stripGridEl.hidden = md !== 'strip';

    if (md === 'focus' && tiles[focusIdx]) {
      screens.prepend(tiles[focusIdx].el);
    } else {
      restoreGridDomOrder();
    }

    if (wipeLab) {
      wipeLab.hidden = !(md === 'wipe' && n >= 2);
    }

    if (md === 'strip') {
      pauseAll();
    } else if (prev === 'strip' && !userPaused && inView) {
      playAll();
    }

    if (md === 'wipe' && prev !== 'wipe' && !RM) sweep();
    update(true);
  }

  function setMode(md) {
    hideTip();
    if (document.startViewTransition && !RM && md !== mode && (md === 'focus' || mode === 'focus')) {
      document.startViewTransition(() => applyMode(md));
      return;
    }
    applyMode(md);
  }

  function buildStripDom(s) {
    const grid = h('div', { class: 'fs-grid', hidden: mode !== 'strip' });
    const head = h('div', { class: 'fs-head' },
      h('span', { text: '' }),
      STRIP_TIMES.map(lbl => h('span', { text: lbl }))
    );
    grid.appendChild(head);

    const groupByStart = new Map();
    if (s.groups && s.groups.length) {
      s.groups.forEach(g => groupByStart.set(g.startIndex, g.label));
    }

    s.clips.forEach((clip, ci) => {
      if (groupByStart.has(ci)) {
        grid.appendChild(h('div', { class: 'fs-pair-hd', text: groupByStart.get(ci) }));
      }
      const row = h('div', { class: 'fs-row' });
      const meta = h('div', { class: 'fs-meta' });
      const subText = clip.subtitle || paradigmMeta(clip.paradigm).shortLabel;
      meta.innerHTML = `
        <b><i class="p-dot" style="background:${paradigmColor(clip.paradigm)}"></i>${esc(clip.model)}</b>
        <span>${esc(subText)}</span>
        <em>${esc(clip.role)}</em>
      `;
      row.appendChild(meta);

      const hlSet = new Set(clip.highlightCols || []);
      const frames = (clip.frames6 && clip.frames6.length === 6)
        ? clip.frames6
        : [clip.poster, clip.poster, clip.poster, clip.poster, clip.poster, clip.poster];
      const metStr = fmtClipMetrics(clip.metrics);

      frames.forEach((src, k) => {
        const isFail = hlSet.has(k);
        const isOkEnd = !isFail && k === 5 && (clip.status === 'ok' || clip.status === 'pass') && hlSet.size === 0;
        const btn = h('button', {
          type: 'button',
          class: 'fs-cell' + (isFail ? ' is-fail' : (isOkEnd ? ' is-ok' : '')),
          'aria-label': `${clip.model} at ${STRIP_TIMES[k]}: jump to video timestamp`
        }, h('img', {
          src,
          alt: `${clip.model} frame ${k + 1}`,
          loading: 'lazy'
        }));

        btn.addEventListener('pointermove', e => {
          showTip(
            e,
            `<b>${esc(clip.model)} (${STRIP_TIMES[k]})</b>` +
            (metStr ? `<br>${esc(metStr)}` : '') +
            `<br>${esc(clip.note)}`
          );
        });
        btn.addEventListener('pointerleave', hideTip);
        btn.addEventListener('click', () => {
          hideTip();
          userPaused = RM;
          setMode('grid');
          seekFraction(STRIP_FRACS[k]);
          if (!RM) playAll();
        });
        row.appendChild(btn);
      });

      grid.appendChild(row);
    });

    return grid;
  }

  function buildSuiteDom(loadMedia) {
    const s = currentSuite();
    pauseAll();
    $$('.tile, .th-pair-hd, .fs-grid', screens).forEach(el => el.remove());

    pairHeaders = (s.groups || []).map(g => h('div', { class: 'th-pair-hd', text: g.label }));

    tiles = s.clips.map((clip, idx) => {
      const isRef = clip.status === 'ok' || clip.status === 'pass';
      const tileEl = h('div', {
        class: 'tile',
        tabIndex: 0,
        role: 'button',
        'data-m': clip.id,
        'data-role': isRef ? 'ref' : (clip.status || 'cmp'),
        'aria-label': `${clip.model}: enlarge`
      });
      tileEl.style.viewTransitionName = 'tile-' + idx;
      tileEl.innerHTML = `
        <video muted playsinline preload="${loadMedia ? 'auto' : 'none'}" poster="${esc(clip.poster)}"></video>
        <span class="name"><i style="background:${paradigmColor(clip.paradigm)}"></i>${esc(clip.model)}</span>
        <span class="shotno">${esc(clip.role)}</span>
      `;

      const v = $('video', tileEl);
      v.muted = true;
      v.playsInline = true;
      if (loadMedia) {
        v.src = clip.video;
        v.load();
      }

      const activateTile = () => {
        if (mode === 'wipe' || mode === 'strip') return;
        if (mode === 'focus' && focusIdx === idx) {
          setMode('grid');
          return;
        }
        focusIdx = idx;
        setMode('focus');
      };
      tileEl.addEventListener('click', activateTile);
      tileEl.addEventListener('keydown', e => {
        if (e.key === 'Enter') {
          e.preventDefault();
          activateTile();
        }
      });

      const metStr = fmtClipMetrics(clip.metrics);
      tileEl.addEventListener('pointermove', e => {
        if (mode === 'wipe' || mode === 'strip') return;
        showTip(
          e,
          `<b>${esc(clip.model)}</b>` +
          (clip.subtitle ? ` <span style="color:var(--mute)">(${esc(clip.subtitle)})</span>` : '') +
          (metStr ? `<br>${esc(metStr)}` : '') +
          `<br>${esc(clip.note)}`
        );
      });
      tileEl.addEventListener('pointerleave', hideTip);

      return { clip, el: tileEl, v, idx };
    });

    stripGridEl = buildStripDom(s);
    restoreGridDomOrder();

    /* Longest clip acts as master clock so all durations stay normalized in [0, 1] */
    masterTile = tiles.reduce((best, cur) => (clipDuration(cur) > clipDuration(best) ? cur : best), tiles[0]);
    masterTile.v.addEventListener('ended', () => {
      tiles.forEach(t => { try { t.v.currentTime = 0; } catch (e) {} });
      if (!userPaused && inView && mode !== 'strip') playAll();
      else setPlayIcon(false);
    });
    masterTile.v.addEventListener('seeked', () => update(true));
    tiles.forEach(t => t.v.addEventListener('loadedmetadata', applyRates, { once: true }));

    /* Populate dual Wipe selectors */
    const optsHtml = s.clips.map((cl, i) => `<option value="${i}">${esc(clipOptionLabel(s, cl))}</option>`).join('');
    if (wipeSelA) {
      wipeSelA.innerHTML = optsHtml;
      wipeSelA.value = String(wipeIdxA);
    }
    if (wipeSelB) {
      wipeSelB.innerHTML = optsHtml;
      wipeSelB.value = String(wipeIdxB);
    }

    if (phaseBar) {
      phaseBar.replaceChildren();
      (s.phases || []).forEach(ph => {
        const span = Math.max(0.1, ph.end - ph.start);
        const btn = h('button', {
          type: 'button',
          style: `flex-grow:${span.toFixed(2)}`,
          title: ph.label,
          'aria-label': `Jump to ${ph.label}`
        });
        btn.innerHTML = `<i></i><span>${esc(ph.label)}</span>`;
        btn.addEventListener('click', () => {
          if (mode === 'strip') setMode('grid');
          seekFraction(ph.start);
          if (masterTile && masterTile.v.paused) {
            userPaused = false;
            playAll();
          }
        });
        phaseBar.appendChild(btn);
      });
    }

    applyMode(mode);
  }

  function loadSuite(autoplay) {
    loaded = true;
    buildSuiteDom(true);
    if (autoplay && !userPaused && inView && mode !== 'strip') playAll();
    else setPlayIcon(false);
  }

  if (playBtn) {
    playBtn.addEventListener('click', () => {
      if (mode === 'strip') {
        userPaused = false;
        setMode('grid');
        playAll();
        return;
      }
      if (!loaded) loadSuite(false);
      if (masterTile && masterTile.v.paused) {
        userPaused = false;
        playAll();
      } else {
        userPaused = true;
        pauseAll();
      }
    });
  }

  if (restartBtn) {
    restartBtn.addEventListener('click', () => {
      if (mode === 'strip') setMode('grid');
      if (!loaded) loadSuite(false);
      tiles.forEach(t => { try { t.v.currentTime = 0; } catch (e) {} });
      update(true);
      userPaused = false;
      playAll();
    });
  }

  if (speedBtn) {
    speedBtn.addEventListener('click', () => {
      rate = rate === 1.0 ? 0.5 : 1.0;
      speedBtn.textContent = rate.toFixed(1) + 'x';
      applyRates();
    });
  }

  if (layoutEl) {
    $$('button', layoutEl).forEach(b => {
      b.addEventListener('click', () => setMode(b.dataset.mode));
    });
  }

  if (wipeSelA) {
    wipeSelA.addEventListener('change', () => {
      const nextA = +wipeSelA.value;
      if (nextA === wipeIdxB) wipeIdxB = wipeIdxA;
      wipeIdxA = nextA;
      applyMode('wipe');
    });
  }

  if (wipeSelB) {
    wipeSelB.addEventListener('change', () => {
      const nextB = +wipeSelB.value;
      if (nextB === wipeIdxA) wipeIdxA = wipeIdxB;
      wipeIdxB = nextB;
      applyMode('wipe');
    });
  }

  let dragging = false;
  const moveWipe = e => {
    const r = screens.getBoundingClientRect();
    if (r.width > 0) setCut((e.clientX - r.left) / r.width);
  };
  screens.addEventListener('pointerdown', e => {
    if (mode !== 'wipe') return;
    dragging = true;
    try { screens.setPointerCapture(e.pointerId); } catch (err) {}
    moveWipe(e);
  });
  screens.addEventListener('pointermove', e => {
    if (mode === 'wipe' && (dragging || e.pointerType === 'mouse')) moveWipe(e);
  });
  screens.addEventListener('pointerup', () => { dragging = false; });
  setCut(0.5);

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && mode !== 'grid' && inView) setMode('grid');
  });
  fig.addEventListener('keydown', e => {
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    const s = currentSuite();
    const phases = s.phases || [];
    const curPi = +(fig.dataset.phaseIdx || 0);
    if (e.key === ' ' && e.target === fig) {
      e.preventDefault();
      if (playBtn) playBtn.click();
    } else if (e.key === 'ArrowRight' && phases.length) {
      e.preventDefault();
      if (mode === 'strip') setMode('grid');
      const nextPi = Math.min(phases.length - 1, curPi + 1);
      seekFraction(phases[nextPi].start);
    } else if (e.key === 'ArrowLeft' && phases.length) {
      e.preventDefault();
      if (mode === 'strip') setMode('grid');
      const prevPi = Math.max(0, curPi - 1);
      seekFraction(phases[prevPi].start);
    }
  });

  function selectVideoSuite(suiteId, opts = {}) {
    const nextIdx = suites.findIndex(s => s.id === suiteId);
    if (nextIdx < 0) return false;
    hideTip();
    if (mode === 'strip') mode = 'grid';
    si = nextIdx;
    focusIdx = 0;
    wipeIdxA = 0;
    wipeIdxB = Math.min(1, suites[si].clips.length - 1);
    userPaused = RM;
    $$('button', stripEl).forEach((x, j) => {
      x.classList.toggle('on', j === si);
      x.setAttribute('aria-pressed', String(j === si));
    });
    if (opts.scroll !== false) {
      const target = $('#cases') || fig;
      target.scrollIntoView({ behavior: RM ? 'auto' : 'smooth', block: 'start' });
    }
    loadSuite(true);
    if (!RM) playAll();
    return true;
  }

  window.WRB.selectVideoSuite = selectVideoSuite;

  /* Initial poster-only render; lazy-load MP4s when nearing viewport */
  buildSuiteDom(false);

  watch(fig, vis => {
    if (vis && !loaded) loadSuite(false);
  }, 0, '600px');

  watch(fig, vis => {
    inView = vis;
    if (vis && !userPaused && !RM && mode !== 'strip') {
      if (!loaded) loadSuite(true);
      else playAll();
    } else if (!vis) {
      pauseAll();
    }
  }, 0.25);
});

/* ============================================================================
 * 6. Section 04 Open Findings Deep-Links & Optional Workbench Hooks
 *    (.f-vid-link[data-suite] -> #theater, preserving #prescriptions .rx-col)
 * ============================================================================ */
run('findingsWorkbench', function findingsWorkbench() {
  /* Deep-link buttons from each open Finding row into Section 05 Video Arena */
  $$('.f-vid-link[data-suite]').forEach(btn => {
    btn.addEventListener('click', () => {
      const suiteId = btn.dataset.suite;
      if (suiteId && window.WRB && typeof window.WRB.selectVideoSuite === 'function') {
        window.WRB.selectVideoSuite(suiteId, { scroll: true });
      }
    });
  });

  /* Optional legacy tab workbench guard (no-op when all 4 findings are rendered openly) */
  const wb = $('#findingsWorkbench');
  const tabsEl = $('#wbTabs');
  const panesEl = $('#wbPanes');
  const titleEl = $('#wbTitle');
  const subEl = $('#wbSub');

  if (wb && tabsEl && panesEl && D.findings) {
    const MAP = {
      f1: D.findings.f1Camera,
      f2: D.findings.f2Coupling,
      f3: D.findings.f3Gap,
      f4: D.findings.f4Upgrades
    };
    const btns = $$('button[role="tab"][data-tab]', tabsEl);
    const panes = $$('.wb-pane[data-pane]', panesEl);

    function activate(key, focusBtn) {
      const btn = btns.find(b => b.dataset.tab === key);
      if (!btn) return;
      setTab(tabsEl, btn);
      btns.forEach(b => { b.tabIndex = b === btn ? 0 : -1; });
      const data = MAP[key];
      if (data) {
        if (titleEl) titleEl.textContent = data.title;
        if (subEl) subEl.textContent = data.summary;
      }
      panes.forEach(p => {
        const show = p.dataset.pane === key;
        p.hidden = !show;
        if (show && !RM) {
          p.classList.remove('swap');
          void p.offsetWidth;
          p.classList.add('swap');
        }
      });
      if (focusBtn) btn.focus();
      hideTip();
      requestAnimationFrame(() => {
        window.dispatchEvent(new CustomEvent('wrbench:tab', { detail: { tab: key } }));
        window.dispatchEvent(new Event('resize'));
      });
    }

    btns.forEach((b, i) => {
      b.tabIndex = b.classList.contains('on') ? 0 : -1;
      b.addEventListener('click', () => activate(b.dataset.tab, false));
      b.addEventListener('keydown', e => {
        let next = -1;
        if (e.key === 'ArrowRight') next = (i + 1) % btns.length;
        else if (e.key === 'ArrowLeft') next = (i - 1 + btns.length) % btns.length;
        else if (e.key === 'Home') next = 0;
        else if (e.key === 'End') next = btns.length - 1;
        if (next >= 0) {
          e.preventDefault();
          activate(btns[next].dataset.tab, true);
        }
      });
    });
  }

  /* Never overwrite .rx-grid#discussionList when rich .rx-col prescription cards exist */
  const discEl = $('#discussionList');
  if (discEl && !$('.rx-col', discEl) && discEl.tagName === 'UL' && D.discussion && D.discussion.length) {
    const DOTS = ['var(--c1)', 'var(--c5)'];
    discEl.innerHTML = D.discussion.map((d, i) => `
      <li>
        <i style="background:${DOTS[i % DOTS.length]}"></i>
        <p><b>${esc(d.title)}.</b> ${esc(d.body)}</p>
      </li>`).join('');
  }
});

/* ============================================================================
 * 7. Section 06 Open-Source Toolkit Pipeline, Release Grid & Clipboard Actions
 * ============================================================================ */
run('toolkitAndCite', function toolkitAndCite() {
  const pipeEl = $('#toolkitPipe');
  if (pipeEl && D.quickstart && D.quickstart.steps) {
    const CHIPS = ['CPU', 'CPU', 'GPU / API', 'CPU', 'Open-weight'];
    pipeEl.innerHTML = D.quickstart.steps.map((s, i) => `
      <li class="pp">
        <div class="pp-top">
          <span class="pp-n">${s.step}</span>
          <span class="pp-chip">${esc(CHIPS[i] || '')}</span>
        </div>
        <div class="pp-t">${esc(s.title)}</div>
        <p class="pp-d">${esc(s.desc)}</p>
      </li>`).join('');
  }

  const cliCode = $('#cliCode');
  if (cliCode && D.quickstart && D.quickstart.cli) {
    cliCode.textContent = D.quickstart.cli;
  }

  const bibCode = $('#bibCode');
  if (bibCode && D.meta && D.meta.bibtex) {
    bibCode.textContent = D.meta.bibtex;
  }

  const resList = $('#resourceList');
  if (resList && D.meta) {
    const arrowSvg = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3.5 2.5h6v6M9.5 2.5 2.5 9.5" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>';
    const items = [
      {
        title: `Paper (arXiv ${D.meta.arxivId})`,
        desc: 'AAAI 2027 Main Track paper and PDF',
        tag: 'arXiv',
        url: D.meta.arxivUrl
      },
      {
        title: 'GitHub Toolkit',
        desc: 'Camera adapters, Natural-25, evaluation CLI',
        tag: 'GitHub',
        url: D.meta.githubUrl
      },
      {
        title: 'HF Collection',
        desc: 'Central hub for paper, data, and leaderboard',
        tag: 'Collection',
        url: D.meta.hfCollectionUrl
      },
      {
        title: 'Interactive leaderboard',
        desc: 'Updated as new models are added',
        tag: 'HF Space',
        url: D.meta.hfLeaderboardUrl
      },
      ...D.meta.hfDatasets.map(ds => ({
        title: ds.label,
        desc: ds.desc,
        tag: 'Dataset',
        url: ds.url
      }))
    ];
    resList.innerHTML = items.map(it => `
      <li>
        <a href="${esc(it.url)}">
          <b>${esc(it.title)}</b>
          <span>${esc(it.desc)}</span>
          <em>${esc(it.tag)}${arrowSvg}</em>
        </a>
      </li>`).join('');
  }

  function wireCopy(btnId, srcId, okMsg) {
    const btn = $(btnId);
    const src = $(srcId);
    if (!btn || !src) return;
    btn.addEventListener('click', async () => {
      const txt = src.textContent || '';
      try {
        await navigator.clipboard.writeText(txt);
        toast(okMsg);
      } catch (e) {
        const range = document.createRange();
        range.selectNodeContents(src);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        toast('Selected, press Cmd+C to copy');
      }
    });
  }

  wireCopy('#cliCopyBtn', '#cliCode', 'Commands copied');
  wireCopy('#bibCopyBtn', '#bibCode', 'BibTeX copied');
});
})();
