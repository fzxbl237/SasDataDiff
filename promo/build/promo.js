/* SasDataDiff promo — deterministic timeline renderer */
const TL = window.TIMELINE;
const DUR = TL.duration;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const P = (t, a, b) => clamp((t - a) / (b - a));
const lerp = (a, b, p) => a + (b - a) * p;
const easeOut = x => 1 - Math.pow(1 - clamp(x), 3);
const easeInOut = x => { x = clamp(x); return x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const easeOutBack = x => { const c1 = 1.70158, c3 = c1 + 1; const y = clamp(x) - 1; return 1 + c3 * y * y * y + c1 * y * y; };
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const mixColor = (a, b, p) => `rgb(${Math.round(lerp(a[0], b[0], p))},${Math.round(lerp(a[1], b[1], p))},${Math.round(lerp(a[2], b[2], p))})`;

function glowAt(t, start, dur = 1.0) {
  const d = t - start;
  if (d < 0 || d > dur) return 0;
  return Math.min(1, d / 0.07) * Math.exp(-Math.max(0, d - 0.07) * 4.2);
}
function pressAmt(t, ct) {
  const d = t - ct;
  if (d < -0.06 || d > 0.32) return 0;
  if (d < 0) return 1 + d / 0.06;
  if (d < 0.04) return 1;
  return Math.exp(-(d - 0.04) * 15);
}
function popUp(elm, t, a, b, dy = 24, sc = 0.97) {
  const p = easeOut(P(t, a, b));
  elm.style.opacity = p;
  elm.style.transform = `translateY(${(1 - p) * dy}px) scale(${sc + (1 - sc) * p})`;
  return p;
}

function logoSVG() {
  return `<svg viewBox="0 0 128 128" width="100%" height="100%" style="display:block">
    <defs>
      <linearGradient id="lgLogo" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#22d3ee"/><stop offset=".52" stop-color="#3b82f6"/><stop offset="1" stop-color="#7c3aed"/>
      </linearGradient>
      <linearGradient id="lgShine" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="rgba(255,255,255,.35)"/><stop offset=".5" stop-color="rgba(255,255,255,0)"/>
      </linearGradient>
    </defs>
    <rect x="4" y="4" width="120" height="120" rx="30" fill="url(#lgLogo)"/>
    <rect x="4" y="4" width="120" height="120" rx="30" fill="url(#lgShine)"/>
    <rect x="5" y="5" width="118" height="118" rx="29" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/>
    <rect x="21" y="25" width="37" height="78" rx="9" fill="rgba(255,255,255,.95)"/>
    <rect x="70" y="25" width="37" height="78" rx="9" fill="rgba(255,255,255,.78)"/>
    <rect x="28" y="38" width="23" height="6" rx="3" fill="rgba(15,23,42,.26)"/>
    <rect x="28" y="52" width="23" height="6" rx="3" fill="#fb7185"/>
    <rect x="28" y="66" width="16" height="6" rx="3" fill="rgba(15,23,42,.26)"/>
    <rect x="28" y="80" width="21" height="6" rx="3" fill="rgba(15,23,42,.22)"/>
    <rect x="77" y="38" width="23" height="6" rx="3" fill="rgba(15,23,42,.24)"/>
    <rect x="77" y="52" width="23" height="6" rx="3" fill="#34d399"/>
    <rect x="77" y="66" width="16" height="6" rx="3" fill="rgba(15,23,42,.24)"/>
    <rect x="77" y="80" width="21" height="6" rx="3" fill="rgba(15,23,42,.2)"/>
  </svg>`;
}

const E = {};
const R = {};

function buildDOM() {
  $$('.logo-slot, #s2-logo, #s6-logo').forEach(el => { el.innerHTML = logoSVG(); });

  /* particles */
  const pWrap = $('#particles');
  const rand = (() => { let s = 20241223; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; })();
  E.particles = [];
  for (let i = 0; i < 34; i++) {
    const sp = document.createElement('span');
    const x = rand() * 1920, y = rand() * 1080, size = 2 + rand() * 3.2;
    sp.style.left = x + 'px'; sp.style.top = y + 'px';
    sp.style.width = size + 'px'; sp.style.height = size + 'px';
    sp.style.opacity = 0.2;
    pWrap.appendChild(sp);
    E.particles.push({ el: sp, x, y, ph: rand() * 6.28, sp: 6 + rand() * 12 });
  }

  /* Scene 1 mini cards */
  const cols = ['SUBJID', 'AGE', 'SEX', 'TRT', 'AVAL'];
  const rowsA = [
    ['001', '45', '男', '阿司匹林肠溶片', '12.5'],
    ['002', '52', '女', '阿托伐他汀钙片', '13.0'],
    ['003', '61', '男', '安慰剂', '9.8'],
    ['004', '38', '女', '阿司匹林肠溶片', '11.2'],
    ['005', '47', '男', '阿托伐他汀钙片', '12.9'],
    ['006', '55', '女', '阿司匹林肠溶片', '10.4'],
  ];
  const rowsB = rowsA.map(r => r.slice());
  rowsB[3][3] = '阿司匹林<span class="mini-space">␣</span>肠溶片';
  const mkRows = rows => rows.map((r, i) => `<div class="mini-row" data-r="${i}">` + r.map(c => `<span class="cellval">${c}</span>`).join('') + `</div>`).join('');
  const mkCard = (label, badge, rows) => `<div class="dc-head"><span class="t"><span class="wdot r"></span><span class="wdot y"></span><span class="wdot g"></span>${label}</span><span class="dc-badge">${badge}</span></div>
    <div class="mini-table"><div class="mini-row mhead"><span>SUBJID</span><span>AGE</span><span>SEX</span><span>TRT</span><span>AVAL</span></div>${mkRows(rows)}</div>`;
  $('#card-a').innerHTML = mkCard('版本 A · v1.0', '基线', rowsA);
  $('#card-b').innerHTML = mkCard('版本 B · v2.0', '复核', rowsB);

  /* Scene 3 table */
  const C = ['SUBJID', 'AGE', 'SEX', 'TRT', 'AVAL'];
  const R6L = ['006', '55', '女', '阿司匹林肠溶片', '10.4'];
  const R6R = ['006', '56', '女', '阿司匹林 肠溶片', '10.4'];
  const R9L = ['009', '50', '男', '阿托伐他汀钙片', '9.1'];
  const R9R = ['009', '50', '男', '阿托伐他汀钙片', '9.2'];
  const rowDefs = [
    { no: 1, v: ['001', '45', '男', '阿司匹林肠溶片', '12.5'] },
    { no: 2, v: ['002', '52', '女', '阿托伐他汀钙片', '13.0'] },
    { no: 3, v: ['003', '61', '男', '安慰剂', '9.8'] },
    { no: 4, v: ['004', '38', '女', '阿司匹林肠溶片', '11.2'] },
    { no: 5, v: ['005', '47', '男', '阿托伐他汀钙片', '12.9'] },
    { no: 6, L: R6L, R: R6R },
    { no: 7, type: 'left', v: ['007', '63', '男', '阿司匹林肠溶片', '8.7'] },
    { no: 8, type: 'right', v: ['108', '41', '女', '安慰剂', '12.1'] },
    { no: 9, L: R9L, R: R9R },
    { no: 10, v: ['010', '58', '女', '阿司匹林肠溶片', '11.6'] },
  ];
  let thead = `<thead><tr><th style="width:88px">行号</th><th style="width:120px">SUBJID</th><th style="width:120px">AGE</th><th style="width:88px">SEX</th><th>TRT</th><th style="width:140px">AVAL</th></tr></thead>`;
  let tbody = '<tbody>';
  for (const rd of rowDefs) {
    if (rd.L) {
      let tds = '';
      for (let ci = 0; ci < C.length; ci++) {
        const col = C[ci];
        if (rd.L[ci] !== rd.R[ci]) {
          tds += `<td class="cell changed" data-cell="${col}-${rd.no}"><span class="old">${rd.L[ci]}</span><span class="arrow">→</span><span class="new">${rd.R[ci]}</span></td>`;
        } else {
          tds += `<td data-cell="${col}-${rd.no}">${rd.L[ci]}</td>`;
        }
      }
      tbody += `<tr data-row="${rd.no}"><td class="rownum">${rd.no}</td>${tds}</tr>`;
    } else if (rd.type) {
      const side = rd.type;
      const cls = side === 'left' ? 'left-only' : 'right-only';
      const pill = side === 'left' ? '<span class="rowpill left">仅左</span>' : '<span class="rowpill right">仅右</span>';
      let tds = '';
      for (let ci = 0; ci < C.length; ci++) {
        tds += `<td class="cell ${cls}" data-cell="${C[ci]}-${rd.no}">${rd.v[ci]}</td>`;
      }
      tbody += `<tr class="row-${side}" data-row="${rd.no}"><td class="rownum">${rd.no}${pill}</td>${tds}</tr>`;
    } else {
      let tds = '';
      for (let ci = 0; ci < C.length; ci++) {
        tds += `<td data-cell="${C[ci]}-${rd.no}">${rd.v[ci]}</td>`;
      }
      tbody += `<tr data-row="${rd.no}"><td class="rownum">${rd.no}</td>${tds}</tr>`;
    }
  }
  tbody += '</tbody>';
  $('#diff-table').innerHTML = thead + tbody;

  /* refs */
  E.s1 = $('#s1'); E.s2 = $('#s2'); E.s3 = $('#s3'); E.s4 = $('#s4'); E.s5 = $('#s5'); E.s6 = $('#s6');
  E.fade = $('#fade-black');
  E.blob1 = $('#blob1'); E.blob2 = $('#blob2'); E.blob3 = $('#blob3');

  E.s1Eyebrow = $('#s1-eyebrow'); E.s1L1 = $('#s1-l1'); E.s1L2 = $('#s1-l2'); E.s1Strike = $('#s1-strike');
  E.s1Sub = $('#s1-sub'); E.s1Foot = $('#s1-foot'); E.s1Visual = $('#s1-visual'); E.s1Q = $('#s1-q');
  E.cardA = $('#card-a'); E.cardB = $('#card-b'); E.s1Beam = $('#s1-beam'); E.s1Diff = $('#s1-diff');
  E.s1RowA = $('#card-a .mini-row[data-r="3"]'); E.s1RowB = $('#card-b .mini-row[data-r="3"]');
  E.s1Space = $('#card-b .mini-space');

  E.s2LogoWrap = $('.s2-logo-wrap'); E.s2Logo = $('#s2-logo'); E.s2Name = $('#s2-name'); E.s2Sub = $('#s2-sub');
  E.s2Line = $('#s2-line'); E.s2Chips = $$('#s2-chips .chip');
  E.rings = [$('#ring1'), $('#ring2'), $('#ring3')]; E.orbitDot = $('#orbit-dot');
  E.floatTags = [$('#ft1'), $('#ft2'), $('#ft3'), $('#ft4')];

  E.appWindow = $('#app-window');
  E.cardLeft = $('#card-left'); E.cardRight = $('#card-right');
  E.leftPath = $('#left-path-text'); E.rightPath = $('#right-path-text');
  E.leftSel = $('#left-select-text'); E.rightSel = $('#right-select-text');
  E.btnLeft = $('#btn-left-browse'); E.btnRight = $('#btn-right-browse');
  E.checkLeft = $('#card-left .dc-check'); E.checkRight = $('#card-right .dc-check');
  E.sumEmpty = $('#sum-empty'); E.sumLoading = $('#sum-loading'); E.sumData = $('#sum-data');
  E.spinner = $('#sum-spinner');
  E.pills = $$('#sum-data .sum-pill'); E.metas = $$('#sum-data .sum-meta');
  E.rows = $$('#diff-table tbody tr');
  E.changedCells = $$('#diff-table td.changed');
  E.leftCells = $$('#diff-table td.left-only');
  E.rightCells = $$('#diff-table td.right-only');
  E.age6 = $('#diff-table td[data-cell="AGE-6"]');
  E.ph = $('#s3-detail-ph');
  E.calloutA = $('#callout-a'); E.calloutB = $('#callout-b');
  E.calloutBRows = $$('#callout-b .b-row');
  E.cursor3 = $('#cursor-s3');

  E.s4Head = $('#s4-head'); E.s4Hint = $('#s4-hint'); E.s4TableCard = $('#s4-table-card');
  E.s4TrCell = $('#s4-tr-cell'); E.s4Detail = $('#s4-detail'); E.s4BlockLeft = $('#s4-block-left');
  E.s4BlockRight = $('#s4-block-right'); E.s4Ins = $('#s4-ins'); E.s4HexTag = $('#s4-ins .hex-tag');
  E.s4HexNote = $('#s4-hex-note'); E.s4NumCard = $('#s4-num-card'); E.cursor4 = $('#cursor-s4');

  E.s5Head = $('#s5-head'); E.s5Cards = [$('#s5c1'), $('#s5c2'), $('#s5c3')];
  E.encChips = $$('#enc-chips .enc-chip'); E.refreshIcon = $('#refresh-icon');
  E.refreshBadge = $('.refresh-badge'); E.themeKnob = $('#theme-knob');
  E.tmDark = $('.tm-half.dark'); E.tmLight = $('.tm-half.light'); E.tlabels = $$('.theme-pill .tlabel');
  E.refreshIcon.style.transformOrigin = '50% 50%';

  E.s6Glow = $('#s6-glow'); E.s6Ring1 = $('#s6-ring1'); E.s6Ring2 = $('#s6-ring2');
  E.s6Logo = $('#s6-logo'); E.s6Name = $('#s6-name'); E.s6Sub = $('#s6-sub'); E.s6Div = $('#s6-div');
  E.s6Tagline = $('#s6-tagline'); E.s6Foot = $('#s6-foot');
  E.kws = [$('#kw1'), $('#kw2'), $('#kw3')];
}

function centerOf(el) {
  const r = el.getBoundingClientRect();
  return [r.left + r.width / 2, r.top + r.height / 2];
}

function measure() {
  R.btnLeft = centerOf(E.btnLeft);
  R.btnRight = centerOf(E.btnRight);
  R.age6 = centerOf(E.age6);
  const r4 = E.s4TrCell.getBoundingClientRect();
  R.s4tr = [r4.left + 255, r4.top + r4.height / 2];
  R.kfS3 = [
    { t: 0.5, p: [1660, 880] },
    { t: 0.92, p: R.btnLeft },
    { t: 1.36, p: [R.btnLeft[0] + 16, R.btnLeft[1] + 12] },
    { t: 1.98, p: R.btnRight },
    { t: 2.42, p: [R.btnRight[0] + 14, R.btnRight[1] + 10] },
    { t: 3.08, p: [1200, 700] },
    { t: 14.2, p: [1520, 880] },
    { t: 15.82, p: R.age6 },
    { t: 16.9, p: R.age6 },
  ];
  R.kfS4 = [
    { t: 0.28, p: [1560, 880] },
    { t: 0.73, p: R.s4tr },
    { t: 1.6, p: R.s4tr },
  ];
}

function posAt(kf, t) {
  if (t <= kf[0].t) return kf[0].p;
  for (let i = 0; i < kf.length - 1; i++) {
    const a = kf[i], b = kf[i + 1];
    if (t <= b.t) {
      const p = easeInOut(P(t, a.t, b.t));
      return [lerp(a.p[0], b.p[0], p), lerp(a.p[1], b.p[1], p)];
    }
  }
  return kf[kf.length - 1].p;
}
function drawCursor(elm, t, kf, op, clicks) {
  const p = posAt(kf, t);
  elm.style.transform = `translate(${p[0] - 4}px, ${p[1] - 3}px)`;
  elm.style.opacity = op;
  const rip = elm.querySelector('.ripple');
  let rp = -1;
  for (const ct of clicks) { const d = t - ct; if (d >= 0 && d < 0.5 && d / 0.5 > rp) rp = d / 0.5; }
  if (rp >= 0) { rip.style.opacity = (1 - rp) * 0.85; rip.style.transform = `scale(${0.35 + rp * 1.75})`; }
  else rip.style.opacity = 0;
}

/* ---------------- Scene 1 ---------------- */
function renderS1(t) {
  const pe = easeOut(P(t, 0.12, 0.6));
  E.s1Eyebrow.style.opacity = pe;
  E.s1Eyebrow.style.transform = `translateY(${(1 - pe) * 18}px)`;

  const p1 = easeOut(P(t, 0.28, 0.85));
  E.s1L1.style.opacity = p1;
  E.s1L1.style.transform = `translateY(${(1 - p1) * 34}px)`;

  const p2 = easeOut(P(t, 1.12, 1.68));
  E.s1L2.style.opacity = p2;
  E.s1L2.style.transform = `translateY(${(1 - p2) * 34}px)`;
  E.s1Strike.style.transform = `rotate(-2deg) scaleX(${easeOut(P(t, 1.95, 2.42))})`;

  const p3 = easeOut(P(t, 2.5, 3.05));
  E.s1Sub.style.opacity = p3;
  E.s1Sub.style.transform = `translateY(${(1 - p3) * 22}px)`;

  const pf = easeOut(P(t, 3.75, 4.3));
  E.s1Foot.style.opacity = pf;
  E.s1Foot.style.transform = `translateY(${(1 - pf) * 16}px)`;

  const pv = easeOut(P(t, 0.35, 0.95));
  E.s1Visual.style.opacity = pv;
  E.s1Visual.style.transform = `translateX(${(1 - pv) * 60}px)`;

  E.cardA.style.transform = `rotate(-4deg) translateY(${Math.sin(t * 0.7) * 8}px)`;
  E.cardB.style.transform = `rotate(3deg) translateY(${Math.cos(t * 0.6) * 9}px)`;
  E.s1Q.style.opacity = 0.7 + 0.3 * Math.sin(t * 1.2);
  E.s1Q.style.transform = `rotate(12deg) translateY(${Math.sin(t * 0.5) * 10}px)`;

  // scanning beam across card B
  const beamOp = easeOut(P(t, 0.55, 1.1)) * 0.9;
  const by = 18 + ((t * 120) % 330);
  E.s1Beam.style.opacity = beamOp;
  E.s1Beam.style.transform = `translateY(${by}px)`;
  E.s1Beam.style.left = '310px';

  // the tiny space difference reveal
  const dP = easeOut(P(t, 3.1, 3.55));
  E.s1RowA.style.background = `rgba(251,113,133,${0.11 * dP})`;
  E.s1RowB.style.background = `rgba(52,211,153,${0.11 * dP})`;
  const spGlow = glowAt(t, 3.35, 1.6);
  E.s1Space.style.boxShadow = `0 0 0 ${2 + 2 * spGlow}px rgba(52,211,153,${0.18 + 0.4 * spGlow})`;

  const pd = easeOut(P(t, 3.4, 3.85));
  const peb = easeOutBack(P(t, 3.4, 3.95));
  E.s1Diff.style.opacity = pd;
  E.s1Diff.style.transform = `translateY(${Math.sin(t * 1.25) * 5}px) scale(${0.9 + 0.1 * peb})`;
}

/* ---------------- Scene 2 ---------------- */
function renderS2(t) {
  const pl = P(t, 0.22, 0.85);
  E.s2Logo.style.opacity = easeOut(P(t, 0.22, 0.6));
  E.s2Logo.style.transform = `scale(${0.62 + 0.38 * easeOutBack(pl)})`;
  E.s2Logo.style.filter = `drop-shadow(0 0 ${42 + 14 * Math.sin(t * 2)}px rgba(56,189,248,.55))`;

  const pr = easeOut(P(t, 0.35, 0.95));
  E.rings[0].style.opacity = pr * 0.95;
  E.rings[1].style.opacity = pr * 0.8;
  E.rings[2].style.opacity = pr * 0.6;
  E.rings[0].style.transform = `translate(-50%,-50%) rotate(${t * 15}deg)`;
  E.rings[1].style.transform = `translate(-50%,-50%) rotate(${-t * 9}deg)`;
  E.rings[2].style.transform = `translate(-50%,-50%) rotate(${t * 5}deg)`;
  const ang = t * 0.9 + 0.4;
  E.orbitDot.style.opacity = pr;
  E.orbitDot.style.transform = `translate(${Math.cos(ang) * 160}px, ${Math.sin(ang) * 160}px)`;

  const pn = easeOut(P(t, 0.72, 1.28));
  E.s2Name.style.opacity = pn;
  E.s2Name.style.transform = `translateY(${(1 - pn) * 32}px)`;
  const ps = easeOut(P(t, 1.12, 1.65));
  E.s2Sub.style.opacity = ps;
  E.s2Sub.style.transform = `translateY(${(1 - ps) * 22}px)`;
  const pln = easeOut(P(t, 1.78, 2.32));
  E.s2Line.style.opacity = pln;
  E.s2Line.style.transform = `translateY(${(1 - pln) * 20}px)`;
  E.s2Chips.forEach((chip, i) => {
    const p = easeOut(P(t, 2.5 + i * 0.13, 2.92 + i * 0.13));
    chip.style.opacity = p;
    chip.style.transform = `translateY(${(1 - p) * 18}px) scale(${0.92 + 0.08 * p})`;
  });
  E.floatTags.forEach((tag, i) => {
    const p = easeOut(P(t, 2.1 + i * 0.22, 2.75 + i * 0.22));
    tag.style.opacity = p * 0.72;
    tag.style.transform = `translateY(${Math.sin(t * 0.85 + i * 1.4) * 9}px)`;
  });
}

/* ---------------- Scene 3 ---------------- */
const S3C = {
  cL: 0.95, cR: 2.05, selL: 1.22, selR: 2.32, cmp: 2.65, rowStart: 3.25, rowGap: 0.062,
  sumTime: 3.42, cA0: 7.35, cA1: 10.45, cB0: 10.75, cB1: 14.25, cellClick: 15.85
};
function renderS3(t) {
  const pWin = easeOut(P(t, 0.04, 0.66));
  E.appWindow.style.transform = `translateY(${(1 - pWin) * 38}px)`;

  /* folder cards states */
  const lf = t >= S3C.selL, rf = t >= S3C.selR;
  E.cardLeft.classList.toggle('filled', lf);
  E.cardRight.classList.toggle('filled', rf);
  E.leftPath.textContent = lf ? 'D:\\study\\v1\\adam' : '尚未选择文件夹';
  E.rightPath.textContent = rf ? 'D:\\study\\v2\\adam' : '尚未选择文件夹';
  E.leftSel.textContent = lf ? 'adsl.sas7bdat' : '选择 SAS7BDAT 文件';
  E.rightSel.textContent = rf ? 'adsl.sas7bdat' : '选择 SAS7BDAT 文件';

  const prL = pressAmt(t, S3C.cL), prR = pressAmt(t, S3C.cR);
  E.btnLeft.style.transform = `scale(${1 - 0.07 * prL})`;
  E.btnLeft.style.filter = `brightness(${1 + 0.3 * prL})`;
  E.btnRight.style.transform = `scale(${1 - 0.07 * prR})`;
  E.btnRight.style.filter = `brightness(${1 + 0.3 * prR})`;

  const gL = glowAt(t, S3C.selL, 0.9), gR = glowAt(t, S3C.selR, 0.9);
  E.cardLeft.style.boxShadow = gL > 0.01 ? `0 0 0 1px rgba(56,189,248,${0.5 * gL}), 0 0 ${28 * gL}px rgba(56,189,248,.35)` : '';
  E.cardRight.style.boxShadow = gR > 0.01 ? `0 0 0 1px rgba(167,139,250,${0.5 * gR}), 0 0 ${28 * gR}px rgba(167,139,250,.35)` : '';
  const ckL = P(t, S3C.selL, S3C.selL + 0.28), ckR = P(t, S3C.selR, S3C.selR + 0.28);
  E.checkLeft.style.opacity = easeOut(ckL); E.checkLeft.style.transform = `scale(${0.4 + 0.6 * easeOutBack(ckL)})`;
  E.checkRight.style.opacity = easeOut(ckR); E.checkRight.style.transform = `scale(${0.4 + 0.6 * easeOutBack(ckR)})`;

  /* summary */
  const eOp = 1 - easeOut(P(t, S3C.cmp - 0.12, S3C.cmp + 0.14));
  const lIn = easeOut(P(t, S3C.cmp - 0.1, S3C.cmp + 0.14));
  const lOut = easeOut(P(t, S3C.sumTime - 0.14, S3C.sumTime + 0.08));
  const dOp = easeOut(P(t, S3C.sumTime - 0.1, S3C.sumTime + 0.12));
  E.sumEmpty.style.opacity = eOp;
  E.sumLoading.style.opacity = lIn * (1 - lOut);
  E.sumData.style.opacity = dOp;
  E.spinner.style.transform = `rotate(${t * 420}deg)`;
  E.pills.forEach((pill, i) => {
    const p = easeOut(P(t, S3C.sumTime + i * 0.075, S3C.sumTime + i * 0.075 + 0.32));
    pill.style.opacity = p;
    pill.style.transform = `translateY(${(1 - p) * 6}px) scale(${0.82 + 0.18 * p})`;
  });
  E.metas.forEach((m, i) => {
    const p = easeOut(P(t, S3C.sumTime + 0.36 + i * 0.1, S3C.sumTime + 0.72 + i * 0.1));
    m.style.opacity = p;
    m.style.transform = `translateY(${(1 - p) * 5}px)`;
  });

  /* table rows */
  E.rows.forEach((row, i) => {
    const st = S3C.rowStart + i * S3C.rowGap;
    row.style.opacity = easeOut(P(t, st, st + 0.34));
  });

  /* cell pulse highlights */
  const amber = glowAt(t, 11.05, 1.15);
  const rose = glowAt(t, 11.75, 1.05);
  const green = glowAt(t, 12.35, 1.05);
  E.changedCells.forEach(c => {
    c.style.boxShadow = amber > 0.01 ? `inset 0 0 0 2px rgba(251,191,36,${0.85 * amber}), inset 0 0 22px rgba(251,191,36,${0.2 * amber})` : '';
  });
  E.leftCells.forEach(c => {
    c.style.boxShadow = rose > 0.01 ? `inset 0 0 0 2px rgba(251,113,133,${0.85 * rose}), inset 0 0 22px rgba(251,113,133,${0.2 * rose})` : '';
  });
  E.rightCells.forEach(c => {
    c.style.boxShadow = green > 0.01 ? `inset 0 0 0 2px rgba(52,211,153,${0.85 * green}), inset 0 0 22px rgba(52,211,153,${0.2 * green})` : '';
  });
  if (t >= S3C.cellClick) {
    const selPulse = glowAt(t, S3C.cellClick, 1.1);
    E.age6.style.boxShadow = `inset 0 0 0 2px rgba(251,191,36,${0.85}), inset 0 0 26px rgba(251,191,36,${0.2 + 0.25 * selPulse})`;
  } else {
    E.age6.style.boxShadow = amber > 0.01 ? `inset 0 0 0 2px rgba(251,191,36,${0.85 * amber}), inset 0 0 22px rgba(251,191,36,${0.2 * amber})` : '';
  }

  /* callouts in the detail area */
  const drawCallout = (elm, a, b) => {
    const pin = easeOut(P(t, a, a + 0.42));
    const pout = 1 - easeInOut(P(t, b - 0.28, b));
    const v = (t < a || t > b) ? 0 : Math.min(pin, pout);
    elm.style.opacity = v;
    elm.style.transform = `translateY(${(1 - pin) * 16}px) translateX(${(1 - pin) * 26}px) scale(${0.98 + 0.02 * pin})`;
    return v;
  };
  const ca = drawCallout(E.calloutA, S3C.cA0, S3C.cA1);
  const cb = drawCallout(E.calloutB, S3C.cB0, S3C.cB1);
  E.calloutBRows.forEach((row, i) => {
    const p = easeOut(P(t, S3C.cB0 + 0.12 + i * 0.14, S3C.cB0 + 0.42 + i * 0.14));
    row.style.opacity = p;
    row.style.transform = `translateX(${(1 - p) * 14}px)`;
  });
  E.ph.style.opacity = 1 - Math.max(ca, cb) * 0.95;

  /* cursor */
  let op = 0;
  if (t >= 0.5 && t <= 3.42) op = Math.min(easeOut(P(t, 0.5, 0.74)), 1 - easeOut(P(t, 3.16, 3.42)));
  else if (t >= 15.0) op = easeOut(P(t, 15.0, 15.22));
  drawCursor(E.cursor3, t, R.kfS3, op, [S3C.cL, S3C.cR, S3C.cellClick]);
}

/* ---------------- Scene 4 ---------------- */
const S4C = { click: 0.75, panelIn: 1.25, charHi: 4.3, hexIn: 6.2, numIn: 8.5 };
function renderS4(t) {
  popUp(E.s4Head, t, 0.04, 0.5, 24);
  const ph = easeOut(P(t, 0.28, 0.78));
  E.s4Hint.style.opacity = ph;
  E.s4Hint.style.transform = `translateY(${(1 - ph) * 14}px)`;

  popUp(E.s4TableCard, t, 0.12, 0.66, 32, 0.985);

  const sel = t >= S4C.click ? 1 : 0;
  const selPulse = glowAt(t, S4C.click, 1.1);
  E.s4TrCell.style.background = `rgba(251,191,36,${0.06 + 0.1 * sel + 0.12 * selPulse})`;
  E.s4TrCell.style.boxShadow = sel
    ? `inset 0 0 0 2px rgba(251,191,36,${0.6 + 0.35 * selPulse}), inset 0 0 28px rgba(251,191,36,${0.14 + 0.22 * selPulse})`
    : '';

  let op = 0;
  if (t >= 0.28 && t <= 1.85) op = Math.min(easeOut(P(t, 0.28, 0.5)), 1 - easeOut(P(t, 1.38, 1.82)));
  drawCursor(E.cursor4, t, R.kfS4, op, [S4C.click]);

  const pd = easeOut(P(t, S4C.panelIn, S4C.panelIn + 0.52));
  E.s4Detail.style.opacity = pd;
  E.s4Detail.style.transform = `translateY(${(1 - pd) * 34}px) scale(${0.985 + 0.015 * pd})`;

  const g = glowAt(t, S4C.charHi, 1.7);
  E.s4BlockLeft.style.boxShadow = g > 0.01 ? `0 0 0 1px rgba(251,113,133,${0.3 + 0.45 * g}), 0 0 ${30 * g}px rgba(251,113,133,.26)` : '';
  E.s4BlockRight.style.boxShadow = g > 0.01 ? `0 0 0 1px rgba(52,211,153,${0.3 + 0.45 * g}), 0 0 ${30 * g}px rgba(52,211,153,.26)` : '';
  E.s4Ins.style.transform = `scale(${1 + 0.1 * g})`;
  E.s4Ins.style.boxShadow = `0 0 0 ${1.5 + 2 * g}px rgba(52,211,153,${0.3 + 0.55 * g}), 0 0 ${26 * g}px rgba(52,211,153,.42)`;
  E.s4Ins.style.background = `rgba(52,211,153,${0.12 + 0.18 * g})`;

  const hexA = easeOut(P(t, S4C.hexIn, S4C.hexIn + 0.42));
  E.s4HexTag.style.opacity = 0.25 + 0.75 * hexA;
  E.s4HexNote.style.opacity = hexA;
  E.s4HexNote.style.transform = `translateY(${(1 - hexA) * 10}px)`;
  const hg = glowAt(t, S4C.hexIn, 1.2);
  E.s4HexNote.style.textShadow = hg > 0.01 ? `0 0 ${14 * hg}px rgba(52,211,153,.6)` : '';

  const pn = easeOut(P(t, S4C.numIn, S4C.numIn + 0.52));
  E.s4NumCard.style.opacity = pn;
  E.s4NumCard.style.transform = `translateY(${(1 - pn) * 34}px) scale(${0.95 + 0.05 * pn})`;
  const ng = glowAt(t, S4C.numIn, 1.3);
  E.s4NumCard.style.boxShadow = `0 30px 70px rgba(2,6,16,.45), 0 0 ${46 * ng}px rgba(251,191,36,${0.24 * ng})`;
}

/* ---------------- Scene 5 ---------------- */
const S5C = { apps: [0.2, 0.5, 0.8], wins: [[0.75, 3.25], [3.25, 5.55], [5.55, 8.15]], accents: [[56, 189, 248], [52, 211, 153], [167, 139, 250]] };
function renderS5(t) {
  popUp(E.s5Head, t, 0.04, 0.62, 26);

  E.s5Cards.forEach((card, i) => {
    const p = easeOut(P(t, S5C.apps[i], S5C.apps[i] + 0.55));
    const w = S5C.wins[i];
    const act = easeInOut(P(t, w[0], w[0] + 0.35)) * (1 - easeInOut(P(t, w[1] - 0.3, w[1])));
    const acc = S5C.accents[i];
    card.style.opacity = p * (0.74 + 0.26 * act);
    card.style.transform = `translateY(${(1 - p) * 70 - 8 * act}px) scale(${1 + 0.03 * act})`;
    card.style.borderColor = `rgba(${acc[0]},${acc[1]},${acc[2]},${0.18 + 0.42 * act})`;
    card.style.boxShadow = `0 30px 70px rgba(2,6,16,.42), 0 0 ${64 * act}px rgba(${acc[0]},${acc[1]},${acc[2]},${0.22 * act})`;
  });

  /* encoding chips */
  const act1 = easeInOut(P(t, 0.75, 1.1)) * (1 - easeInOut(P(t, 2.95, 3.25)));
  const idx = Math.floor((t * 1.45) % 4);
  E.encChips.forEach((chip, i) => {
    const on = i === idx ? 1 : 0;
    const k = on * (0.55 + 0.45 * act1);
    chip.style.color = on ? '#eaf8ff' : '#9fb2cc';
    chip.style.borderColor = `rgba(56,189,248,${0.26 + 0.5 * k})`;
    chip.style.background = `rgba(${on ? '34,120,180' : '15,25,45'},${on ? 0.28 + 0.28 * k : 0.7})`;
    chip.style.transform = `scale(${1 + 0.07 * k})`;
    chip.style.boxShadow = `0 0 ${24 * k}px rgba(56,189,248,${0.35 * k})`;
  });

  /* refresh */
  const act2 = easeInOut(P(t, 3.25, 3.6)) * (1 - easeInOut(P(t, 5.25, 5.55)));
  E.refreshIcon.style.transform = `rotate(${t * (120 + 60 * act2)}deg)`;
  E.refreshIcon.style.filter = `drop-shadow(0 0 ${18 * act2}px rgba(56,189,248,${0.45 * act2}))`;
  const bg = glowAt(t, 3.5, 1.2) + 0.25 * act2;
  E.refreshBadge.style.boxShadow = bg > 0.01 ? `0 0 0 2px rgba(52,211,153,${0.25 * bg}), 0 0 ${18 * bg}px rgba(52,211,153,.45)` : '';
  E.refreshBadge.style.transform = `scale(${1 + 0.08 * glowAt(t, 3.5, 1.2)})`;

  /* theme toggle */
  const light = easeInOut(P(t, 5.78, 6.22));
  E.themeKnob.style.transform = `translateX(${64 * light}px)`;
  E.themeKnob.style.background = mixColor([30, 41, 59], [248, 250, 252], light);
  E.themeKnob.style.boxShadow = `0 4px 14px rgba(0,0,0,.4), 0 0 ${18 * light}px rgba(253,224,71,.4)`;
  E.tmDark.style.opacity = 1 - 0.22 * light;
  E.tmLight.style.opacity = 0.55 + 0.45 * light;
  E.tlabels[0].style.color = mixColor([226, 232, 240], [120, 138, 162], light);
  E.tlabels[1].style.color = mixColor([120, 138, 162], [40, 52, 72], light);
}

/* ---------------- Scene 6 ---------------- */
function renderS6(t) {
  const pAll = easeOut(P(t, 0.1, 0.65));
  E.s6Glow.style.opacity = 0.85 + 0.15 * Math.sin(t * 1.3);
  E.s6Glow.style.transform = `translate(-50%,-50%) scale(${1 + 0.05 * Math.sin(t * 1.1)})`;
  E.s6Ring1.style.opacity = pAll * 0.9;
  E.s6Ring2.style.opacity = pAll * 0.7;
  E.s6Ring1.style.transform = `translate(-50%,-50%) rotate(${t * 10}deg)`;
  E.s6Ring2.style.transform = `translate(-50%,-50%) rotate(${-t * 6}deg)`;

  const pl = P(t, 0.15, 0.78);
  E.s6Logo.style.opacity = easeOut(P(t, 0.15, 0.55));
  E.s6Logo.style.transform = `scale(${0.66 + 0.34 * easeOutBack(pl)})`;
  E.s6Logo.style.filter = `drop-shadow(0 0 ${38 + 12 * Math.sin(t * 2)}px rgba(56,189,248,.55))`;

  popUp(E.s6Name, t, 0.48, 1.08, 34);
  popUp(E.s6Sub, t, 0.85, 1.38, 22);
  const pd = easeOut(P(t, 1.1, 1.6));
  E.s6Div.style.opacity = pd;
  E.s6Div.style.transform = `scaleX(${0.2 + 0.8 * pd})`;
  popUp(E.s6Tagline, t, 1.62, 2.22, 26);
  popUp(E.s6Foot, t, 2.5, 3.05, 18);

  const kwTimes = [3.35, 3.95, 4.55];
  const kwCols = [[103, 232, 249], [252, 211, 77], [110, 231, 183]];
  const base = [248, 251, 255];
  E.kws.forEach((kw, i) => {
    const p = easeOut(P(t, kwTimes[i], kwTimes[i] + 0.32));
    kw.style.color = mixColor(base, kwCols[i], p);
    kw.style.transform = `scale(${1 + 0.12 * p})`;
    kw.style.textShadow = p > 0.01 ? `0 0 ${20 * p}px rgba(${kwCols[i][0]},${kwCols[i][1]},${kwCols[i][2]},${0.55 * p})` : 'none';
  });
}

/* ---------------- master ---------------- */
function sceneAlpha(t, start, end, inDur, outDur) {
  if (t < start || t > end) return 0;
  const a = Math.min(easeOut(P(t, start, start + inDur)), 1 - easeInOut(P(t, end - outDur, end)));
  return clamp(a);
}

function renderAt(t) {
  t = clamp(t, 0, DUR);

  /* background */
  E.blob1.style.transform = `translate(${Math.sin(t * 0.11) * 80}px, ${Math.cos(t * 0.09) * 60}px)`;
  E.blob2.style.transform = `translate(${Math.cos(t * 0.08) * 90}px, ${Math.sin(t * 0.1) * 70}px)`;
  E.blob3.style.transform = `translate(${Math.sin(t * 0.07 + 1) * 70}px, ${Math.cos(t * 0.12) * 70}px)`;
  E.particles.forEach(pt => {
    const x = pt.x + Math.sin(t * 0.25 + pt.ph) * 16;
    const y = pt.y + Math.cos(t * 0.2 + pt.ph) * 22;
    pt.el.style.transform = `translate(${x - pt.x}px, ${y - pt.y}px)`;
    pt.el.style.opacity = 0.12 + 0.34 * (0.5 + 0.5 * Math.sin(t * 0.8 + pt.ph));
  });

  /* scenes */
  const sc = TL.scenes;
  const alphas = [
    sceneAlpha(t, sc[0].start, sc[0].end, 0.32, 0.30),
    sceneAlpha(t, sc[1].start, sc[1].end, 0.30, 0.28),
    sceneAlpha(t, sc[2].start, sc[2].end, 0.30, 0.28),
    sceneAlpha(t, sc[3].start, sc[3].end, 0.30, 0.28),
    sceneAlpha(t, sc[4].start, sc[4].end, 0.30, 0.28),
    sceneAlpha(t, sc[5].start, sc[5].end, 0.30, 0.001),
  ];
  const els = [E.s1, E.s2, E.s3, E.s4, E.s5, E.s6];
  els.forEach((el, i) => { el.style.opacity = alphas[i]; });

  if (alphas[0] > 0) renderS1(t);
  if (alphas[1] > 0) renderS2(t - sc[1].start);
  if (alphas[2] > 0) renderS3(t - sc[2].start);
  if (alphas[3] > 0) renderS4(t - sc[3].start);
  if (alphas[4] > 0) renderS5(t - sc[4].start);
  if (alphas[5] > 0) renderS6(t - sc[5].start);

  const startBlack = 1 - easeOut(P(t, 0, 0.5));
  const endBlack = easeInOut(P(t, DUR - 0.62, DUR - 0.06));
  E.fade.style.opacity = Math.max(startBlack, endBlack);
}

window.renderAt = renderAt;
window.__PROMO_DURATION = DUR;

function init() {
  buildDOM();
  measure();
  renderAt(0);
  window.__ready = true;
}
init();
window.addEventListener('load', () => { measure(); });
