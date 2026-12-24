// Raised 3D district map: SVG, orthographic projection, painter's algorithm.
// API: Map3D.set({ D, mode, sel, hov, fillOf, onSel(name), onHov(name|null) }) - call on every state change.
(function () {
  var GEO = null, G = null, svg = null, raf = null, drag = null, moved = false, wired = false;
  var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var S = { az: -20, tilt: 52, grow: 1, spin: false };
  var P = { D: [], mode: 'change', sel: null, hov: null, fillOf: null, onSel: null, onHov: null };
  var SC = 0.88, NONE = '#E8EDE4';
  var $ = function (id) { return document.getElementById(id); };

  var hex2 = function (h) { return [1, 3, 5].map(function (i) { return parseInt(h.slice(i, i + 2), 16); }); };
  var mix = function (a, b, t) { var A = hex2(a), B = hex2(b); return '#' + A.map(function (v, i) { return Math.round(v + (B[i] - v) * t).toString(16).padStart(2, '0'); }).join(''); };
  var lum = function (h) { var c = hex2(h); return (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255; };
  var clamp01 = function (v) { return Math.max(0, Math.min(1, v)); };

  // height follows what the colour shows: change 0..0.35 t/ha, or level 2.2..3.5 t/ha
  function zOf(d, ease) {
    if (!d.has) return 3;
    var t = P.mode === 'level' ? (d.cur - 2.2) / 1.3 : d.chg / 0.35;
    return (5 + clamp01(t) * 80) * (0.04 + 0.96 * ease);
  }

  function prep(geo) {
    G = {};
    for (var n in geo) G[n] = geo[n].map(function (flat) {
      var pts = [], ar = 0, cx = 0, cy = 0, i;
      for (i = 0; i < flat.length; i += 2) pts.push([flat[i], flat[i + 1]]);
      for (i = 0; i < pts.length; i++) {
        var p = pts[i], q = pts[(i + 1) % pts.length], c = p[0] * q[1] - q[0] * p[1];
        ar += c; cx += (p[0] + q[0]) * c; cy += (p[1] + q[1]) * c;
      }
      ar /= 2; cx /= 6 * ar; cy /= 6 * ar;
      return { pts: pts, s: ar > 0 ? 1 : -1, a: Math.abs(ar), cx: cx, cy: cy };
    });
  }

  function render() {
    if (!svg || !G || !P.D.length) return;
    var A = S.az * Math.PI / 180, T = S.tilt * Math.PI / 180;
    var sA = Math.sin(A), cA = Math.cos(A), sT = Math.sin(T), cT = Math.cos(T);
    var ease = 1 - Math.pow(1 - S.grow, 3);
    var pj = function (x, y, z) { return (350 + (x * cA - y * sA) * SC).toFixed(1) + ' ' + (318 + ((x * sA + y * cA) * sT - z * cT) * SC).toFixed(1); };
    var focusN = document.activeElement && svg.contains(document.activeElement) ? document.activeElement.getAttribute('data-n') : null;

    var items = P.D.filter(function (d) { return G[d.name]; }).map(function (d) {
      var rings = G[d.name], z = zOf(d, ease), fill = d.has ? P.fillOf(d) : NONE;
      var big = rings.reduce(function (m, r) { return r.a > m.a ? r : m; }, rings[0]);
      var top = '', w = ['', '', ''];
      rings.forEach(function (r) {
        top += 'M' + r.pts.map(function (p) { return pj(p[0], p[1], z); }).join('L') + 'Z';
        if (z < 1) return;
        for (var i = 0; i < r.pts.length; i++) {
          var p = r.pts[i], q = r.pts[(i + 1) % r.pts.length], dx = q[0] - p[0], dy = q[1] - p[1], L = Math.hypot(dx, dy) || 1;
          var nx = (r.s > 0 ? dy : -dy) / L, ny = (r.s > 0 ? -dx : dx) / L;   // outward edge normal
          if (nx * sA + ny * cA <= 0.02) continue;                              // back-facing wall
          var nrx = nx * cA - ny * sA, b = nrx < -0.35 ? 0 : nrx > 0.35 ? 2 : 1;  // 3 shade buckets
          w[b] += 'M' + pj(p[0], p[1], z) + 'L' + pj(q[0], q[1], z) + 'L' + pj(q[0], q[1], 0) + 'L' + pj(p[0], p[1], 0) + 'Z';
        }
      });
      return { d: d, depth: big.cx * sA + big.cy * cA, top: top, w: w, fill: fill, tp: pj(big.cx, big.cy, z).split(' '), big: big };
    }).sort(function (a, b) { return a.depth - b.depth; });      // back to front

    var html = '<ellipse cx="350" cy="348" rx="318" ry="' + Math.round(210 * sT + 14) + '" fill="#14231A" opacity=".07"/>';
    items.forEach(function (it) {
      var d = it.d, sel = d.name === P.sel, hov = d.name === P.hov;
      var stroke = sel ? '#14231A' : hov ? '#D49A00' : d.has ? 'rgba(20,35,26,.35)' : '#A9BDA6';
      var dark = d.has && lum(it.fill) > 0.5;
      var label = d.name + (d.has ? ', ' + d.cur.toFixed(2) + ' tonnes per hectare, ' + (d.chg >= 0 ? '+' : '−') + Math.abs(d.chg).toFixed(2) + ' versus previous' : ', no estimate');
      html += '<g data-n="' + d.name + '" tabindex="0" role="button" aria-pressed="' + sel + '" aria-label="' + label + '" style="cursor:pointer;outline:none">'
        + [0, 1, 2].map(function (i) { return '<path d="' + it.w[i] + '" fill="' + mix(it.fill, '#000000', [0.32, 0.5, 0.66][i]) + '"/>'; }).join('')
        + '<path d="' + it.top + '" fill="' + it.fill + '" stroke="' + stroke + '" stroke-width="' + (sel ? 2.6 : hov ? 2.2 : 0.9) + '" stroke-linejoin="round"' + (d.has ? '' : ' stroke-dasharray="4 3"') + '/>'
        + (it.big.a > 900 ? '<text x="' + it.tp[0] + '" y="' + (parseFloat(it.tp[1]) + 3.5).toFixed(1) + '" text-anchor="middle" font-family="Martian Mono,monospace" font-size="10" font-weight="700" fill="' + (!d.has ? '#7A8D80' : dark ? '#14231A' : '#FFFFFF') + '" style="pointer-events:none;paint-order:stroke;stroke:' + (dark ? 'rgba(255,255,255,.7)' : 'rgba(0,0,0,.45)') + ';stroke-width:2.5">' + d.code + '</text>' : '')
        + '</g>';
    });
    var nvx = sA * 16, nvy = -cA * sT * 16;   // compass: north points where the map's north points
    html += '<circle cx="646" cy="62" r="26" fill="#FFFFFF" stroke="#B7C8B3"/><line x1="646" y1="62" x2="' + (646 + nvx).toFixed(1) + '" y2="' + (62 + nvy).toFixed(1) + '" stroke="#D49A00" stroke-width="2.5" stroke-linecap="round"/><text x="' + (646 + nvx * 1.75).toFixed(1) + '" y="' + (62 + nvy * 1.75 + 4).toFixed(1) + '" text-anchor="middle" font-family="Martian Mono,monospace" font-size="11" font-weight="700" fill="#8A6100">N</text>';
    svg.innerHTML = html;
    if (focusN) { var g = svg.querySelector('g[data-n="' + focusN + '"]'); if (g) g.focus({ preventScroll: true }); }
  }

  function loop() {
    if (raf) return;
    raf = requestAnimationFrame(function step() {
      raf = null; var again = false;
      if (S.grow < 1) { S.grow = Math.min(1, S.grow + 0.028); again = true; }
      if (S.spin && !reduce) { S.az = ((S.az + 0.4 + 540) % 360) - 180; if ($('m3az')) $('m3az').value = Math.round(S.az); again = true; }
      render();
      if (again) raf = requestAnimationFrame(step);
    });
  }

  function sync() { if ($('m3az')) $('m3az').value = Math.round(S.az); if ($('m3tilt')) $('m3tilt').value = Math.round(S.tilt); render(); }
  var nameOf = function (e) { var g = e.target.closest && e.target.closest('g[data-n]'); return g ? g.getAttribute('data-n') : null; };

  function wire() {
    svg.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY, az: S.az, tilt: S.tilt }; moved = false; });
    addEventListener('pointermove', function (e) {
      if (!drag) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 5) moved = true;
      if (moved) { S.az = Math.max(-180, Math.min(180, drag.az + dx * 0.4)); S.tilt = Math.max(25, Math.min(75, drag.tilt - dy * 0.15)); sync(); }
    });
    addEventListener('pointerup', function () { drag = null; setTimeout(function () { moved = false; }, 0); });
    svg.addEventListener('click', function (e) { if (moved) return; var n = nameOf(e); if (n && P.onSel) P.onSel(n); });
    svg.addEventListener('keydown', function (e) { if (e.key !== 'Enter' && e.key !== ' ') return; var n = nameOf(e); if (n && P.onSel) { e.preventDefault(); P.onSel(n); } });
    svg.addEventListener('mouseover', function (e) { if (drag) return; var n = nameOf(e); if (n !== P.hov && P.onHov) P.onHov(n); });
    svg.addEventListener('mouseleave', function () { if (P.hov && P.onHov) P.onHov(null); });
    $('m3az').addEventListener('input', function (e) { S.az = +e.target.value; render(); });
    $('m3tilt').addEventListener('input', function (e) { S.tilt = +e.target.value; render(); });
    $('m3spin').addEventListener('click', function () {
      S.spin = !S.spin; this.setAttribute('aria-pressed', S.spin); this.textContent = S.spin ? 'Stop spin' : 'Spin'; loop();
    });
    $('m3reset').addEventListener('click', function () {
      S.az = -20; S.tilt = 52; S.spin = false;
      $('m3spin').setAttribute('aria-pressed', false); $('m3spin').textContent = 'Spin'; sync();
    });
    if (reduce) $('m3spin').disabled = true;
    if (!reduce) S.grow = 0;     // grow-in on first draw
  }

  function mount() {
    var el = $('m3d');
    if (!el) return false;
    if (el !== svg) { svg = el; wired = false; }
    if (!wired) { wire(); wired = true; }
    return true;
  }

  window.Map3D = {
    set: function (p) {
      for (var k in p) P[k] = p[k];
      if (!GEO) {
        GEO = 'loading';
        fetch(new URL('assets/gujarat_districts.json', document.baseURI)).then(function (r) { return r.json(); })
          .then(function (j) { GEO = j; prep(j); loop(); });
      }
      if (!mount()) { requestAnimationFrame(function () { window.Map3D.set({}); }); return; }
      if (G) loop();
    },
    _test: { S: S, render: render, mount: mount, prep: prep, P: P, svg: function () { return svg; } }
  };
})();
