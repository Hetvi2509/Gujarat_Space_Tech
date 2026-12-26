// Sidebar collapse, remembered across pages. Delegated, because dc-runtime renders the markup after load.
(function () {
  var root = document.documentElement, saved = null;
  try { saved = localStorage.getItem('rail'); } catch (e) { /* storage unavailable */ }
  root.classList.toggle('rail', saved ? saved === '1' : innerWidth <= 800);
  // cosmetic only: the server is what refuses /admin to non-superadmins
  fetch('/api/me').then(function (r) { return r.json(); }).then(function (u) {
    root.classList.toggle('is-admin', u.role === 'superadmin');
  }).catch(function () {});
  document.addEventListener('click', function (e) {
    if (e.target.closest('.sb-out')) {
      fetch('/api/auth/logout', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })
        .then(function () { location.href = '/'; });
      return;
    }
    if (!e.target.closest('.sb-toggle')) return;
    var on = root.classList.toggle('rail');
    try { localStorage.setItem('rail', on ? '1' : '0'); } catch (err) { /* storage unavailable */ }
  });
})();

// New analysis: a modal that asks for area and season, shows the key figures, then offers the files.
(function () {
  var dialog;
  var el = function (tag, text) { var e = document.createElement(tag); if (text != null) e.textContent = text; return e; };

  function create() {
    dialog = el('dialog'); dialog.className = 'na'; dialog.setAttribute('aria-label', 'New analysis');
    dialog.innerHTML = '<h2>New analysis</h2><div>Wheat yield report from the latest published model outputs.</div>'
      + '<form><fieldset><legend>Area of analysis</legend>'
      + '<label><input type="radio" name="scope" value="state" checked> Entire Gujarat State</label>'
      + '<label><input type="radio" name="scope" value="district"> A particular district</label></fieldset>'
      + '<label class="f" hidden>District<select name="district" required disabled></select></label>'
      + '<label class="f">Crop season<select name="season" required></select></label>'
      + '<label class="f">Reference or purpose (optional)<input type="text" name="note" maxlength="120"></label>'
      + '<div class="err" role="alert"></div><div class="result"></div>'
      + '<div class="act"><button type="button" class="close">Close</button><button class="main run">Run analysis</button></div></form>';
    document.body.appendChild(dialog);
    var form = dialog.querySelector('form'), err = dialog.querySelector('.err'), result = dialog.querySelector('.result');
    var district = form.elements.district;
    dialog.querySelector('.close').onclick = function () { dialog.close(); };
    form.onchange = function () {
      var one = form.elements.scope.value === 'district';
      district.disabled = !one; district.closest('label').hidden = !one;
      result.textContent = ''; err.textContent = '';      // the old result no longer matches the form
    };
    form.oninput = form.onchange;

    get('/api/report/options').then(function (o) {
      o.seasons.forEach(function (s) { form.elements.season.add(new Option(s, s)); });
      o.districts.forEach(function (d) { district.add(new Option(d.label, d.value)); });
    }).catch(function (e) { err.textContent = e.message; });

    form.onsubmit = function (e) {
      e.preventDefault();
      var q = new URLSearchParams({
        district: district.disabled ? '' : district.value, season: form.elements.season.value, note: form.elements.note.value
      });
      err.textContent = ''; result.textContent = 'Preparing report...';
      get('/api/report?' + q).then(function (r) {
        result.textContent = '';
        var table = el('table');
        r.sections[0].table.rows.forEach(function (row) {
          var tr = table.insertRow(); row.forEach(function (c) { tr.appendChild(el('td', c)); });
        });
        var act = el('div'); act.className = 'act dl';
        [['pdf', 'Report PDF'], ['csv', 'Report CSV'], ['pdf&part=diagnostics', 'Diagnostics PDF'], ['csv&part=diagnostics', 'Diagnostics CSV']].forEach(function (f) {
          var a = el('a', f[1]); a.href = '/api/report?' + q + '&format=' + f[0]; a.setAttribute('download', ''); act.appendChild(a);
        });
        result.append(el('h3', r.title), table, act);
      }).catch(function (e2) { result.textContent = ''; err.textContent = e2.message; });
    };
  }

  function get(url) {
    return fetch(url).then(function (r) {
      if (r.status === 401) { location.href = '/login'; }
      return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'Request failed.'); return d; });
    });
  }

  document.addEventListener('click', function (e) {
    if (!e.target.closest('.sb-new')) return;
    if (!dialog) create();
    dialog.showModal();
  });
})();

// Help assistant: a button in the corner that opens a small chat panel.
addEventListener('load', function () {
  var el = function (tag, cls, text) { var e = document.createElement(tag); e.className = cls; if (text) e.textContent = text; return e; };
  var open = el('button', 'chat-open', 'Help');
  var box = el('section', 'chat'), head = el('div', 'chat-head', 'Help assistant'), log = el('div', 'chat-log'), form = el('form', '');
  var close = el('button', 'chat-x', '\u00d7'), input = el('input', ''), send = el('button', '', 'Send');
  open.type = close.type = 'button';
  open.setAttribute('aria-expanded', 'false');
  close.setAttribute('aria-label', 'Close help');
  box.hidden = true; box.setAttribute('aria-label', 'Help assistant'); log.setAttribute('aria-live', 'polite');
  input.maxLength = 300; input.required = true; input.placeholder = 'Type your question'; input.setAttribute('aria-label', 'Your question');
  head.appendChild(close); form.append(input, send); box.append(head, log, form); document.body.append(box, open);

  var say = function (who, text) { log.appendChild(el('p', who, text)); log.scrollTop = log.scrollHeight; };
  var suggest = function () {
    var chips = el('div', 'chat-chips');
    ['What does this website do?', 'What is the wheat forecast for Gujarat?', 'How do I download a report?', 'Which data sources are used?'].forEach(function (q) {
      var b = chips.appendChild(el('button', '', q));
      b.type = 'button';
      b.onclick = function () { if (send.disabled) return; input.value = q; form.requestSubmit(); };
    });
    log.appendChild(chips);
  };
  var show = function (on) {
    box.hidden = !on; open.hidden = on; open.setAttribute('aria-expanded', String(on));
    if (on && !log.firstChild) { say('bot', 'Hello! Ask me about wheat yields, reports or anything on Samriddhi.'); suggest(); }
    (on ? input : open).focus();
  };
  open.onclick = function () { show(true); };
  close.onclick = function () { show(false); };
  box.onkeydown = function (e) { if (e.key === 'Escape') show(false); };
  form.onsubmit = function (e) {
    e.preventDefault();
    var message = input.value.trim();
    if (!message || send.disabled) return;
    say('me', message); input.value = ''; send.disabled = true;
    fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: message }) })
      .then(function (r) { if (r.status === 401) location.href = '/login'; return r.json(); })
      .then(function (d) { say('bot', d.reply || d.error); })
      .catch(function () { say('bot', 'I cannot reach the server just now. Please try again.'); })
      .finally(function () { send.disabled = false; });
  };
});

// Key figures beside each page title.
addEventListener('load', function () {
  var page = location.pathname.indexOf('/admin') === 0 ? 'model' : location.pathname.split('/').pop().replace('.html', '');
  var add = function (tiles, after) {
    var box = document.createElement('aside'); box.className = 'glance'; box.setAttribute('aria-label', 'Key figures');
    tiles.forEach(function (t) {
      var tile = box.appendChild(document.createElement('div'));
      ['span', 'b', 'small'].forEach(function (tag, i) { tile.appendChild(document.createElement(tag)).textContent = t[i]; });
    });
    after(box);
  };
  if (page === 'resources') {
    document.addEventListener('input', function (e) {
      if (!e.target.matches('.rsearch')) return;
      var q = e.target.value.trim().toLowerCase(), any = false;
      document.querySelectorAll('.rg').forEach(function (g) {
        var shown = false;
        g.querySelectorAll('.rc').forEach(function (c) {
          c.hidden = c.textContent.toLowerCase().indexOf(q) < 0; shown = shown || !c.hidden;
        });
        g.hidden = !shown; any = any || shown;
      });
      document.querySelector('.rnone').hidden = any;
    });
    return;
  }
  fetch('/api/glance/' + page).then(function (r) { return r.ok ? r.json() : null; }).then(function (tiles) {
    if (!tiles) return;
    var tries = 0;
    (function place() {             // dc-runtime draws the page after load, so wait for the title
      var h1 = document.querySelector('.shell section h1');
      if (!h1) { if (++tries < 50) setTimeout(place, 100); return; }
      var header = h1.closest('section');
      header.classList.add('has-glance');
      add(tiles, function (box) { header.appendChild(box); });
    })();
  }).catch(function () {});
});
