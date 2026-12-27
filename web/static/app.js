(function () {
  const $ = (id) => document.getElementById(id);
  const pct = (v) => Math.round(v * 100) + '%';
  const RING = 2 * Math.PI * 27;
  let current = null;
  let pendingSample = null;   // dipakai di mode tebak-tebakan

  // ------------------------------------------------------------ util tampilan
  function setError(msg) { $('err').hidden = !msg; $('err').textContent = msg || ''; }

  function showPhoto(src) {
    $('drop-empty').hidden = true;
    $('compare').hidden = false;
    $('img-photo').src = src;
    $('img-cam').removeAttribute('src');
    $('stamp').hidden = true;
    $('hint').hidden = true;
    setSlider(0);
    $('compare').classList.add('no-cam');
  }

  function setSlider(v) {
    $('slider').value = v;
    $('compare').style.setProperty('--x', v + '%');
  }

  function scanning(on) {
    $('scan').hidden = !on;
    document.querySelectorAll('.sample').forEach((b) => { b.disabled = on; });
  }

  function panel(name) {
    $('result-empty').hidden = name !== 'empty';
    $('guess').hidden = name !== 'guess';
    $('result').hidden = name !== 'result';
  }

  function animateRing(v) {
    const val = $('ring-val');
    val.style.strokeDasharray = RING;
    val.style.strokeDashoffset = RING;
    requestAnimationFrame(() => { val.style.strokeDashoffset = RING * (1 - v); });
    const start = performance.now(), dur = 900;
    (function step(t) {
      const k = Math.min((t - start) / dur, 1);
      $('ring-num').textContent = Math.round(v * 100 * (1 - Math.pow(1 - k, 3))) + '%';
      if (k < 1) requestAnimationFrame(step);
    })(start);
  }

  // ------------------------------------------------------------ hasil
  function render(r, tebakan) {
    current = r;
    const baik = r.kondisi === 'good';
    const buah = r.buah.toLowerCase();

    // foto + grad-cam + stempel
    $('img-cam').src = r.cam;
    $('compare').classList.remove('no-cam');
    $('hint').hidden = false;
    const stamp = $('stamp');
    stamp.textContent = baik ? 'Bagus' : 'Busuk';
    stamp.className = 'stamp ' + r.kondisi;
    stamp.hidden = false;
    // geser sedikit otomatis supaya orang tahu slider bisa dipakai
    setTimeout(() => { if ($('slider').value === '0') glide(0, 50, 600); }, 900);

    // kartu hasil
    panel('result');
    const card = $('result');
    card.style.setProperty('--fruit', r.warna);
    card.classList.remove('pop'); void card.offsetWidth; card.classList.add('pop');
    const ico = document.getElementById('icons').content.querySelector('[data-k="' + r.buah_key + '"]');
    $('r-icon').innerHTML = ico ? ico.innerHTML : '';
    $('r-name').textContent = r.buah;
    $('r-verdict').textContent = baik ? 'Masih bagus' : 'Sudah busuk';
    $('r-verdict').className = 'r-verdict ' + r.kondisi;
    $('r-sentence').textContent = baik
      ? 'Kulitnya kelihatan mulus, belum ada tanda busuk yang menonjol. Aman untuk dijual atau dimakan.'
      : 'Ada bagian yang kelihatan busuk, memar, atau berjamur. Sebaiknya dipisahkan dari yang masih bagus.';
    animateRing(r.keyakinan);
    $('ring-val').classList.toggle('low', r.ragu);
    $('r-ragu').hidden = !r.ragu;
    $('r-model').textContent = r.model;
    $('r-link').href = '/riwayat/' + r.id + '?dari=cek';

    // perbandingan dengan label asli / tebakan
    const vs = $('versus');
    vs.innerHTML = '';
    vs.hidden = !r.asli;
    if (r.asli) {
      const row = (k, v, ok) => {
        const d = document.createElement('div');
        d.innerHTML = '<span></span><b></b><i></i>';
        d.querySelector('span').textContent = k;
        d.querySelector('b').textContent = v;
        if (ok !== undefined) { d.querySelector('i').textContent = ok ? 'benar' : 'meleset'; d.querySelector('i').className = ok ? 'ok' : 'miss'; }
        vs.append(d);
      };
      row('Label asli', r.asli.display_name);
      row('Model', r.buah + ' - ' + (baik ? 'Baik' : 'Buruk'), r.benar);
      if (tebakan) row('Tebakanmu', tebakan === 'good' ? 'Masih bagus' : 'Sudah busuk', tebakan === r.asli.quality);
    }

    const ul = $('r-top3'); ul.innerHTML = '';
    r.top3.forEach((t, i) => {
      const li = document.createElement('li');
      li.innerHTML = '<span></span><div class="bar"><i></i></div><em></em>';
      li.querySelector('span').textContent = t.label;
      li.querySelector('em').textContent = t.p < 0.01 ? '<1%' : pct(t.p);
      ul.append(li);
      setTimeout(() => { li.querySelector('i').style.width = (t.p * 100) + '%'; }, 150 + i * 120);
    });
  }

  function glide(from, to, dur) {
    const start = performance.now();
    (function step(t) {
      const k = Math.min((t - start) / dur, 1);
      setSlider(from + (to - from) * (1 - Math.pow(1 - k, 3)));
      if (k < 1) requestAnimationFrame(step);
    })(start);
  }

  // tambahkan hasil terbaru ke bagian "Barusan dicek" tanpa perlu refresh
  function addRecent(r) {
    const list = $('recent-list');
    if (!list) return;
    const a = document.createElement('a');
    a.className = 'polaroid';
    a.href = '/riwayat/' + r.id + '?dari=beranda';
    a.style.setProperty('--tape', r.warna);
    const img = document.createElement('img');
    img.src = r.img; img.alt = '';
    const st = document.createElement('i');
    st.className = 'mini-stamp ' + r.kondisi;
    st.textContent = r.kondisi === 'good' ? 'bagus' : 'busuk';
    const cap = document.createElement('span');
    cap.className = 'cap'; cap.textContent = r.buah;
    a.append(img, st, cap);
    list.prepend(a);
    while (list.children.length > 8) list.lastElementChild.remove();
    $('barusan').hidden = false;
  }

  // kosongkan hasil dan kembali ke tampilan awal (tanpa membuka jendela file)
  function reset() {
    current = null;
    pendingSample = null;
    setError('');
    $('compare').hidden = true;
    $('drop-empty').hidden = false;
    $('stamp').hidden = true;
    $('hint').hidden = true;
    $('scan').hidden = true;
    $('img-photo').removeAttribute('src');
    $('img-cam').removeAttribute('src');
    document.querySelectorAll('.sample').forEach((x) => x.classList.remove('picked'));
    panel('empty');
  }

  // ------------------------------------------------------------ kirim ke server
  async function send(url, fd, tebakan) {
    setError(''); scanning(true);
    const minDelay = new Promise((res) => setTimeout(res, 700)); // biar animasi scan sempat terlihat
    try {
      const res = await fetch(url, { method: 'POST', body: fd });
      const data = await res.json().catch(() => ({ error: 'Server tidak merespons dengan benar.' }));
      await minDelay;
      if (!res.ok) throw new Error(data.error || 'Gagal mengecek foto.');
      render(data, tebakan);
      addRecent(data);
      if (tebakan) updateScore(data, tebakan);
    } catch (e) { setError(e.message); panel(current ? 'result' : 'empty'); }
    scanning(false);
  }

  function checkFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) { setError('Filenya harus foto.'); return; }
    pendingSample = null;
    showPhoto(URL.createObjectURL(file));
    const fd = new FormData(); fd.append('foto', file);
    send(window.CEK.cek, fd);
  }

  // ------------------------------------------------------------ upload
  const drop = $('drop');
  drop.addEventListener('click', (e) => {
    if (!$('compare').hidden) return;  // foto sudah tampil: pakai tombol 'Cek foto lain'
    $('file').click();
  });
  $('file').addEventListener('change', (e) => { checkFile(e.target.files[0]); e.target.value = ''; });
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => checkFile(e.dataTransfer.files[0]));
  $('btn-again').addEventListener('click', reset);
  $('btn-upload2').addEventListener('click', () => $('file').click());
  $('slider').addEventListener('input', (e) => setSlider(e.target.value));

  // ------------------------------------------------------------ contoh + tebak-tebakan
  const guessBox = $('guess-mode');
  const SKEY = 'cekbuah-skor';
  const loadScore = () => JSON.parse(sessionStorage.getItem(SKEY) || '{"you":0,"model":0,"n":0}');

  function paintScore() {
    if (!$('score')) return;
    const s = loadScore();
    $('score').hidden = !guessBox.checked;
    $('sc-you').textContent = s.you; $('sc-model').textContent = s.model; $('sc-n').textContent = s.n;
  }
  function updateScore(r, tebakan) {
    const s = loadScore();
    s.n += 1;
    if (r.asli && tebakan === r.asli.quality) s.you += 1;
    if (r.benar) s.model += 1;
    sessionStorage.setItem(SKEY, JSON.stringify(s));
    paintScore();
  }

  if (guessBox) {
    guessBox.checked = localStorage.getItem('cekbuah-tebak') === '1';
    guessBox.addEventListener('change', () => { localStorage.setItem('cekbuah-tebak', guessBox.checked ? '1' : '0'); paintScore(); });
    $('sc-reset').addEventListener('click', () => { sessionStorage.removeItem(SKEY); paintScore(); });
    paintScore();
  }

  document.querySelectorAll('.sample').forEach((btn) => btn.addEventListener('click', () => {
    document.querySelectorAll('.sample').forEach((x) => x.classList.remove('picked'));
    btn.classList.add('picked');
    current = null;
    showPhoto(btn.querySelector('img').src);
    document.getElementById('cek').scrollIntoView({ behavior: 'smooth', block: 'start' });
    if (guessBox && guessBox.checked) {
      pendingSample = btn.dataset.path;
      panel('guess');
      return;
    }
    const fd = new FormData(); fd.append('path', btn.dataset.path);
    send(window.CEK.contoh, fd);
  }));

  document.querySelectorAll('.choice').forEach((b) => b.addEventListener('click', () => {
    if (!pendingSample) return;
    const fd = new FormData(); fd.append('path', pendingSample);
    pendingSample = null;
    send(window.CEK.contoh, fd, b.dataset.g);
  }));
})();
