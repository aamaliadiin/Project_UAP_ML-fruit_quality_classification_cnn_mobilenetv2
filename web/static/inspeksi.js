(function () {
  const QC = window.QC;
  const $ = (id) => document.getElementById(id);
  let rows = QC.rows.slice();          // terbaru di depan
  let current = rows[0] || null;
  let filter = 'all';

  const pct = (v) => (v * 100).toFixed(1).replace('.', ',') + '%';
  const STATUS = { layak: 'Layak jual', tidak_layak: 'Tidak layak', cek: 'Cek manual' };

  // ------------------------------------------------------------ tampilan hasil
  function show(r) {
    current = r;
    if (!r) { $('result').hidden = true; return; }
    $('result').hidden = false;
    $('r-img').src = r.img;
    $('r-cam').src = r.cam;
    const st = $('r-status');
    st.textContent = STATUS[r.status];
    st.className = 'badge big ' + r.status;
    $('r-no').textContent = 'No. ' + r.id + ' · ' + r.jam;
    $('r-buah').textContent = r.buah_teks;
    $('r-kelas').textContent = r.pred_kualitas === 'good' ? 'Baik (mulus, tidak busuk)' : 'Buruk (busuk / rusak)';
    $('r-conf').textContent = pct(r.keyakinan);
    $('r-meter').style.width = (r.keyakinan * 100) + '%';
    $('r-meter').className = r.status_sistem === 'cek' ? 'warn' : '';
    $('r-alasan-wrap').hidden = !r.alasan;
    $('r-alasan').textContent = r.alasan || '';
    $('r-label-wrap').hidden = !r.label_data_teks;
    if (r.label_data_teks) {
      $('r-label').innerHTML = '';
      $('r-label').append(r.label_data_teks + ' ');
      const tag = document.createElement('span');
      tag.className = 'tag ' + (r.benar ? 'ok' : 'bad');
      tag.textContent = r.benar ? 'sesuai' : 'tidak sesuai';
      $('r-label').append(tag);
    }
    const ol = $('r-top3'); ol.innerHTML = '';
    r.top3.forEach((t) => {
      const li = document.createElement('li');
      li.textContent = t.label + ' — ' + pct(t.p);
      ol.append(li);
    });
    $('r-catatan').value = r.catatan || '';
    let teks;
    if (r.status_akhir) teks = r.diubah_petugas ? 'Diubah petugas (sistem: ' + STATUS[r.status_sistem] + ')' : 'Dikonfirmasi petugas';
    else if (r.status_sistem === 'cek') teks = 'Sistem ragu. Periksa buahnya langsung, lalu pilih:';
    else teks = 'Sesuai? Ubah kalau penilaian Anda berbeda.';
    $('r-decide-text').textContent = teks;
    document.querySelectorAll('.decide [data-status]').forEach((b) => {
      b.classList.toggle('active', r.status_akhir === b.dataset.status);
    });
    renderQueue();
  }

  // ------------------------------------------------------------ daftar di samping
  function renderQueue() {
    const ul = $('queue'); ul.innerHTML = '';
    const list = rows.filter((r) => filter === 'all' || r.status === filter);
    list.forEach((r) => {
      const li = document.createElement('li');
      li.className = (current && current.id === r.id) ? 'sel' : '';
      li.innerHTML = '<img alt=""><div class="q-main"><strong></strong><small class="muted"></small></div><span class="badge"></span>';
      li.querySelector('img').src = r.img;
      li.querySelector('strong').textContent = r.buah_teks;
      li.querySelector('small').textContent = 'No. ' + r.id + ' · ' + r.jam + ' · ' + pct(r.keyakinan);
      const b = li.querySelector('.badge');
      b.textContent = STATUS[r.status]; b.className = 'badge ' + r.status;
      li.addEventListener('click', () => show(r));
      ul.append(li);
    });
    $('queue-empty').hidden = rows.length > 0;
    updateTally();
  }

  function updateTally() {
    const c = { total: rows.length, layak: 0, tidak_layak: 0, cek: 0 };
    rows.forEach((r) => c[r.status]++);
    const dec = c.layak + c.tidak_layak;
    c.reject = dec ? pct(c.tidak_layak / dec) : '-';
    document.querySelectorAll('#tally [data-k]').forEach((el) => { el.textContent = c[el.dataset.k]; });
  }

  document.querySelectorAll('.queue-filter .chip').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.queue-filter .chip').forEach((x) => x.classList.remove('on'));
      b.classList.add('on'); filter = b.dataset.f; renderQueue();
    });
  });

  // ------------------------------------------------------------ kirim foto
  function setError(msg) { const e = $('err'); if (!e) return; e.hidden = !msg; e.textContent = msg || ''; }

  async function post(url, form) {
    const res = await fetch(url, { method: 'POST', body: form });
    const data = await res.json().catch(() => ({ error: 'Server tidak merespons dengan benar.' }));
    if (!res.ok) throw new Error(data.error || 'Gagal memproses.');
    return data;
  }

  function progress(done, total) {
    const p = $('progress'); if (!p) return;
    p.hidden = done >= total;
    p.querySelector('.bar').style.width = (total ? done / total * 100 : 0) + '%';
    p.querySelector('span').textContent = 'Memeriksa ' + Math.min(done + 1, total) + ' dari ' + total + '…';
  }

  async function handleFiles(files) {
    files = Array.from(files).filter((f) => f.type.startsWith('image/'));
    if (!files.length) return;
    setError('');
    for (let i = 0; i < files.length; i++) {
      progress(i, files.length);
      const fd = new FormData();
      fd.append('lot_id', QC.lotId); fd.append('foto', files[i]);
      try {
        const r = await post(QC.urls.periksa, fd);
        rows.unshift(r); show(r);
      } catch (e) { setError(files[i].name + ': ' + e.message); }
    }
    progress(files.length, files.length);
  }

  const drop = $('drop');
  if (drop) {
    $('btn-file').addEventListener('click', () => $('file').click());
    $('btn-cam').addEventListener('click', () => $('cam').click());
    $('file').addEventListener('change', (e) => { handleFiles(e.target.files); e.target.value = ''; });
    $('cam').addEventListener('change', (e) => { handleFiles(e.target.files); e.target.value = ''; });
    ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
    drop.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));
    const demo = $('btn-demo');
    if (demo) demo.addEventListener('click', async () => {
      demo.disabled = true; setError('');
      const fd = new FormData(); fd.append('lot_id', QC.lotId);
      try { const r = await post(QC.urls.sampel, fd); rows.unshift(r); show(r); }
      catch (e) { setError(e.message); }
      demo.disabled = false;
    });
  }

  // ------------------------------------------------------------ keputusan petugas
  async function decide(status) {
    if (!current) return;
    const fd = new FormData();
    fd.append('status', status); fd.append('catatan', $('r-catatan').value);
    try {
      const r = await post(QC.urls.putuskan.replace('ID', current.id), fd);
      const i = rows.findIndex((x) => x.id === r.id);
      rows[i] = r;
      // lanjut ke buah berikutnya yang masih menunggu keputusan
      const next = rows.find((x) => x.status === 'cek');
      show(next && current.status_sistem === 'cek' ? next : r);
    } catch (e) { setError(e.message); }
  }
  document.querySelectorAll('.decide [data-status]').forEach((b) => b.addEventListener('click', () => decide(b.dataset.status)));

  document.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) return;
    if (e.key === 'l' || e.key === 'L') decide('layak');
    if (e.key === 't' || e.key === 'T') decide('tidak_layak');
  });

  show(current);
})();
