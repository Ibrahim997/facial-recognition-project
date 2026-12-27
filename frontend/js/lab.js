'use strict';
const pages = {
  home: ['Dashboard', 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z'],
  image: [
    'Image',
    'M3 3h18v18H3z M3 17l5-5 4 4 4-5 5 5 M8 7h.1',
    'Choose a JPEG, PNG or WebP up to 10 MB.',
    'Analyse image',
  ],
  video: [
    'Video',
    'M2 5h13v14H2z M15 10l7-4v12l-7-4',
    'Choose a browser-compatible MP4 or WebM up to 80 MB, 120 seconds and 3,600 frames.',
    'Analyse video',
  ],
  webcam: [
    'Webcam',
    'M2 7h5l2-3h6l2 3h5v13H2z M16 13a4 4 0 1 0-8 0 4 4 0 1 0 8 0',
    'Allow camera access and face the light. Frames go to this local server only.',
    'Start camera',
  ],
  enrol: [
    'Enrolment',
    'M14 7a4 4 0 1 0-8 0 4 4 0 1 0 8 0 M2 21v-2q0-5 8-5t8 5v2 M17 8h6m-3-3v6',
  ],
  gallery: ['Gallery', 'M3 4h18v16H3z M12 4v16 M3 12h18'],
};

const el = id => document.getElementById(id);
const movie = el('movie'),
  photo = el('photo'),
  overlay = el('boxes');
let mode,
  generation = 0,
  stream,
  url,
  timeline,
  health,
  lastFrame,
  ticket = 0,
  thumbnails = [];

for (const [key, [label, path]] of Object.entries(pages)) {
  $('#menu').append(
    '<a href="#' +
      key +
      '"><svg width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" aria-hidden="true"><path d="' +
      path +
      '"/></svg>' +
      label +
      '</a>'
  );
}

function notice(message = '', bad = false) {
  $('#notice').text(message).toggleClass('bad', bad).prop('hidden', !message);
}

function busy(task = '') {
  $('#task').text(task);
  $('#busy').prop('hidden', !task);
  $('#run,#person button,#source,#skip,.remove').prop('disabled', !!task);
}

async function api(path, opts = {}) {
  const response = await fetch('/api/' + path, opts).catch(() => {
    throw Error('Local server unavailable. Start the server and try again.');
  });
  const data = await response.json();
  if (!response.ok)
    throw Error(
      typeof data.detail === 'string'
        ? data.detail
        : 'Check the selected files and input values.'
    );
  return data;
}

function item(target, title, detail, side) {
  const row = $('<div class="item">').appendTo(target);
  const caption = $('<div>').appendTo(row);
  $('<strong>').text(title).appendTo(caption);
  if (detail) $('<small>').text(detail).appendTo(caption);
  if (side) $('<span>').text(side).appendTo(row);
  return row;
}

async function refresh() {
  try {
    const h = await api('health');
    health = h;
    $('#status').text('Model online').addClass('ok');
    $('#model').text(h.dim + 'D');
    $('#device').text(h.device.toUpperCase() + ' · ' + h.model + ' · epoch ' + h.epoch);
    $('#count').text(h.gallery_size);
    $('#frames').text(h.inferences);
    $('#calls').text(h.requests + ' media requests since startup');
    $('#log,#report').empty();
    h.activity.forEach(r =>
      item('#log', r.kind, r.detail, new Date(r.time).toLocaleTimeString())
    );

    const v = h.verification;
    if (v) {
      item('#report', 'Accuracy', v.pairs + ' pairs', (100 * v.accuracy).toFixed(1) + '%');
      item('#report', 'ROC AUC', '', v.auc.toFixed(3));
    } else $('#report').text('Test results unavailable.');

    if (mode === 'gallery') {
      const people = await api('gallery');
      $('#galleryInfo').text(
        people.length +
          ' / 40 people enrolled' +
          (h.cutoff ? ' · Distance cutoff ' + h.cutoff.toFixed(3) : '')
      );
      $('#people').empty();
      for (const p of people) {
        const row = item('#people', p.name, p.samples + ' photos · ' + p.created + ' UTC');
        $('<button class="remove">Remove</button>')
          .appendTo(row)
          .click(async () => {
            if (!confirm('Remove ' + p.name + ' from this gallery?')) return;
            try {
              await api('gallery/' + p.id, { method: 'DELETE' });
              notice('Removed ' + p.name + '.');
              await refresh();
            } catch (e) {
              notice(e.message, true);
            }
          });
      }
    }
  } catch (e) {
    $('#status').text('Server offline').removeClass('ok');
  }
}

function stopMedia() {
  // Ignore late replies from the previous mode or camera session.
  generation++;
  cancelAnimationFrame(ticket);
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  timeline = null;
  lastFrame = -1;
  movie.pause();
  movie.srcObject = null;
  movie.removeAttribute('src');
  movie.load();
  photo.removeAttribute('src');
  if (url) URL.revokeObjectURL(url);
  url = null;
  $('#movie,#photo,#stop,#media').prop('hidden', true);
  $('#empty,#run').prop('hidden', false);
  $('#boxes').prop('width', 1);
  $('#speed,#seen').empty();
  $('#faces').text('Waiting for input');
  busy();
}

function route() {
  stopMedia();
  notice();
  const hash = location.hash.slice(1);
  mode = Object.hasOwn(pages, hash) ? hash : 'home';
  $('section').prop('hidden', true);
  $('nav a')
    .removeAttr('aria-current')
    .filter('[href="#' + mode + '"]')
    .attr('aria-current', 'page');
  if (['image', 'video', 'webcam'].includes(mode)) {
    $('#analysis').prop('hidden', false);
    $('#title').text(pages[mode][0] + ' recognition');
    $('#intro').text(pages[mode][2]);
    $('#run').text(pages[mode][3]);
    $('#step').prop('hidden', mode === 'image');
    $('#source')
      .val('')
      .prop('hidden', mode === 'webcam')
      .attr(
        'accept',
        mode === 'image' ? 'image/png,image/jpeg,image/webp' : 'video/mp4,video/webm'
      );
    movie.controls = mode === 'video';
  } else el(mode).hidden = false;
  refresh();
}

function draw(faces, w, h) {
  overlay.width = w;
  overlay.height = h;
  const ctx = overlay.getContext('2d'),
    size = Math.max(12, Math.round(w / 36));
  ctx.font = 'bold ' + size + 'px sans-serif';
  $('#faces').empty();
  if (!faces.length) $('#faces').text('No face found. Try a brighter, front-facing view.');
  for (const f of faces) {
    const [x, y, r, b] = f.box;
    const color = f.name === 'Unknown' ? '#ffbe79' : '#86f7ce';
    ctx.lineWidth = Math.max(2, w / 260);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, r - x, b - y);
    const width = Math.min(w, ctx.measureText(f.name).width + 12),
      left = Math.min(x, w - width),
      top = y > size + 9 ? y - size - 9 : y;
    ctx.fillStyle = color;
    ctx.fillRect(left, top, width, size + 9);
    ctx.fillStyle = '#122735';
    ctx.fillText(f.name, left + 6, top + size + 1, width - 12);
    item(
      '#faces',
      f.name,
      f.distance == null
        ? 'Gallery empty. Enrol someone first.'
        : 'Distance ' + f.distance.toFixed(3) + ' · cutoff ' + f.threshold.toFixed(3),
      f.similarity == null ? '' : f.similarity + '% similarity'
    );
  }
}

function renderVideo() {
  if (!timeline) return;
  const { timeline: rows, width, height } = timeline;
  // Seeking can move either way. Find the last result at or before playback time.
  let lo = 0,
    hi = rows.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].time <= movie.currentTime) lo = mid;
    else hi = mid;
  }
  if (lastFrame !== lo) {
    draw(rows[lo].faces, width, height);
    lastFrame = lo;
  }
}

function tick() {
  renderVideo();
  if (timeline && !movie.paused) ticket = requestAnimationFrame(tick);
}

movie.onplay = () => {
  cancelAnimationFrame(ticket);
  tick();
};
movie.onseeked = renderVideo;
movie.onerror = () => {
  if (movie.hasAttribute('src'))
    notice('Playback failed. Try a browser-compatible MP4 or WebM.', true);
};
photo.onerror = () => {
  if (photo.hasAttribute('src')) notice('This image could not be displayed.', true);
};

$('#source').change(function () {
  stopMedia();
  notice();
  const file = this.files[0];
  if (!file) return;
  url = URL.createObjectURL(file);
  const target = mode === 'image' ? photo : movie;
  target.src = url;
  target.hidden = false;
  el('media').hidden = false;
  el('empty').hidden = true;
});

async function camera(id) {
  if (!navigator.mediaDevices?.getUserMedia)
    throw Error('Camera unavailable. Use localhost and enable browser camera access.');
  const local = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  if (id !== generation) {
    local.getTracks().forEach(t => t.stop());
    return;
  }
  stream = local;
  movie.srcObject = stream;
  await movie.play();
  if (id !== generation) return;
  $('#movie,#media,#stop').prop('hidden', false);
  $('#empty,#run').prop('hidden', true);
  busy();
  $('#skip').prop('disabled', true);
  const snap = document.createElement('canvas'),
    session = crypto.randomUUID();
  const started = performance.now();
  let count = 0;

  // Wait for each reply before sending another frame.
  while (generation === id) {
    if (!local.active) throw Error('Camera disconnected. Reconnect it and start again.');
    snap.width = movie.videoWidth;
    snap.height = movie.videoHeight;
    snap.getContext('2d').drawImage(movie, 0, 0);

    const blob = await new Promise(resolve => snap.toBlob(resolve, 'image/jpeg', 0.86));
    if (generation !== id) return;

    const form = new FormData();
    form.append('file', blob, 'frame.jpg');
    const r = await api('live?session=' + session + '&skip=' + el('skip').value, {
      method: 'POST',
      body: form,
    });
    if (generation !== id) return;
    if (r.processed) draw(r.faces, r.width, r.height);
    $('#speed').text(
      ((++count * 1000) / (performance.now() - started)).toFixed(1) +
        ' sent FPS · ' +
        r.latency_ms +
        ' ms · ' +
        (r.processed ? 'analysed' : 'held')
    );
    await new Promise(resolve => setTimeout(resolve, 35));
  }
}

$('#run').click(async () => {
  const id = ++generation;
  notice();
  busy(mode === 'webcam' ? 'Requesting camera…' : 'Analysing ' + mode + '…');
  try {
    if (mode === 'webcam') {
      el('stop').hidden = false;
      await camera(id);
      return;
    }
    const file = el('source').files[0];
    if (!file) throw Error('Choose a file first.');
    const form = new FormData();
    form.append('file', file);
    const result = await api(mode + (mode === 'video' ? '?skip=' + el('skip').value : ''), {
      method: 'POST',
      body: form,
    });
    if (generation !== id) return;

    if (mode === 'image') {
      draw(result.faces, result.width, result.height);
      $('#speed').text(result.latency_ms + ' ms · ' + result.faces.length + ' face(s)');
    } else {
      timeline = result;
      lastFrame = -1;
      movie.currentTime = 0;
      renderVideo();
      $('#speed').text(
        result.processing_fps.toFixed(1) +
          ' processing FPS · ' +
          result.processed +
          ' / ' +
          result.frames +
          ' frames analysed'
      );
      $('#seen').text('In this clip · ' + (result.identities.join(', ') || 'No faces found'));
      await movie
        .play()
        .catch(() =>
          notice(
            movie.error
              ? 'Playback failed. Choose a browser-compatible MP4 or WebM.'
              : 'Press play to view the annotations.',
            !!movie.error
          )
        );
    }
  } catch (e) {
    if (generation !== id) return;
    if (mode === 'webcam') stopMedia();
    notice(
      e.name === 'NotAllowedError'
        ? 'Camera permission blocked. Allow camera access and try again.'
        : e.message,
      true
    );
  } finally {
    if (generation === id) busy();
  }
});

$('#stop').click(() => {
  stopMedia();
  notice('Camera stopped.');
});

function clearPhotos() {
  thumbnails.forEach(u => URL.revokeObjectURL(u));
  thumbnails = [];
  $('#thumbs').empty();
}

$('#photos').change(function () {
  clearPhotos();
  for (const f of Array.from(this.files).slice(0, 8)) {
    const u = URL.createObjectURL(f);
    thumbnails.push(u);
    $('<img alt="Enrolment preview">').attr('src', u).appendTo('#thumbs');
  }
});

$('#person').submit(async function (event) {
  event.preventDefault();
  const data = new FormData(this),
    id = generation;
  notice();
  busy('Checking photos…');
  try {
    const p = await api('enrol', { method: 'POST', body: data });
    this.reset();
    clearPhotos();
    if (id === generation)
      notice(
        p.name + ' enrolled from ' + p.samples + ' photos. You can now analyse a new image.'
      );
    refresh();
  } catch (e) {
    if (id === generation) notice(e.message, true);
  } finally {
    if (id === generation) busy();
  }
});

$('[data-go]').click(function () {
  location.hash = this.dataset.go;
});
window.addEventListener('hashchange', route);
window.addEventListener('pagehide', stopMedia);
route();
setInterval(() => {
  if (!document.hidden) refresh();
}, 12000);

// Decorative point cloud. The overlay on real media uses only server detections.
const art = el('mesh').getContext('2d');
art.translate(330, 267);
art.strokeStyle = '#78d2bc';
art.lineWidth = 3;
for (const x of [-1, 1])
  for (const y of [-1, 1]) {
    art.beginPath();
    art.moveTo(x * 158, y * 206);
    art.lineTo(x * 202, y * 206);
    art.lineTo(x * 202, y * 162);
    art.stroke();
  }
for (let j = -36; j <= 36; j++) {
  const t = j / 37,
    rad = Math.sqrt(1 - t * t);
  for (let k = -29; k <= 29; k++) {
    const angle = k * 0.052,
      a = Math.sin(angle) * rad;
    const bump = (x, y, s, r) => Math.exp(-((a - x) ** 2 / s + (t - y) ** 2 / r));
    const z =
      Math.cos(angle) * rad +
      0.31 * bump(0, 0.14, 0.025, 0.05) -
      0.16 * bump(Math.sign(a) * 0.38, -0.12, 0.052, 0.016) +
      0.09 * bump(0, 0.42, 0.09, 0.004);
    const x = 148 * (a * (1 - 0.15 * t) - 0.48 * z) + 34,
      y = 185 * t + z * 16;
    art.fillStyle = 'rgba(155,255,223,' + (0.16 + 0.67 * Math.max(0, z)) + ')';
    art.beginPath();
    art.arc(x, y, 1.12 + z * 0.85, 0, Math.PI * 2);
    art.fill();
  }
}
