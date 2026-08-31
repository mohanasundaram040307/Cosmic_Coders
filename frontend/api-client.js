/* Routes SIFT and LoFTR selections to the deployed registration service. */
(function () {
  const run = document.getElementById('btnRun');
  const stage = document.getElementById('stageArea');
  const metrics = document.getElementById('metricsGrid');
  const log = document.getElementById('log');
  const pipeline = document.querySelectorAll('.pstep');

  function canvasBlob(canvas) {
    return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not encode frame')), 'image/jpeg', 0.95));
  }
  function line(message, kind) {
    const el = document.createElement('div');
    el.className = kind || '';
    el.textContent = message;
    log.appendChild(el);
  }
  function setProgress(index) {
    pipeline.forEach((step, i) => {
      step.classList.toggle('done', i < index);
      step.classList.toggle('active', i === index);
    });
  }
  function winnerOf(runs) {
    return [...runs].sort((a, b) => b.inlier_ratio - a.inlier_ratio || b.inlier_matches - a.inlier_matches)[0];
  }

  // This capture handler runs before the legacy local RIFT demonstrator.
  // RIFT remains a transparent browser-only fallback; SIFT/LoFTR are real API calls.
  run.addEventListener('click', async event => {
    const method = document.querySelector('input[name="matcher"]:checked')?.value;
    if (method === 'rift') return;
    event.stopImmediatePropagation();
    const reference = document.querySelector('#slotRef canvas');
    const target = document.querySelector('#slotTgt canvas');
    if (!reference || !target) return;

    run.disabled = true;
    log.innerHTML = '';
    stage.innerHTML = '<div class="placeholder">Uploading frames and running the deployed matcher...</div>';
    metrics.style.display = 'none';
    setProgress(0);
    try {
      const form = new FormData();
      form.append('image0', await canvasBlob(reference), 'reference.jpg');
      form.append('image1', await canvasBlob(target), 'target.jpg');
      setProgress(1);
      const response = await fetch('/api/match?method=' + method + '&include_visualization=true', {method: 'POST', body: form});
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'Matcher failed (' + response.status + ')');

      const runs = method === 'all' ? payload.results : [payload];
      const winner = winnerOf(runs);
      setProgress(2);
      const image = document.createElement('img');
      image.alt = 'Verified feature correspondences';
      image.style.cssText = 'display:block;width:100%;border:1px solid var(--line);border-radius:5px;background:#0e1114';
      image.src = 'data:image/jpeg;base64,' + winner.visualization_jpeg_base64;
      stage.innerHTML = '';
      stage.appendChild(image);
      const caption = document.createElement('p');
      caption.className = 'stage-cap';
      caption.textContent = (method === 'all' ? 'Bake-off winner: ' : '') + winner.method.toUpperCase() + ' - green: MAGSAC inliers; red: rejected matches.';
      stage.appendChild(caption);

      setProgress(3);
      metrics.style.display = 'grid';
      const gsd = document.getElementById('pGsd').value;
      metrics.innerHTML = runs.map(item => '<div class="metric"><div class="v">' + item.method.toUpperCase() + '</div><div class="l">' + item.total_matches + ' raw / ' + item.inlier_matches + ' inliers / ' + (item.inlier_ratio * 100).toFixed(1) + '% retained</div></div>').join('') +
        (gsd ? '<div class="metric"><div class="v">' + gsd + '</div><div class="l">ground sample distance (m/px)</div></div>' : '');
      line('Server results: ' + runs.map(item => item.method.toUpperCase() + ' ' + item.inlier_matches + '/' + item.total_matches).join(' | ') + '. Winner: ' + winner.method.toUpperCase() + '.', 'ok');
    } catch (error) {
      stage.innerHTML = '<div class="placeholder">The matching service could not complete this request.</div>';
      line(String(error.message || error), 'err');
    } finally {
      pipeline.forEach(step => step.classList.remove('active'));
      run.disabled = false;
    }
  }, true);
})();
