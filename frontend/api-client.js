/* Replaces the browser approximation with the deployed OpenCV/LoFTR service. */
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
    el.className = kind || ''; el.textContent = message; log.appendChild(el);
  }
  function setProgress(index) {
    pipeline.forEach((step, i) => step.classList.toggle('done', i < index));
    pipeline[index]?.classList.add('active');
  }

  // Capture phase runs before the legacy browser-only handler. RIFT remains
  // available as its local illumination-robust demonstrator.
  run.addEventListener('click', async event => {
    const method = document.querySelector('input[name="matcher"]:checked')?.value;
    if (method === 'rift') return;
    event.stopImmediatePropagation();
    const reference = document.querySelector('#slotRef canvas');
    const target = document.querySelector('#slotTgt canvas');
    if (!reference || !target) return;
    run.disabled = true;
    log.innerHTML = '';
    stage.innerHTML = '<div class="placeholder">Uploading frames and running the deployed ' + method.toUpperCase() + ' matcher…</div>';
    metrics.style.display = 'none';
    setProgress(0);
    try {
      const form = new FormData();
      form.append('image0', await canvasBlob(reference), 'reference.jpg');
      form.append('image1', await canvasBlob(target), 'target.jpg');
      setProgress(1);
      const response = await fetch('/api/match?method=' + method + '&include_visualization=true', {method: 'POST', body: form});
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Matcher failed (' + response.status + ')');
      setProgress(2);
      const image = document.createElement('img');
      image.alt = 'Verified feature correspondences';
      image.style.cssText = 'display:block;width:100%;border:1px solid var(--line);border-radius:5px;background:#0e1114';
      image.src = 'data:image/jpeg;base64,' + result.visualization_jpeg_base64;
      stage.innerHTML = '';
      stage.appendChild(image);
      const caption = document.createElement('p');
      caption.className = 'stage-cap';
      caption.textContent = method.toUpperCase() + ' correspondences — green: MAGSAC inliers; red: rejected matches.';
      stage.appendChild(caption);
      setProgress(3);
      metrics.style.display = 'grid';
      metrics.innerHTML = '<div class="metric"><div class="v">' + result.total_matches + '</div><div class="l">feature matches</div></div>' +
        '<div class="metric"><div class="v">' + result.inlier_matches + '</div><div class="l">MAGSAC inliers</div></div>' +
        '<div class="metric"><div class="v">' + (result.inlier_ratio * 100).toFixed(1) + '%</div><div class="l">inlier ratio</div></div>' +
        '<div class="metric"><div class="v">' + (result.homography ? 'yes' : 'no') + '</div><div class="l">homography estimated</div></div>';
      line('Server result: ' + result.total_matches + ' correspondences, ' + result.inlier_matches + ' geometric inliers.', 'ok');
    } catch (error) {
      stage.innerHTML = '<div class="placeholder">The matching service could not complete this request.</div>';
      line(String(error.message || error), 'err');
    } finally {
      pipeline.forEach(step => step.classList.remove('active'));
      run.disabled = false;
    }
  }, true);
})();
