/* ────────────────────────────────────────────────────────────────
   script.js  —  XAI House Price Prediction
──────────────────────────────────────────────────────────────── */

document.addEventListener('DOMContentLoaded', () => {

    // ── DOM refs ────────────────────────────────────────────────
    const form        = document.getElementById('prediction-form');
    const submitBtn   = document.getElementById('submit-btn');
    const priceEl     = document.getElementById('price-result');
    const rangeEl     = document.getElementById('price-range-text');
    const limeEl      = document.getElementById('explanation-bars');
    const shapEl      = document.getElementById('shap-bars');
    const tooltipEl   = document.getElementById('tooltip-popup');
    const modelBadge  = document.getElementById('active-model-name');
    const modelCards  = document.querySelectorAll('.model-card');
    const themeToggle = document.getElementById('theme-toggle');

    // ── Theme toggle (dark / light) ──────────────────────────────
    const THEME_KEY = 'xai-theme';
    const savedTheme = localStorage.getItem(THEME_KEY) || 'dark';
    applyTheme(savedTheme);

    themeToggle && themeToggle.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme') || 'dark';
        const next = current === 'dark' ? 'light' : 'dark';
        applyTheme(next);
        localStorage.setItem(THEME_KEY, next);
    });

    function applyTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        if (themeToggle) themeToggle.textContent = theme === 'dark' ? '🌙' : '☀️';
    }

    // ── Active model state ───────────────────────────────────────
    let selectedModel = 'XGBoost';  // default
    let predictSeq    = 0;

    function setModelSelection(modelName) {
        selectedModel = modelName;
        modelCards.forEach(c => c.classList.toggle('active', c.dataset.model === modelName));
        if (modelBadge) modelBadge.textContent = modelName;
    }

    // ── Slider live-update ──────────────────────────────────────
    // Integer sliders: RM (rooms), AGE, RAD, ZN, TAX
    // Float sliders  : DIS, CRIM, NOX, INDUS, LSTAT, PTRATIO, B
    const sliders = ['RM','AGE','DIS','RAD','CRIM','NOX','INDUS','LSTAT','TAX','PTRATIO','ZN','B'];

    sliders.forEach(id => {
        const slider   = document.getElementById(id);
        const valSpan  = document.getElementById('val-' + id);
        const hiddenIn = document.getElementById(id + '-num');
        if (!slider) return;

        function update() {
            let v = parseFloat(slider.value);

            // Integer-only features — snap to whole number (rooms, indices, %, tax band)
            const integerFeatures = ['RM', 'AGE', 'RAD', 'ZN', 'TAX'];
            if (integerFeatures.includes(id)) {
                v = Math.round(v);
                slider.value = String(v);
            }

            if (valSpan) valSpan.textContent = v;
            if (hiddenIn) hiddenIn.value = v;

            // CSS gradient fill
            const min = parseFloat(slider.min);
            const max = parseFloat(slider.max);
            const pct = ((v - min) / (max - min)) * 100;
            slider.style.setProperty('--pct', pct + '%');

            // Danger sliders use red→green colour
            if (slider.classList.contains('slider-danger')) {
                slider.style.background =
                    `linear-gradient(to right, #10d9a0 0%, #10d9a0 ${pct}%, rgba(255,255,255,0.08) ${pct}%)`;
            }
        }
        slider.addEventListener('input', update);
        update(); // init
    });

    // CHAS toggle
    const chasCb    = document.getElementById('CHAS');
    const chasLabel = document.getElementById('chas-label');
    if (chasCb) {
        chasCb.addEventListener('change', () => {
            chasLabel.textContent = chasCb.checked ? 'Yes' : 'No';
        });
    }

    // ── Tooltip system ──────────────────────────────────────────
    document.querySelectorAll('.tooltip-btn').forEach(btn => {
        btn.addEventListener('mouseenter', (e) => {
            tooltipEl.textContent = btn.dataset.tip;
            tooltipEl.classList.add('visible');
            positionTooltip(e);
        });
        btn.addEventListener('mousemove', positionTooltip);
        btn.addEventListener('mouseleave', () => tooltipEl.classList.remove('visible'));
    });

    function positionTooltip(e) {
        const x = e.clientX, y = e.clientY;
        let tx = x + 14, ty = y - 10;
        if (tx + 270 > window.innerWidth)  tx = x - 274;
        if (ty + 140 > window.innerHeight) ty = y - 140;
        tooltipEl.style.left = tx + 'px';
        tooltipEl.style.top  = ty + 'px';
    }

    // ── Load model metrics on page load ─────────────────────────
    const metricsBody = document.getElementById('metrics-tbody');
    if (metricsBody) {
        fetch('/metrics')
            .then(r => r.json())
            .then(data => renderMetrics(data))
            .catch(() => {
                metricsBody.innerHTML =
                    '<tr><td colspan="4" class="loading-row">Could not load metrics.</td></tr>';
            });
    }

    function renderMetrics(data) {
        const tbody  = document.getElementById('metrics-tbody');
        const order  = ['XGBoost', 'Random Forest', 'Linear Regression', 'Neural Network'];
        let bestR2   = -Infinity, bestKey = '';
        order.forEach(k => { if (data[k] && data[k].r2 > bestR2) { bestR2 = data[k].r2; bestKey = k; } });



        tbody.innerHTML = '';
        order.forEach(name => {
            const m = data[name];
            if (!m) return;
            const isChamp = (name === bestKey);
            const barW    = Math.round(m.r2 * 90);
            const tr = document.createElement('tr');
            if (isChamp) tr.className = 'champion-row';
            tr.innerHTML = `
                <td>${name}</td>
                <td>${m.r2.toFixed(3)}<span class="r2-bar" style="width:${barW}px"></span></td>
                <td>$${(m.rmse * 1000).toFixed(0)}</td>
                <td>$${(m.mae  * 1000).toFixed(0)}</td>
            `;
            tbody.appendChild(tr);


        });
    }

    // ── Animated counter ────────────────────────────────────────
    function animateCounter(el, from, to, ms = 1200) {
        let start = null;
        const step = (ts) => {
            if (!start) start = ts;
            const p = Math.min((ts - start) / ms, 1);
            const ease = p < 0.5 ? 2*p*p : -1+(4-2*p)*p;
            el.textContent = Math.floor(ease * (to - from) + from).toLocaleString('en-US');
            if (p < 1) requestAnimationFrame(step);
            else el.textContent = to.toLocaleString('en-US');
        };
        requestAnimationFrame(step);
    }

    // ── Build form payload ───────────────────────────────────────
    function buildPayload() {
        const payload = {};
        const integerFeatures = ['RM', 'AGE', 'RAD', 'ZN', 'TAX'];
        sliders.forEach(id => {
            const el = document.getElementById(id);
            if (el) {
                let v = parseFloat(el.value);
                if (integerFeatures.includes(id)) v = Math.round(v);
                payload[id] = v;
            }
        });
        payload['CHAS'] = (chasCb && chasCb.checked) ? 1.0 : 0.0;
        payload['model'] = selectedModel;  // send chosen model to backend
        return payload;
    }

    // ── Render LIME / SHAP bars (same layout) ───────────────────
    function renderExplanationBars(container, items) {
        if (!container) return;
        container.innerHTML = '';
        if (!items || items.length === 0) {
            container.innerHTML = '<div class="lime-placeholder"><div class="lime-placeholder-icon">⚠️</div><p>Could not retrieve explanation data.</p></div>';
            return;
        }
        items.forEach((item, i) => {
            const row = document.createElement('div');
            row.className = 'lime-item';
            row.style.animationDelay = `${i * 0.07}s`;

            const barW = Math.min(item.bar_pct || 50, 96);
            const sign = item.effect === 'positive' ? '+' : '';

            row.innerHTML = `
                <div class="lime-feat-name">${item.feature}</div>
                <div class="lime-bar-track">
                    <div class="lime-bar-fill ${item.effect}" style="width:0" data-w="${barW}"></div>
                </div>
                <div class="lime-weight ${item.effect}">${sign}${item.value}</div>
            `;
            container.appendChild(row);

            setTimeout(() => {
                const bar = row.querySelector('.lime-bar-fill');
                if (bar) bar.style.width = barW + '%';
            }, 60 + i * 70);
        });
    }

    function renderLIME(items) {
        renderExplanationBars(limeEl, items);
    }

    function renderSHAP(items) {
        renderExplanationBars(shapEl, items);
    }

    function setExplainLoading() {
        const html = '<div class="lime-placeholder"><div class="lime-placeholder-icon">⏳</div><p>Computing LIME &amp; SHAP…</p></div>';
        if (limeEl) limeEl.innerHTML = html;
        if (shapEl) shapEl.innerHTML = html;
    }


    async function executePrediction(options = {}) {
        const fromModelCard = options.fromModelCard === true;
        const reqId = ++predictSeq;

        if (!fromModelCard && submitBtn) {
            submitBtn.classList.add('loading');
            submitBtn.disabled = true;
        }
        modelCards.forEach(c => { c.classList.add('predicting'); c.setAttribute('aria-busy', 'true'); });

        setExplainLoading();

        const payload = buildPayload();

        try {
            const res = await fetch('/predict', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify(payload),
            });
            const result = await res.json();

            if (reqId !== predictSeq) return;

            if (result.error) {
                const errHtml = `<div class="lime-placeholder"><p>Error: ${result.error}</p></div>`;
                if (limeEl) limeEl.innerHTML = errHtml;
                if (shapEl) shapEl.innerHTML = errHtml;
                return;
            }

            const prev = parseFloat(String(priceEl.textContent).replace(/,/g, '')) || 0;
            animateCounter(priceEl, prev, result.prediction, 1300);

            const lo = Math.round(result.prediction * 0.92).toLocaleString('en-US');
            const hi = Math.round(result.prediction * 1.08).toLocaleString('en-US');
            rangeEl.textContent = `Estimated range: $${lo} – $${hi}`;

            if (result.model_name) setModelSelection(result.model_name);

            renderLIME(result.explanation);
            renderSHAP(result.shap_explanation || []);

        } catch (err) {
            console.error(err);
            if (reqId === predictSeq) {
                const fail = '<div class="lime-placeholder"><p>Could not connect to server.</p></div>';
                if (limeEl) limeEl.innerHTML = fail;
                if (shapEl) shapEl.innerHTML = fail;
            }
        } finally {
            if (reqId !== predictSeq) return;
            if (submitBtn) {
                submitBtn.classList.remove('loading');
                submitBtn.disabled = false;
            }
            modelCards.forEach(c => { c.classList.remove('predicting'); c.removeAttribute('aria-busy'); });
        }
    }

    // ── Model card: pick model and run prediction (same payload, new model) ───
    modelCards.forEach(card => {
        card.setAttribute('role', 'button');
        card.setAttribute('tabindex', '0');
        card.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                card.click();
            }
        });
        card.addEventListener('click', () => {
            if (card.classList.contains('active') && priceEl.textContent !== '–') return;
            setModelSelection(card.dataset.model);
            executePrediction({ fromModelCard: true });
        });
    });

    // ── FORM SUBMIT ──────────────────────────────────────────────
    if (form) {
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            executePrediction({ fromModelCard: false });
        });
    }

    // ── Image Lightbox / Zoom ──────────────────────────────────
    const modal = document.createElement('div');
    modal.id = 'img-modal';
    modal.className = 'modal';
    modal.innerHTML = `
        <span class="close-modal">&times;</span>
        <img class="modal-content" id="modal-img">
        <div id="modal-caption"></div>
    `;
    document.body.appendChild(modal);

    const modalImg = document.getElementById('modal-img');
    const captionText = document.getElementById('modal-caption');

    document.addEventListener('click', (e) => {
        if (e.target.tagName === 'IMG' && (e.target.classList.contains('plot-img') || e.target.classList.contains('cell-output-img'))) {
            modal.style.display = "block";
            modalImg.src = e.target.src;
            captionText.innerHTML = e.target.alt || "Project Visualization";
            document.body.style.overflow = 'hidden'; // prevent scroll
        }
    });

    modal.onclick = function(e) {
        if (e.target !== modalImg) {
            modal.style.display = "none";
            document.body.style.overflow = 'auto';
        }
    }

});
