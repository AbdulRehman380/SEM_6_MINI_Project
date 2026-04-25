'use strict';

document.addEventListener('DOMContentLoaded', () => {

    // ─── View References ──────────────────────────────────────────
    const authView     = document.getElementById('auth-view');
    const locationView = document.getElementById('location-view');
    const dateView     = document.getElementById('date-view');
    const resultsView  = document.getElementById('results-view');
    const aboutView    = document.getElementById('about-view');
    const navActions   = document.getElementById('nav-actions');

    // ─── State ───────────────────────────────────────────────────
    let currentUsername     = null;
    let globalLeafletMap    = null;
    let mapMarker           = null;
    let currentPredData     = null;
    let rfChartInst         = null;
    let radarChartInst      = null;

    // ─────────────────────────────────────────────────────────────
    // UTILITIES
    // ─────────────────────────────────────────────────────────────
    function switchView(el) {
        document.querySelectorAll('.view').forEach(v => v.classList.remove('section-active'));
        el.classList.add('section-active');
        window.scrollTo({ top: 0, behavior: 'smooth' });
        if (el === resultsView && globalLeafletMap) {
            setTimeout(() => globalLeafletMap.invalidateSize(), 320);
        }
    }

    function showError(el, msg) {
        el.innerText = msg;
        el.style.display = 'block';
    }

    function hideMsg(el) {
        el.innerText = '';
        el.style.display = 'none';
    }

    function showSuccess(el, msg) {
        el.innerText = msg;
        el.style.display = 'block';
    }

    // ─────────────────────────────────────────────────────────────
    // AUTHENTICATION
    // ─────────────────────────────────────────────────────────────
    let isRegisterMode = false;

    const tabLogin       = document.getElementById('tab-login');
    const tabRegister    = document.getElementById('tab-register');
    const authSubmitBtn  = document.getElementById('auth-submit-btn');
    const authErrorMsg   = document.getElementById('auth-error-msg');
    const authSuccessMsg = document.getElementById('auth-success-msg');
    const extraLoginOpts = document.getElementById('extra-login-opts');
    const authBtnText    = authSubmitBtn.querySelector('.btn-text');
    const authLoader     = authSubmitBtn.querySelector('.loader');

    tabLogin.addEventListener('click', () => {
        isRegisterMode = false;
        tabLogin.classList.add('active');
        tabRegister.classList.remove('active');
        authBtnText.innerText = 'Login to Continue →';
        extraLoginOpts.style.display = 'flex';
        hideMsg(authErrorMsg);
        hideMsg(authSuccessMsg);
    });

    tabRegister.addEventListener('click', () => {
        isRegisterMode = true;
        tabRegister.classList.add('active');
        tabLogin.classList.remove('active');
        authBtnText.innerText = 'Create Account →';
        extraLoginOpts.style.display = 'none';
        hideMsg(authErrorMsg);
        hideMsg(authSuccessMsg);
    });

    document.getElementById('forgot-password').addEventListener('click', e => {
        e.preventDefault();
        alert('Password reset instructions have been sent to your email (Demo feature).');
    });

    document.getElementById('auth-form').addEventListener('submit', async e => {
        e.preventDefault();
        const username = document.getElementById('username').value.trim();
        const password = document.getElementById('password').value;

        if (!username || !password) {
            showError(authErrorMsg, 'Please fill in all fields.');
            return;
        }

        hideMsg(authErrorMsg);
        hideMsg(authSuccessMsg);
        authSubmitBtn.disabled = true;
        authBtnText.style.display = 'none';
        authLoader.style.display  = 'block';

        const endpoint = isRegisterMode ? '/api/register' : '/api/login';

        try {
            const res  = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username, password })
            });
            const data = await res.json();

            if (res.ok) {
                if (isRegisterMode) {
                    showSuccess(authSuccessMsg, data.message + ' You can now log in.');
                    setTimeout(() => tabLogin.click(), 1600);
                } else {
                    currentUsername = username;
                    buildNav(username);
                    switchView(locationView);
                }
            } else {
                showError(authErrorMsg, data.error || 'Authentication failed. Please try again.');
            }
        } catch {
            showError(authErrorMsg, 'Network error — please check your connection.');
        } finally {
            authSubmitBtn.disabled  = false;
            authBtnText.style.display = 'block';
            authLoader.style.display  = 'none';
        }
    });

    // Check existing session on load
    fetch('/api/check_auth')
        .then(r => r.json())
        .then(data => {
            if (data.logged_in) {
                currentUsername = data.user;
                buildNav(data.user);
                switchView(locationView);
            } else {
                switchView(authView);
            }
        })
        .catch(() => switchView(authView));

    // ─────────────────────────────────────────────────────────────
    // NAVIGATION
    // ─────────────────────────────────────────────────────────────
    function buildNav(username) {
        navActions.innerHTML = `
            <div class="nav-controls">
                <div class="nav-links">
                    <a class="nav-link active" data-target="location-view">Dashboard</a>
                    <a class="nav-link"        data-target="about-view">About</a>
                </div>
                <div class="user-badge">👤 ${escapeHtml(username)}</div>
                <button id="logout-btn" class="nav-logout-btn">Logout</button>
            </div>`;

        document.querySelectorAll('.nav-link').forEach(link => {
            link.addEventListener('click', () => {
                document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
                link.classList.add('active');
                switchView(link.getAttribute('data-target') === 'about-view' ? aboutView : locationView);
            });
        });

        document.getElementById('logout-btn').addEventListener('click', () => {
            fetch('/api/logout', { method: 'POST' }).then(() => window.location.reload());
        });
    }

    function escapeHtml(s) {
        return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    // ─────────────────────────────────────────────────────────────
    // LOCATION SELECTION
    // ─────────────────────────────────────────────────────────────
    const selContinent    = document.getElementById('sel-continent');
    const selCountry      = document.getElementById('sel-country');
    const selCity         = document.getElementById('sel-city');
    const countryList     = document.getElementById('country-list');
    const cityList        = document.getElementById('city-list');
    const locationErrMsg  = document.getElementById('location-error-msg');

    if (typeof locationData !== 'undefined') {
        Object.keys(locationData).sort().forEach(cont => {
            const opt = document.createElement('option');
            opt.value = cont; opt.textContent = cont;
            selContinent.appendChild(opt);
        });
    }

    selContinent.addEventListener('change', () => {
        const cont = selContinent.value;
        selCountry.value = ''; selCity.value = '';
        selCountry.disabled = !cont; selCity.disabled = true;
        countryList.innerHTML = ''; cityList.innerHTML = '';
        hideMsg(locationErrMsg);

        if (cont && locationData[cont]) {
            Object.keys(locationData[cont]).sort().forEach(c => {
                const o = document.createElement('option'); o.value = c;
                countryList.appendChild(o);
            });
        }
    });

    selCountry.addEventListener('input', () => {
        const cont = selContinent.value, country = selCountry.value;
        selCity.value = ''; cityList.innerHTML = '';
        hideMsg(locationErrMsg);

        if (cont && locationData[cont]?.[country]) {
            selCity.disabled = false;
            Object.keys(locationData[cont][country]).sort().forEach(city => {
                const o = document.createElement('option'); o.value = city;
                cityList.appendChild(o);
            });
        } else {
            selCity.disabled = true;
        }
    });

    document.getElementById('location-form').addEventListener('submit', e => {
        e.preventDefault();
        const cont    = selContinent.value;
        const country = selCountry.value;
        const city    = selCity.value;

        if (!cont || !locationData[cont]?.[country]?.[city]) {
            showError(locationErrMsg, 'Please select a valid Continent → Country → City combination.');
            return;
        }
        hideMsg(locationErrMsg);
        document.getElementById('summary-location').innerText = `${city}, ${country}`;
        switchView(dateView);
    });

    document.getElementById('back-to-loc').addEventListener('click', () => switchView(locationView));

    // ─────────────────────────────────────────────────────────────
    // PREDICTION
    // ─────────────────────────────────────────────────────────────
    const predictErrMsg = document.getElementById('predict-error-msg');
    const execBtn       = document.getElementById('exec-predict-btn');
    const execBtnText   = execBtn.querySelector('.btn-text');
    const execLoader    = execBtn.querySelector('.loader');

    document.getElementById('predict-form').addEventListener('submit', async e => {
        e.preventDefault();

        const year  = parseInt(document.getElementById('pred-year').value);
        const month = parseInt(document.getElementById('pred-month').value);
        const day   = parseInt(document.getElementById('pred-day').value);

        if (isNaN(year) || year < 1850 || year > 2100) {
            showError(predictErrMsg, 'Year must be between 1850 and 2100.'); return;
        }
        if (isNaN(month) || month < 1 || month > 12) {
            showError(predictErrMsg, 'Month must be between 1 and 12.'); return;
        }
        const maxDay = new Date(year, month, 0).getDate();
        if (isNaN(day) || day < 1 || day > maxDay) {
            showError(predictErrMsg, `Day must be between 1 and ${maxDay} for the selected month.`); return;
        }

        hideMsg(predictErrMsg);
        execBtn.disabled       = true;
        execBtnText.style.display = 'none';
        execLoader.style.display  = 'block';

        try {
            const cont    = selContinent.value;
            const country = selCountry.value;
            const city    = selCity.value;
            const coords  = locationData[cont][country][city];

            const res  = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ year, month, day, latitude: coords.lat, longitude: coords.lng })
            });
            const data = await res.json();

            if (res.ok) {
                currentPredData = data;
                const dateStr = `${year}-${String(month).padStart(2,'0')}-${String(day).padStart(2,'0')}`;
                renderResults(data, `${city}, ${country}`, coords, data.predicted_temp, dateStr);
                switchView(resultsView);
            } else {
                showError(predictErrMsg, data.error || 'Prediction failed. Please try again.');
            }
        } catch {
            showError(predictErrMsg, 'Network error — could not reach prediction engine.');
        } finally {
            execBtn.disabled       = false;
            execBtnText.style.display = 'block';
            execLoader.style.display  = 'none';
        }
    });

    document.getElementById('new-prediction-btn').addEventListener('click', () => switchView(locationView));

    // ─────────────────────────────────────────────────────────────
    // RESULT RENDERING
    // ─────────────────────────────────────────────────────────────
    function renderResults(data, locName, coords, predTemp, dateStr) {
        document.getElementById('res-loc-name').innerText     = locName;
        document.getElementById('res-loc-temp').innerText     = predTemp.toFixed(2) + ' °C';
        document.getElementById('res-date-display').innerText = 'Target: ' + dateStr;
        document.getElementById('res-confidence-badge').innerText = `± ${data.margin_error.toFixed(2)} °C confidence`;

        document.getElementById('res-actual-temp').innerText  = data.actual_current_temp.toFixed(2) + ' °C';
        document.getElementById('res-ai-temp').innerText      = predTemp.toFixed(2) + ' °C';
        document.getElementById('res-model-type').innerText   = data.model_type || 'RF+XGB Blend';
        document.getElementById('res-humidity').innerText     = data.recent_baseline_humidity.toFixed(1) + ' %';
        document.getElementById('res-margin').innerText       = '± ' + data.margin_error.toFixed(2) + ' °C';

        // New environmental telemetry cards
        const precip = data.recent_precipitation;
        const cloud  = data.recent_cloud_cover;
        const solar  = data.recent_solar_radiation;
        document.getElementById('res-precipitation').innerText  = precip  != null ? precip.toFixed(1)  + ' mm'    : '-- mm';
        document.getElementById('res-cloud-cover').innerText    = cloud   != null ? cloud.toFixed(0)   + ' %'     : '-- %';
        document.getElementById('res-solar-radiation').innerText = solar  != null ? solar.toFixed(1)   + ' MJ/m²' : '-- MJ/m²';

        // Metrics table
        document.getElementById('table-baseline-hum').innerText  = data.recent_baseline_humidity.toFixed(1) + ' %';
        document.getElementById('table-margin-error').innerText  = '± ' + data.margin_error.toFixed(2) + ' °C';
        document.getElementById('table-mae-rf').innerText        = (data.metrics.mae_rf  || 0).toFixed(2) + ' °C';
        document.getElementById('table-mae-xgb').innerText       = (data.metrics.mae_xgb || 0).toFixed(2) + ' °C';
        document.getElementById('table-mae-baseline').innerText  = data.metrics.mae.toFixed(2) + ' °C';
        document.getElementById('table-r2').innerText            = (data.metrics.r2_blend || 0).toFixed(4);
        document.getElementById('table-cv-mae').innerText        = (data.metrics.cv_mae  || 0).toFixed(2) + ' °C';

        initMap(coords.lat, coords.lng, locName, predTemp);

        if (data.target_dates && data.hybrid_forecast) {
            renderCharts(data.target_dates, data.hybrid_forecast, data.rf_baseline || [], data.xgb_forecast || []);
        }
    }

    // ─────────────────────────────────────────────────────────────
    // LEAFLET MAP
    // ─────────────────────────────────────────────────────────────
    function initMap(lat, lng, label, temp) {
        if (!globalLeafletMap) {
            globalLeafletMap = L.map('result-map', { zoomControl: false }).setView([lat, lng], 6);
            L.control.zoom({ position: 'bottomright' }).addTo(globalLeafletMap);
            L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
                attribution: '&copy; OpenStreetMap', subdomains: 'abcd', maxZoom: 19
            }).addTo(globalLeafletMap);
        } else {
            globalLeafletMap.setView([lat, lng], 6);
        }

        if (mapMarker) globalLeafletMap.removeLayer(mapMarker);

        const icon = L.divIcon({
            className: 'custom-pulse-icon',
            html: '<div class="pulse-dot"></div>',
            iconSize: [20, 20]
        });
        mapMarker = L.marker([lat, lng], { icon }).addTo(globalLeafletMap);

        L.popup({ offset: [0, -10] })
            .setLatLng([lat, lng])
            .setContent(`
                <div style="font-family:'Inter',sans-serif;min-width:160px">
                    <strong style="color:#1e90ff;font-size:1rem;">${escapeHtml(label)}</strong>
                    <hr style="border:0;border-top:1px solid rgba(255,255,255,.1);margin:7px 0">
                    <span>AI Forecast: <strong style="color:#2ecc71;font-size:1.1em">${temp.toFixed(2)} °C</strong></span>
                </div>`)
            .openOn(globalLeafletMap);
    }

    // ─────────────────────────────────────────────────────────────
    // CHARTS
    // ─────────────────────────────────────────────────────────────
    function renderCharts(labels, blendPreds, rfPreds, xgbPreds) {
        Chart.defaults.color       = '#8a96a3';
        Chart.defaults.font.family = "'Inter', sans-serif";

        // ── Line chart: Blend + RF + XGBoost ──────────────────────
        const ctxLine = document.getElementById('regressionChart').getContext('2d');
        if (rfChartInst) rfChartInst.destroy();

        const grad = ctxLine.createLinearGradient(0, 0, 0, 280);
        grad.addColorStop(0, 'rgba(30,144,255,.45)');
        grad.addColorStop(1, 'rgba(30,144,255,.02)');

        rfChartInst = new Chart(ctxLine, {
            type: 'line',
            data: {
                labels,
                datasets: [
                    {
                        label: 'RF+XGB Ensemble Blend',
                        data: blendPreds,
                        borderColor: '#1e90ff',
                        backgroundColor: grad,
                        borderWidth: 2.5,
                        tension: 0.4,
                        fill: true,
                        pointBackgroundColor: '#00d2ff',
                        pointRadius: 4,
                        pointHoverRadius: 6
                    },
                    {
                        label: 'Random Forest Only',
                        data: rfPreds,
                        borderColor: 'rgba(46,204,113,.7)',
                        borderDash: [5, 4],
                        borderWidth: 1.5,
                        tension: 0.4,
                        fill: false,
                        pointRadius: 3,
                        pointHoverRadius: 5
                    },
                    {
                        label: 'XGBoost Only',
                        data: xgbPreds,
                        borderColor: 'rgba(255,165,0,.7)',
                        borderDash: [3, 3],
                        borderWidth: 1.5,
                        tension: 0.4,
                        fill: false,
                        pointRadius: 0
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'top', labels: { usePointStyle: true, padding: 16 } },
                    tooltip: { mode: 'index', intersect: false }
                },
                scales: {
                    x: { grid: { color: 'rgba(255,255,255,.04)' } },
                    y: {
                        grid: { color: 'rgba(255,255,255,.04)' },
                        title: { display: true, text: 'Temperature (°C)', color: '#8a96a3' }
                    }
                }
            }
        });

        // ── Radar chart: RF vs XGB deviation ──────────────────────
        const ctxRadar = document.getElementById('distributionChart').getContext('2d');
        if (radarChartInst) radarChartInst.destroy();

        const diff = rfPreds.map((r, i) => Math.abs(r - (xgbPreds[i] || r)));

        radarChartInst = new Chart(ctxRadar, {
            type: 'radar',
            data: {
                labels,
                datasets: [{
                    label: 'RF vs XGB Deviation (°C)',
                    data: diff,
                    backgroundColor: 'rgba(30,144,255,.18)',
                    borderColor: '#00d2ff',
                    borderWidth: 2,
                    pointBackgroundColor: '#ffea00',
                    pointRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: 'top', labels: { usePointStyle: true } } },
                scales: {
                    r: {
                        grid:        { color: 'rgba(255,255,255,.08)' },
                        angleLines:  { color: 'rgba(255,255,255,.08)' },
                        ticks:       { display: false, backdropColor: 'transparent' },
                        pointLabels: { color: '#8a96a3', font: { size: 11 } }
                    }
                }
            }
        });
    }

    // ─────────────────────────────────────────────────────────────
    // CSV EXPORT
    // ─────────────────────────────────────────────────────────────
    document.getElementById('export-csv-btn').addEventListener('click', () => {
        if (!currentPredData) return;

        const loc  = document.getElementById('res-loc-name').innerText;
        const date = document.getElementById('res-date-display').innerText.replace('Target: ', '');

        let csv = 'data:text/csv;charset=utf-8,';
        csv += `Location,${loc}\n`;
        csv += `Target Date,${date}\n\n`;
        csv += 'Metric,Value\n';
        csv += `Predicted Temperature,${currentPredData.predicted_temp} °C\n`;
        csv += `Confidence Margin,± ${currentPredData.margin_error} °C\n`;
        csv += `Live Current Temp,${currentPredData.actual_current_temp} °C\n`;
        csv += `7-Day Baseline Temp,${currentPredData.recent_baseline_temp} °C\n`;
        csv += `7-Day Baseline Humidity,${currentPredData.recent_baseline_humidity} %\n`;
        csv += `7-Day Avg Rainfall,${currentPredData.recent_precipitation ?? '--'} mm\n`;
        csv += `7-Day Avg Cloud Cover,${currentPredData.recent_cloud_cover ?? '--'} %\n`;
        csv += `7-Day Avg Solar Radiation,${currentPredData.recent_solar_radiation ?? '--'} MJ/m²\n`;
        csv += `Blend Validation MAE,${currentPredData.metrics.mae} °C\n`;
        csv += `RF Holdout MAE,${currentPredData.metrics.mae_rf || '--'} °C\n`;
        csv += `XGBoost Holdout MAE,${currentPredData.metrics.mae_xgb || '--'} °C\n`;
        csv += `Ensemble R²,${currentPredData.metrics.r2_blend || '--'}\n`;
        csv += `CV MAE (5-fold),${currentPredData.metrics.cv_mae || '--'} °C\n`;

        if (currentPredData.target_dates) {
            csv += '\n7-Day Forecast\nDate,Blend (°C),RF Only (°C),XGBoost Only (°C)\n';
            currentPredData.target_dates.forEach((d, i) => {
                const blend = currentPredData.hybrid_forecast[i];
                const rf    = (currentPredData.rf_baseline    || [])[i] || '';
                const xgb   = (currentPredData.xgb_forecast   || [])[i] || '';
                csv += `${d},${blend},${rf},${xgb}\n`;
            });
        }

        const link = document.createElement('a');
        link.setAttribute('href', encodeURI(csv));
        link.setAttribute('download', `ClimateAI_${loc.replace(/[^a-z0-9]/gi, '_')}.csv`);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });

});
