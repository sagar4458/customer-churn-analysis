/* ── Toast ───────────────────────────────────────────────────── */

function showToast(msg, type = 'info', duration = 3500) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.getElementById('toast-container').appendChild(el);
  setTimeout(() => el.remove(), duration);
}


/* ── Navigation ─────────────────────────────────────────────── */

const VIEW_META = {
  predict:  { title: 'Customer Risk Predictor',   sub: 'Enter customer details to receive a churn probability score with factor attribution', showDemo: true  },
  batch:    { title: 'Batch CSV Analysis',         sub: 'Upload a CSV file to score multiple customers at once',                             showDemo: false },
  insights: { title: 'Model Insights',             sub: 'Feature importance and performance metrics from the trained XGBoost model',        showDemo: false },
};

document.querySelectorAll('.nav-links li').forEach(li => {
  li.addEventListener('click', () => {
    const view = li.dataset.view;
    document.querySelectorAll('.nav-links li').forEach(l => l.classList.remove('active'));
    li.classList.add('active');
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.getElementById(`view-${view}`).classList.add('active');
    document.getElementById('view-title').textContent = VIEW_META[view].title;
    document.getElementById('view-sub').textContent   = VIEW_META[view].sub;
    const demoBtn = document.getElementById('demo-btn');
    if (demoBtn) demoBtn.style.display = VIEW_META[view].showDemo ? 'flex' : 'none';
    if (view === 'insights') loadInsights();
  });
});


/* ── Metadata ───────────────────────────────────────────────── */

async function loadMeta() {
  try {
    const d = await fetch('/api/metadata').then(r => r.json());
    document.getElementById('meta-auc').textContent = `AUC ${d.roc_auc}`;
    document.getElementById('meta-cv').textContent  = `CV ${d.cv_roc_auc_mean}`;
    window._meta = d;
  } catch { /* server not ready yet */ }
}
loadMeta();


/* ── Toggle labels ──────────────────────────────────────────── */

document.querySelectorAll('.toggle input').forEach(inp => {
  inp.addEventListener('change', () => {
    const lbl = document.getElementById(`${inp.id}_lbl`);
    if (lbl) lbl.textContent = inp.checked ? 'Yes' : 'No';
  });
});


/* ── Slider ─────────────────────────────────────────────────── */

function updateSlider(el) {
  const valEl = document.getElementById(`${el.id}_val`);
  if (valEl) valEl.textContent = el.value;
}


/* ── Accordion ──────────────────────────────────────────────── */

function toggleSection(header) {
  header.closest('.form-section').classList.toggle('collapsed');
}


/* ── Demo Profile ───────────────────────────────────────────── */

// A textbook high-risk customer: Fiber optic, month-to-month, new, high bill
const DEMO_PROFILE = {
  tenure_months:    3,
  monthly_charges:  95.50,
  total_charges:    286.50,
  senior_citizen:   false,
  partner:          false,
  dependents:       false,
  phone_service:    true,
  multiple_lines:   true,
  internet_service: 'Fiber optic',
  online_security:  false,
  online_backup:    false,
  device_protection:false,
  tech_support:     false,
  streaming_tv:     true,
  streaming_movies: true,
  contract:         'Month-to-month',
  paperless_billing:true,
  payment_method:   'Electronic check',
};

function loadDemo() {
  const p = DEMO_PROFILE;
  // Slider
  const tenureEl = document.getElementById('tenure_months');
  tenureEl.value = p.tenure_months;
  updateSlider(tenureEl);
  // Numbers
  document.getElementById('monthly_charges').value = p.monthly_charges;
  document.getElementById('total_charges').value   = p.total_charges;
  // Selects
  document.getElementById('internet_service').value = p.internet_service;
  document.getElementById('contract').value         = p.contract;
  document.getElementById('payment_method').value   = p.payment_method;
  // Checkboxes
  const bools = ['senior_citizen','partner','dependents','phone_service','multiple_lines',
                 'online_security','online_backup','device_protection','tech_support',
                 'streaming_tv','streaming_movies','paperless_billing'];
  bools.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.checked = !!p[id];
    const lbl = document.getElementById(`${id}_lbl`);
    if (lbl) lbl.textContent = el.checked ? 'Yes' : 'No';
  });
  // Expand all sections
  document.querySelectorAll('.form-section').forEach(s => s.classList.remove('collapsed'));
  showToast('Demo profile loaded — high-risk customer', 'info');
}


/* ── Validation ─────────────────────────────────────────────── */

function validateForm() {
  const monthly = parseFloat(document.getElementById('monthly_charges').value);
  const total   = parseFloat(document.getElementById('total_charges').value);
  const tenure  = parseInt(document.getElementById('tenure_months').value);

  if (isNaN(monthly) || monthly < 0) { showToast('Monthly charges must be a positive number', 'error'); return false; }
  if (isNaN(total)   || total < 0)   { showToast('Total charges must be a positive number', 'error'); return false; }
  if (isNaN(tenure)  || tenure < 1)  { showToast('Tenure must be at least 1 month', 'error'); return false; }
  if (total < monthly && tenure > 1) { showToast('Total charges seem low for this tenure — please check', 'info'); }
  return true;
}


/* ── Form data ──────────────────────────────────────────────── */

function getFormData() {
  const bool = id => document.getElementById(id).checked ? 1 : 0;
  const val  = id => document.getElementById(id).value;
  return {
    customer_id:        'UI-PRED',
    tenure_months:      parseInt(val('tenure_months')),
    senior_citizen:     bool('senior_citizen'),
    partner:            bool('partner'),
    dependents:         bool('dependents'),
    phone_service:      bool('phone_service'),
    multiple_lines:     bool('multiple_lines'),
    internet_service:   val('internet_service'),
    online_security:    bool('online_security'),
    online_backup:      bool('online_backup'),
    device_protection:  bool('device_protection'),
    tech_support:       bool('tech_support'),
    streaming_tv:       bool('streaming_tv'),
    streaming_movies:   bool('streaming_movies'),
    contract:           val('contract'),
    paperless_billing:  bool('paperless_billing'),
    payment_method:     val('payment_method'),
    monthly_charges:    parseFloat(val('monthly_charges')),
    total_charges:      parseFloat(val('total_charges')),
  };
}


/* ── Single Predict ─────────────────────────────────────────── */

async function runPredict() {
  if (!validateForm()) return;

  const btn = document.getElementById('predict-btn');
  btn.disabled = true;

  document.getElementById('result-empty').style.display   = 'none';
  document.getElementById('result-content').style.display = 'none';
  document.getElementById('result-loading').style.display = 'flex';

  try {
    const resp = await fetch('/api/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(getFormData()),
    });
    if (!resp.ok) throw new Error(`Server error ${resp.status}`);
    const data = await resp.json();
    renderResult(data);
  } catch (e) {
    showToast('Prediction failed — is the server running?', 'error');
    document.getElementById('result-empty').style.display = 'flex';
  } finally {
    document.getElementById('result-loading').style.display = 'none';
    btn.disabled = false;
  }
}

function renderResult(data) {
  const { churn_probability: prob, risk_tier: tier, top_drivers: drivers } = data;
  const pct  = Math.round(prob * 100);
  const circ = 251;

  // Gauge (scaled to half-circle arc)
  const fill   = document.getElementById('gauge-fill');
  const offset = circ - (pct / 100) * circ;
  fill.style.strokeDashoffset = offset;
  fill.style.stroke = tier === 'High' ? '#f87171' : tier === 'Medium' ? '#fbbf24' : '#34d399';
  document.getElementById('gauge-pct').textContent = `${pct}%`;

  // Badge
  const badge = document.getElementById('risk-badge');
  badge.textContent = `${tier} Risk`;
  badge.className   = `risk-badge ${tier}`;

  // Probability context sentence
  const ctx = document.getElementById('prob-context');
  ctx.textContent = pct >= 70
    ? `This customer has a strong ${pct}% probability of churning within the next billing cycle.`
    : pct >= 40
    ? `Moderate churn signal detected at ${pct}%. Worth monitoring over the next 30 days.`
    : `Low churn risk at ${pct}%. Customer appears stable and satisfied.`;

  // SHAP bars
  const maxShap  = Math.max(...drivers.map(d => Math.abs(d.shap)), 0.0001);
  const shapCont = document.getElementById('shap-bars');
  shapCont.innerHTML = drivers.map(d => {
    const width = (Math.abs(d.shap) / maxShap) * 100;
    const cls   = d.shap > 0 ? 'pos' : 'neg';
    const arrow = d.shap > 0 ? '↑' : '↓';
    return `
      <div class="shap-row" title="${arrow} churn risk">
        <div class="shap-name">${d.feature}</div>
        <div class="shap-bar-wrap"><div class="shap-bar ${cls}" style="width:0%" data-w="${width}%"></div></div>
        <div class="shap-val">${d.shap > 0 ? '+' : ''}${d.shap.toFixed(3)}</div>
      </div>`;
  }).join('');

  requestAnimationFrame(() => {
    shapCont.querySelectorAll('.shap-bar').forEach(b => b.style.width = b.dataset.w);
  });

  // Action recommendation
  const box = document.getElementById('action-box');
  box.className = `action-box ${tier.toLowerCase()}`;
  const actions = {
    High:   { head: '⚠ Urgent Intervention Recommended', body: 'Strong churn signals detected. Consider a proactive retention offer — a loyalty discount, contract upgrade incentive, or a direct outreach call within 48 hours.' },
    Medium: { head: '⚡ Monitor and Nurture', body: 'Moderate risk detected. Enrol in a nurture sequence, highlight unused service benefits, and track engagement over the next 30 days.' },
    Low:    { head: '✓ Customer Appears Stable', body: 'Low churn risk. Focus on upsell opportunities and satisfaction tracking to catch any emerging friction early.' },
  };
  box.innerHTML = `<strong>${actions[tier].head}</strong>${actions[tier].body}`;

  document.getElementById('result-content').style.display = 'block';
}


/* ── Batch CSV ──────────────────────────────────────────────── */

const dropZone = document.getElementById('drop-zone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) {
    if (!file.name.endsWith('.csv')) { showToast('Please upload a .csv file', 'error'); return; }
    uploadCsv(file);
  }
});

function handleCsvUpload(event) {
  const file = event.target.files[0];
  if (file) uploadCsv(file);
}

async function uploadCsv(file) {
  document.getElementById('batch-results').style.display = 'none';
  document.getElementById('batch-loading').style.display = 'flex';

  const fd = new FormData();
  fd.append('file', file);

  try {
    const resp = await fetch('/api/predict-csv', { method: 'POST', body: fd });
    if (!resp.ok) throw new Error(`Server error ${resp.status}`);
    const data = await resp.json();
    renderBatch(data);
    showToast(`Scored ${data.total_customers.toLocaleString()} customers`, 'success');
  } catch (e) {
    showToast('Batch prediction failed — check CSV format', 'error');
  } finally {
    document.getElementById('batch-loading').style.display = 'none';
  }
}

function renderBatch(data) {
  // Stat cards
  document.getElementById('batch-stats').innerHTML = `
    <div class="stat-card blue-card"><div class="stat-label">Total</div><div class="stat-val">${data.total_customers.toLocaleString()}</div></div>
    <div class="stat-card red-card"><div class="stat-label">High Risk</div><div class="stat-val">${data.high_risk.toLocaleString()}</div></div>
    <div class="stat-card amber-card"><div class="stat-label">Medium Risk</div><div class="stat-val">${data.medium_risk.toLocaleString()}</div></div>
    <div class="stat-card green-card"><div class="stat-label">Low Risk</div><div class="stat-val">${data.low_risk.toLocaleString()}</div></div>
    <div class="stat-card"><div class="stat-label">Avg Churn Prob</div><div class="stat-val" style="color:var(--text)">${(data.avg_churn_prob*100).toFixed(1)}%</div></div>
  `;

  // Donut chart
  drawDonut(data.high_risk, data.medium_risk, data.low_risk, data.total_customers);

  // Table
  const table = document.getElementById('batch-table');
  const cols  = ['customer_id','churn_probability','risk_tier','tenure_months','monthly_charges','contract'];
  const heads = ['Customer ID','Churn Prob','Risk','Tenure (mo)','Monthly $','Contract'];
  table.querySelector('thead').innerHTML = `<tr>${heads.map(h => `<th>${h}</th>`).join('')}</tr>`;
  table.querySelector('tbody').innerHTML = data.rows.map(r => `
    <tr>
      <td>${r.customer_id}</td>
      <td>${(r.churn_probability * 100).toFixed(1)}%</td>
      <td><span class="tier-pill ${r.risk_tier}">${r.risk_tier}</span></td>
      <td>${r.tenure_months}</td>
      <td>$${(r.monthly_charges ?? 0).toFixed(2)}</td>
      <td>${r.contract}</td>
    </tr>`).join('');

  document.getElementById('batch-results').style.display = 'block';
}

function drawDonut(high, medium, low, total) {
  const svg  = document.getElementById('donut-svg');
  const cx = 60, cy = 60, r = 44, stroke = 18;
  const circ = 2 * Math.PI * r;

  const segments = [
    { count: high,   color: '#f87171', label: 'High' },
    { count: medium, color: '#fbbf24', label: 'Medium' },
    { count: low,    color: '#34d399', label: 'Low' },
  ];

  let offset = 0;
  const paths = segments.map(s => {
    const pct  = total > 0 ? s.count / total : 0;
    const dash = circ * pct;
    const gap  = circ - dash;
    const path = `<circle cx="${cx}" cy="${cy}" r="${r}"
      fill="none" stroke="${s.color}" stroke-width="${stroke}"
      stroke-dasharray="${dash} ${gap}"
      stroke-dashoffset="${-offset}"
      transform="rotate(-90 ${cx} ${cy})" />`;
    offset += dash;
    return path;
  }).join('');

  svg.innerHTML = `
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--border2)" stroke-width="${stroke}"/>
    ${paths}
    <text x="${cx}" y="${cy-4}" text-anchor="middle" fill="var(--text)" font-family="Syne,sans-serif" font-size="13" font-weight="800">${total > 0 ? Math.round(high/total*100) : 0}%</text>
    <text x="${cx}" y="${cy+10}" text-anchor="middle" fill="var(--text-mute)" font-family="DM Mono,monospace" font-size="8">high risk</text>`;

  document.getElementById('donut-legend').innerHTML = segments.map(s => `
    <div class="donut-item">
      <div class="donut-dot" style="background:${s.color}"></div>
      ${s.label}: ${s.count.toLocaleString()} (${total > 0 ? Math.round(s.count/total*100) : 0}%)
    </div>`).join('');
}


/* ── Insights ───────────────────────────────────────────────── */

async function loadInsights() {
  if (window._insightsLoaded) return;

  document.getElementById('insights-loading').style.display = 'flex';
  document.getElementById('insights-perf').style.display    = 'none';

  try {
    const d = await fetch('/api/metadata').then(r => r.json());

    // Perf cards
    const f1   = d.f1_score   != null ? d.f1_score.toFixed(4)  : '—';
    const prAuc = d.pr_auc    != null ? d.pr_auc.toFixed(4)    : '—';
    const perf = [
      { label: 'ROC-AUC',   val: d.roc_auc.toFixed(4) },
      { label: 'PR-AUC',    val: prAuc },
      { label: 'F1 Score',  val: f1 },
      { label: 'CV AUC',    val: `${d.cv_roc_auc_mean.toFixed(3)} ± ${d.cv_roc_auc_std.toFixed(3)}` },
      { label: 'Churn Rate',val: `${(d.churn_rate*100).toFixed(1)}%` },
      { label: 'Train Rows',val: d.n_train.toLocaleString() },
    ];
    document.getElementById('perf-grid').innerHTML = perf.map(p => `
      <div class="stat-card">
        <div class="stat-label">${p.label}</div>
        <div class="stat-val" style="font-size:18px;color:var(--accent)">${p.val}</div>
      </div>`).join('');

    // Confusion matrix
    if (d.confusion_matrix) {
      const [[tn, fp],[fn, tp]] = d.confusion_matrix;
      document.getElementById('cm-grid').innerHTML = `
        <div class="cm-cell tp"><div class="cm-cell-label">True Positives (churned, caught)</div><div class="cm-cell-val">${tp}</div></div>
        <div class="cm-cell fp"><div class="cm-cell-label">False Positives (false alarms)</div><div class="cm-cell-val">${fp}</div></div>
        <div class="cm-cell fn"><div class="cm-cell-label">False Negatives (missed churners)</div><div class="cm-cell-val">${fn}</div></div>
        <div class="cm-cell tn"><div class="cm-cell-label">True Negatives (correctly retained)</div><div class="cm-cell-val">${tn}</div></div>`;
      document.getElementById('cm-section').style.display = 'block';
    }

    // Feature importance
    const imp   = d.shap_importance;
    const names = Object.keys(imp);
    const vals  = Object.values(imp);
    const maxV  = vals[0] || 1;

    // Humanise feature names for display
    const labelMap = {
      'monthly_charges':'Monthly Bill','tenure_months':'Tenure','total_charges':'Total Billed',
      'arpu_per_tenure':'Revenue/Tenure','contract':'Contract Type','internet_service':'Internet Service',
      'long_contract':'Long-Term Contract','auto_pay':'Auto-Pay','add_on_count':'Add-on Count',
      'payment_method':'Payment Method','tech_support':'Tech Support','online_security':'Online Security',
      'fiber_mtm_risk':'Fiber+MTM Risk','premium_service_count':'Premium Services',
      'high_charge_new_customer':'High Bill/New','charge_per_service':'Charge/Service',
    };
    const humanName = n => {
      const key = n.split('__').pop();
      return labelMap[key] || key.replace(/_/g,' ').replace(/\b\w/g, c => c.toUpperCase());
    };

    document.getElementById('importance-chart').innerHTML = names.slice(0, 15).map((n, i) => `
      <div class="imp-row">
        <div class="imp-name" title="${n}">${humanName(n)}</div>
        <div class="imp-bar-wrap"><div class="imp-bar" style="width:0%" data-w="${(vals[i]/maxV*100).toFixed(1)}%"></div></div>
        <div class="imp-val">${vals[i].toFixed(4)}</div>
      </div>`).join('');

    requestAnimationFrame(() => {
      document.querySelectorAll('.imp-bar').forEach(b => b.style.width = b.dataset.w);
    });

    document.getElementById('insights-loading').style.display = 'none';
    document.getElementById('insights-perf').style.display    = 'block';
    window._insightsLoaded = true;

  } catch {
    document.getElementById('insights-loading').innerHTML =
      '<p style="color:var(--text-dim);font-size:12px">Train the model first: <code>python src/train.py</code></p>';
  }
}
