import base64
import os

def get_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

logo_b64 = get_b64('frontend/static/iilm_logo.png')
chart_model_b64 = get_b64('docs/poster_assets/model_comparison.png')
chart_cm_b64 = get_b64('docs/poster_assets/confusion_matrix.png')
chart_feat_b64 = get_b64('docs/poster_assets/feature_importance.png')

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EduPredict AI - FICCI Bharat R&D Summit 2026 Poster</title>
<style>
  @page {{
    size: 594mm 841mm; /* A1 Portrait */
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    width: 594mm;
    height: 841mm;
    max-width: 594mm;
    max-height: 841mm;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    background: #f8fafc;
    color: #1e293b;
    position: relative;
    overflow: hidden;
    padding: 16mm 18mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* Top Banner / Header */
  .poster-header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
    border-radius: 12mm;
    padding: 11mm 16mm;
    color: white;
    box-shadow: 0 10mm 25mm rgba(15, 23, 42, 0.25);
    position: relative;
    border: 1.5mm solid rgba(255, 255, 255, 0.15);
  }}
  .badge-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5mm;
  }}
  .summit-badge {{
    background: rgba(245, 158, 11, 0.2);
    border: 0.8mm solid #f59e0b;
    color: #fbbf24;
    padding: 2mm 8mm;
    border-radius: 999px;
    font-size: 11pt;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .theme-badge {{
    background: rgba(99, 102, 241, 0.25);
    border: 0.8mm solid #818cf8;
    color: #c7d2fe;
    padding: 2mm 8mm;
    border-radius: 999px;
    font-size: 11pt;
    font-weight: 700;
    letter-spacing: 0.04em;
  }}
  .title-content {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12mm;
  }}
  .title-left {{
    flex: 1;
  }}
  .main-title {{
    font-size: 30pt;
    font-weight: 900;
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: #ffffff;
    margin-bottom: 3mm;
  }}
  .main-title span {{
    color: #38bdf8;
  }}
  .subtitle {{
    font-size: 14pt;
    font-weight: 500;
    color: #cbd5e1;
    line-height: 1.35;
    margin-bottom: 5mm;
  }}
  .author-strip {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 3mm 8mm;
    font-size: 12pt;
    color: #f1f5f9;
  }}
  .author-strip strong {{
    color: #ffffff;
    font-weight: 800;
  }}
  .author-strip .tag {{
    color: #94a3b8;
    font-size: 10pt;
  }}
  .header-logo-box {{
    background: white;
    padding: 4mm 8mm;
    border-radius: 6mm;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4mm 12mm rgba(0,0,0,0.2);
  }}
  .header-logo-box img {{
    height: 22mm;
    width: auto;
    display: block;
  }}

  /* Main 3-Column Grid */
  .grid-container {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 10mm;
    flex: 1;
    margin: 7mm 0;
  }}
  .col {{
    display: flex;
    flex-direction: column;
    gap: 7mm;
  }}

  /* Card Styles */
  .card {{
    background: white;
    border-radius: 8mm;
    padding: 7.5mm 8.5mm;
    border: 0.8mm solid #e2e8f0;
    box-shadow: 0 4mm 16mm rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
    position: relative;
  }}
  .card-header {{
    display: flex;
    align-items: center;
    gap: 3.5mm;
    margin-bottom: 4.5mm;
    padding-bottom: 3mm;
    border-bottom: 0.8mm solid #f1f5f9;
  }}
  .card-icon {{
    width: 9.5mm;
    height: 9.5mm;
    border-radius: 3mm;
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13pt;
    font-weight: 800;
  }}
  .card-icon.amber {{ background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); }}
  .card-icon.emerald {{ background: linear-gradient(135deg, #10b981 0%, #047857 100%); }}
  .card-icon.indigo {{ background: linear-gradient(135deg, #6366f1 0%, #4338ca 100%); }}
  .card-icon.purple {{ background: linear-gradient(135deg, #a855f7 0%, #7e22ce 100%); }}
  .card-icon.rose {{ background: linear-gradient(135deg, #f43f5e 0%, #be123c 100%); }}

  .card-title {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.01em;
  }}
  .card-body {{
    font-size: 9.8pt;
    line-height: 1.48;
    color: #334155;
    display: flex;
    flex-direction: column;
    gap: 3.5mm;
  }}
  p {{
    text-align: justify;
  }}

  /* Highlighting Callout Boxes */
  .callout {{
    background: #f0fdf4;
    border-left: 1.8mm solid #10b981;
    padding: 3mm 4.5mm;
    border-radius: 2mm;
    font-size: 9.2pt;
    color: #065f46;
    line-height: 1.4;
  }}
  .callout.amber {{
    background: #fffbeb;
    border-left-color: #f59e0b;
    color: #92400e;
  }}
  .callout.indigo {{
    background: #eef2ff;
    border-left-color: #6366f1;
    color: #3730a3;
  }}

  /* KPI Mini Deck */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 3mm;
    margin: 1.5mm 0;
  }}
  .kpi-box {{
    background: #f8fafc;
    border: 0.6mm solid #e2e8f0;
    border-radius: 3.5mm;
    padding: 3mm 2mm;
    text-align: center;
  }}
  .kpi-val {{
    font-size: 17pt;
    font-weight: 900;
    color: #0f172a;
    line-height: 1.1;
  }}
  .kpi-val.emerald {{ color: #059669; }}
  .kpi-val.indigo {{ color: #4f46e5; }}
  .kpi-val.amber {{ color: #d97706; }}
  .kpi-label {{
    font-size: 7.2pt;
    font-weight: 700;
    text-transform: uppercase;
    color: #64748b;
    margin-top: 1.5mm;
  }}

  /* Architecture Flow Diagram Box */
  .arch-box {{
    background: #f1f5f9;
    border-radius: 3.5mm;
    padding: 3.5mm;
    border: 0.6mm dashed #cbd5e1;
    display: flex;
    flex-direction: column;
    gap: 2mm;
    font-size: 8.5pt;
  }}
  .arch-step {{
    background: white;
    padding: 2.2mm 3.5mm;
    border-radius: 2mm;
    border: 0.5mm solid #cbd5e1;
    display: flex;
    align-items: center;
    gap: 3mm;
  }}
  .step-num {{
    background: #3b82f6;
    color: white;
    width: 5mm;
    height: 5mm;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 7.5pt;
    flex-shrink: 0;
  }}

  /* Chart image container */
  .chart-container {{
    text-align: center;
    margin: 1.5mm 0;
  }}
  .chart-container img {{
    max-width: 100%;
    height: auto;
    border-radius: 3mm;
    border: 0.6mm solid #e2e8f0;
  }}
  .chart-caption {{
    font-size: 7.2pt;
    color: #64748b;
    margin-top: 1.2mm;
    font-style: italic;
  }}

  /* Table styling */
  .poster-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    margin-top: 1.5mm;
  }}
  .poster-table th, .poster-table td {{
    padding: 2mm 2.5mm;
    text-align: left;
    border-bottom: 0.4mm solid #e2e8f0;
  }}
  .poster-table th {{
    background: #f8fafc;
    color: #0f172a;
    font-weight: 800;
    text-transform: uppercase;
    font-size: 6.8pt;
  }}

  /* Footer */
  .poster-footer {{
    background: white;
    border-radius: 8mm;
    padding: 5mm 12mm;
    border: 0.8mm solid #e2e8f0;
    box-shadow: 0 4mm 16mm rgba(15, 23, 42, 0.05);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 9.8pt;
    color: #64748b;
  }}
  .footer-left {{
    display: flex;
    flex-direction: column;
    gap: 1.2mm;
  }}
  .footer-left strong {{
    color: #0f172a;
    font-size: 10.5pt;
  }}
  .footer-right {{
    display: flex;
    align-items: center;
    gap: 8mm;
  }}
  .qr-info {{
    text-align: right;
  }}
  .qr-info strong {{
    color: #0f172a;
    display: block;
    font-size: 9.5pt;
  }}
  .qr-info span {{
    font-size: 8.2pt;
    color: #6366f1;
    font-family: monospace;
  }}
</style>
</head>
<body>

  <!-- 1. Header Banner -->
  <header class="poster-header">
    <div class="badge-row">
      <div class="summit-badge">FICCI Bharat R&D and Innovation Summit 2026 · New Delhi</div>
      <div class="theme-badge">Thematic Area: AI, Robotics & Emerging Technologies in Education</div>
    </div>
    <div class="title-content">
      <div class="title-left">
        <h1 class="main-title">EduPredict AI: <span>Predictive Academic Analytics</span> & Proactive Student Support System</h1>
        <p class="subtitle">An End-to-End Decision Support System Combining Leakage-Free Machine Learning, Relational Kimball Analytics, and Closed-Loop Institutional Advising</p>
        <div class="author-strip">
          <div><strong>Ashok Pradhan</strong> <span class="tag">(Database Architecture & BI)</span></div>
          <div>•</div>
          <div><strong>Rudraksh Mehra</strong> <span class="tag">(Machine Learning Engineering)</span></div>
          <div>•</div>
          <div><strong>Ayush Shukla</strong> <span class="tag">(Full-Stack & Systems)</span></div>
          <div>•</div>
          <div><strong>Dr. Vijaya Choudhary</strong> <span class="tag">(Faculty Mentor)</span></div>
          <div>•</div>
          <div><strong>Prof. Vaibhav Chauhan</strong> <span class="tag">(Project Guide)</span></div>
        </div>
        <div style="font-size: 10pt; color: #94a3b8; margin-top: 2.5mm;">
          Department of Computer Science and Engineering, IILM University, Greater Noida, India · Corresponding Author: ashok.pradhan@iilm.edu
        </div>
      </div>
      <div class="header-logo-box">
        <img src="data:image/png;base64,{logo_b64}" alt="IILM University Logo">
      </div>
    </div>
  </header>

  <!-- 2. Main 3-Column Content Body -->
  <div class="grid-container">

    <!-- COLUMN 1: Problem, National Challenge, Preprocessing & Architecture -->
    <div class="col">

      <!-- National Challenge & Motivation -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon">01</div>
          <div class="card-title">National Challenge & Problem Context</div>
        </div>
        <div class="card-body">
          <p>
            India’s Higher Education Institutions (HEIs) face severe academic attrition and delayed remedial interventions. Traditional university administrative evaluations operate <strong>reactively</strong>: learning deficits and backlogs are documented only <em>after</em> semester grades are published, when corrective intervention is impossible.
          </p>
          <div class="callout amber">
            <strong>National Priority (NEP 2020):</strong> Can pre-examination behavioral and academic habits (attendance, study hours, sleep, prior GPA) forecast semester outcomes mid-term with zero target leakage, enabling timely supportive triage?
          </div>
          <p>
            <strong>Our Solution:</strong> <em>EduPredict AI</em> bridges predictive data mining with proactive campus operations—providing grade forecasts, risk triage, Explainable AI (XAI) attributions, Pomodoro scheduling, and automated advisory notices.
          </p>
        </div>
      </div>

      <!-- Leakage-Free Data Engineering -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon emerald">02</div>
          <div class="card-title">Leakage-Aware Data Pipeline</div>
        </div>
        <div class="card-body">
          <p>
            Trained on a structured cohort of <strong>5,000 student records</strong> across 5 disciplines (CS, Eng, Biz, Psych, Econ). Strictly split 80/20 (4,000 train / 1,000 test) using fixed random seeds.
          </p>
          <div class="arch-box">
            <div class="arch-step">
              <div class="step-num">1</div>
              <div><strong>Feature Isolation:</strong> Excluded <code>Student_ID</code> and final exam components to guarantee zero target leakage.</div>
            </div>
            <div class="arch-step">
              <div class="step-num">2</div>
              <div><strong>Numeric Scaling:</strong> Encapsulated Median Imputer + <code>StandardScaler</code> strictly within training folds.</div>
            </div>
            <div class="arch-step">
              <div class="step-num">3</div>
              <div><strong>Categorical Encoding:</strong> <code>OneHotEncoder(handle_unknown='ignore')</code> producing 13 model features.</div>
            </div>
          </div>
          <div class="chart-container">
            <img src="data:image/png;base64,{chart_feat_b64}" alt="Feature Importance Hierarchy">
            <div class="chart-caption">Figure 1: Permutation feature importance across Gradient Boosting trees.</div>
          </div>
        </div>
      </div>

    </div>

    <!-- COLUMN 2: Models, Evaluation, Benchmarks & Calibration -->
    <div class="col">

      <!-- Model Performance & Error Reduction -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon indigo">03</div>
          <div class="card-title">Predictive Performance Benchmark</div>
        </div>
        <div class="card-body">
          <p>
            Five regressors benchmarked under 5-fold cross-validation. <strong>Gradient Boosting Regressor (GBR)</strong> emerged as the production champion (Test MAE: 0.0913, R²: 0.9542).
          </p>
          <div class="kpi-row">
            <div class="kpi-box">
              <div class="kpi-val emerald">0.0913</div>
              <div class="kpi-label">Test MAE</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-val indigo">0.9542</div>
              <div class="kpi-label">R² Score</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-val emerald">63.4%</div>
              <div class="kpi-label">Error Drop vs Prior GPA</div>
            </div>
          </div>
          <div class="chart-container">
            <img src="data:image/png;base64,{chart_model_b64}" alt="Model Error Comparison">
            <div class="chart-caption">Figure 2: Held-out MAE vs naive and domain prior-CGPA baselines.</div>
          </div>
          <div class="callout">
            <strong>Addressing Prior GPA Bias:</strong> A baseline predicting prior GPA yields MAE 0.2496. Our model cuts error by <strong>63.4%</strong>, proving behavioral engagement (attendance & study hours) captures vital non-linear variance.
          </div>
        </div>
      </div>

      <!-- Risk Screening & Calibration -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon rose">04</div>
          <div class="card-title">Risk Screening & Calibration</div>
        </div>
        <div class="card-body">
          <p>
            Severe class imbalance: only 42 of 5,000 students (0.84%) fall below the provisional cutoff (Final CGPA &lt; 2.0).
          </p>
          <div class="chart-container">
            <img src="data:image/png;base64,{chart_cm_b64}" alt="Confusion Matrix">
            <div class="chart-caption">Figure 3: Test confusion matrix (Recall: 87.5%, Specificity: 98.2%, PR-AUC: 0.7612).</div>
          </div>
          <p style="font-size: 8.6pt;">
            <strong>Platt Scaling Calibration:</strong> Raw random forest probabilities calibrated via logistic link, reducing Brier score loss by <strong>37.4%</strong> (calibrated Brier = 0.0092, ECE = 0.018).
          </p>
        </div>
      </div>

    </div>

    <!-- COLUMN 3: Implementation, Power BI, Interventions & Impact -->
    <div class="col">

      <!-- Architecture & Power BI Cockpit -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon purple">05</div>
          <div class="card-title">Relational SQL & Power BI Cockpit</div>
        </div>
        <div class="card-body">
          <p>
            Built on a dual-engine (PostgreSQL 16 / SQLite) <strong>Third Normal Form (3NF)</strong> schema converted to a <strong>Kimball Star-Schema</strong> for institutional intelligence.
          </p>
          <table class="poster-table">
            <thead>
              <tr>
                <th>Schema Object</th>
                <th>Type</th>
                <th>Role in Institutional Reporting</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>v_powerbi_academic_facts</code></td>
                <td>Fact Table</td>
                <td>Historical grades, attendance brackets, and growth deltas</td>
              </tr>
              <tr>
                <td><code>v_powerbi_student_dim</code></td>
                <td>Dimension</td>
                <td>Demographics, enrollment cohort, and disciplinary majors</td>
              </tr>
              <tr>
                <td><code>v_powerbi_major_aggregates</code></td>
                <td>Aggregates</td>
                <td>Dean-level macro KPIs across 5,000 active enrollments</td>
              </tr>
            </tbody>
          </table>
          <div class="callout indigo" style="margin-top: 2.5mm;">
            <strong>Custom DAX Measures:</strong> <code>[Total Students] = 5,000</code> | <code>[Cohort Avg CGPA] = 3.27</code> | <code>[At-Risk Rate] = 0.84%</code> | <code>[Intervention Target] = 1,070</code>
          </div>
        </div>
      </div>

      <!-- Closed-Loop Interventions & XAI -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon amber">06</div>
          <div class="card-title">Closed-Loop Interventions & Impact</div>
        </div>
        <div class="card-body">
          <p>
            Unlike passive dashboards, EduPredict AI drives tangible student remediation:
          </p>
          <div class="arch-box">
            <div class="arch-step">
              <div class="step-num">A</div>
              <div><strong>Explainable AI (XAI):</strong> Marginal attribution waterfall shows exact point additions/penalties per habit.</div>
            </div>
            <div class="arch-step">
              <div class="step-num">B</div>
              <div><strong>Faculty Batch Triage:</strong> Advisors upload cohort CSVs (up to 500 records) for instant classification into Good Standing, Advisory Watch, and Critical Intervention.</div>
            </div>
            <div class="arch-step">
              <div class="step-num">C</div>
              <div><strong>Automated Email Alerting:</strong> One-click dispatch of official advisory warning notices with embedded 4-week recovery roadmaps to <code>@iilm.edu</code> student inboxes.</div>
            </div>
            <div class="arch-step">
              <div class="step-num">D</div>
              <div><strong>Pomodoro Scheduler:</strong> Personalized daily study calendars with calendar (.ics) sync.</div>
            </div>
          </div>
          <div class="callout">
            <strong>National HEI Relevance:</strong> Zero target leakage, reproducible 66-test automated CI/CD suite, and strict institutional privacy compliance aligned with NEP 2020.
          </div>
        </div>
      </div>

    </div>

  </div>

  <!-- 3. Poster Footer -->
  <footer class="poster-footer">
    <div class="footer-left">
      <strong>EduPredict AI · Capstone Research Project 2026</strong>
      <span>Department of Computer Science & Engineering, IILM University, Greater Noida · Mentored by Dr. Vijaya Choudhary & Prof. Vaibhav Chauhan</span>
    </div>
    <div class="footer-right">
      <div class="qr-info">
        <strong>Open-Source Code & Artifacts:</strong>
        <span>github.com/iashokpradhan/EduPredict-AI</span>
      </div>
      <div class="qr-info">
        <strong>Live Production Platform:</strong>
        <span>edupredict-ai-8wfy.onrender.com</span>
      </div>
    </div>
  </footer>

</body>
</html>
"""

os.makedirs('docs', exist_ok=True)
with open('docs/FICCI_Poster_A1.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print('Generated docs/FICCI_Poster_A1.html successfully!')
