import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Tamil:wght@400;500;600&display=swap');

:root {
  --bg: #F7F8FB;
  --card: #FFFFFF;
  --text: #181A2A;
  --muted: #646880;
  --border: #E4E6EF;
  --accent: #5146D9;
  --accent-tint: #EEECFD;
  --success: #147A52;
  --success-bg: #E7F6EF;
  --warning: #9A5B00;
  --warning-bg: #FEF4E2;
  --error: #B42318;
  --error-bg: #FDECEC;
}

html, body, [class*="css"] {
  font-family: 'Inter', 'Noto Sans Tamil', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  color: var(--text);
  font-size: 16px;
}

.stApp {
  background-color: var(--bg);
}

.di-page-title {
  font-size: 28px;
  font-weight: 700;
  line-height: 1.25;
  color: var(--text);
  margin: 0 0 4px 0;
}

.di-page-subtitle {
  font-size: 16px;
  color: var(--muted);
  margin: 0 0 16px 0;
}

.di-section-title {
  font-size: 18px;
  font-weight: 600;
  color: var(--text);
  margin: 0 0 8px 0;
}

.di-metric-label {
  font-size: 14px;
  font-weight: 500;
  color: var(--muted);
  margin-bottom: 4px;
}

.di-metric-value {
  font-size: 28px;
  font-weight: 700;
  color: var(--text);
  line-height: 1.2;
}

.di-metric-sub {
  font-size: 12px;
  color: var(--muted);
  margin-top: 4px;
}

.di-badge {
  display: inline-block;
  font-size: 13px;
  font-weight: 500;
  padding: 3px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--muted);
  margin-right: 4px;
}

.di-badge-success {
  background: var(--success-bg);
  border-color: #B7E4CE;
  color: var(--success);
}

.di-badge-warning {
  background: var(--warning-bg);
  border-color: #F6D59B;
  color: var(--warning);
}

.di-badge-error {
  background: var(--error-bg);
  border-color: #F5BDBA;
  color: var(--error);
}

.di-badge-accent {
  background: var(--accent-tint);
  border-color: #D2CEFA;
  color: var(--accent);
}

.di-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
  margin-bottom: 4px;
}

.di-seg {
  border-radius: 8px;
  padding: 4px 8px;
  font-size: 13px;
  font-weight: 500;
  text-align: center;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--muted);
}

.di-seg-done {
  background: var(--success-bg);
  border-color: #B7E4CE;
  color: var(--success);
}

.di-seg-warn {
  background: var(--warning-bg);
  border-color: #F6D59B;
  color: var(--warning);
}

.di-seg-pending {
  background: var(--bg);
  border-color: var(--border);
  color: var(--muted);
}

.stButton > button, .stDownloadButton > button {
  border-radius: 8px !important;
  font-weight: 500 !important;
}

.stButton > button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 12px !important;
  border-color: var(--border) !important;
  background-color: var(--card) !important;
}

@media (max-width: 768px) {
  .di-page-title {
    font-size: 20px;
  }
  .di-strip {
    grid-template-columns: 1fr;
  }
}

.stTextArea textarea,
[data-testid="stText"] {
  font-size: 15px !important;
  line-height: 1.55 !important;
}
</style>
"""


def apply_theme() -> None:
    """Inject the shared DocIntel design system stylesheet once per page render."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
