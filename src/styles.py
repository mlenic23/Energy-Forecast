APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Mono', monospace; }
.stApp { background-color: #0a0a0f; color: #e8e0d0; }

[data-testid="stSidebar"] { display: none; }

h1, h2, h3, h4, h5 {
    font-family: 'Syne', sans-serif !important;
    letter-spacing: -0.02em;
}
.main-header {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #f5a623 0%, #f5d423 50%, #e8e0d0 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.main-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #555570;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: #0f0f18;
    border: 1px solid #1e1e2e;
    border-radius: 8px;
    padding: 1rem 1.2rem;
}
[data-testid="stMetricLabel"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.7rem !important;
    color: #555570 !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    color: #f5a623 !important;
}
[data-testid="stTabs"] button {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #555570 !important;
    border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #f5a623 !important;
    border-bottom: 2px solid #f5a623 !important;
}
[data-testid="stDataFrame"] { border: 1px solid #1e1e2e !important; border-radius: 8px; }
.stButton button {
    background: #f5a623 !important;
    color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.6rem 1.4rem !important;
}
.stButton button:hover { background: #f5d423 !important; }
[data-testid="stAlert"] {
    border-radius: 8px;
    border-left: 3px solid #f5a623;
    background: #0f0f18 !important;
}
[data-testid="stExpander"] {
    border: 1px solid #1e1e2e !important;
    border-radius: 8px !important;
    background: #0f0f18 !important;
}
[data-testid="stNumberInput"] input {
    background: #0f0f18 !important;
    border: 1px solid #1e1e2e !important;
    color: #e8e0d0 !important;
    font-family: 'DM Mono', monospace !important;
    border-radius: 6px !important;
}
[data-testid="stRadio"] label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.8rem !important;
    color: #a0a0b8 !important;
}
hr { border-color: #1e1e2e !important; }
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    color: #555570;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1e1e2e;
}
.predict-result {
    background: linear-gradient(135deg, #0f0f18 0%, #151525 100%);
    border: 1px solid #f5a623;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
}
.predict-value {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: #f5a623;
    line-height: 1;
}
.predict-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #555570;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.info-box {
    background: #0f0f18;
    border: 1px solid #1e1e2e;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #a0a0b8;
}
[data-testid="stCaptionContainer"] { color: #555570 !important; font-size: 0.72rem !important; }
[data-testid="stMultiSelect"] { background: #0f0f18 !important; }
</style>
"""