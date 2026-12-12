import React, { useState } from 'react';

// Empty means same origin: the API serves this app in production.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

export default function Detector() {
  const [text, setText] = useState('');
  const [modelType, setModelType] = useState('baseline');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const sampleTexts = [
    { label: "Normal Sample", text: "Aaj ka din bohot badhiya tha dosto! Finally college coding hackathon me participate kar raha hoon, excitement level 100 hai." },
    { label: "Mild Stress Sample", text: "Office ka workload bohot heavy chal rha hai aajkal, screen ke samne baithe baithe sir dard hone lagta hai." },
    { label: "Severe Distress Sample", text: "Main andhar se bilkul tut chuka hu, no hope left. Subah uthne ka mann nahi karta. Lagta hai main sab pe bojh hoon." }
  ];

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, model_type: modelType }),
      });

      if (!response.ok) {
        throw new Error('Server connection failed. Make sure the backend FastAPI app is running on port 8000.');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError(err.message || 'Something went wrong.');
    } finally {
      setLoading(false);
    }
  };

  const handleSampleClick = (sampleText) => {
    setText(sampleText);
  };

  const getStatusColor = (color) => {
    switch (color) {
      case 'green': return '#2a9d8f';
      case 'orange': return '#e76f51';
      case 'red': return '#bc4749';
      default: return '#588157';
    }
  };

  return (
    <div className="fade-in" style={styles.container}>
      <div className="glass-panel" style={styles.inputCard}>
        <h2 style={styles.cardTitle}>Analyze Hinglish Text</h2>
        <p style={styles.cardDesc}>
          Type any social media post, comment, or message written in code-switched Roman Hindi + English (Hinglish) to analyze distress signals.
        </p>

        <form onSubmit={handleAnalyze}>
          <div style={styles.modelToggle}>
            <span style={styles.toggleLabel}>Select Model:</span>
            <div style={styles.toggleGroup}>
              <button
                type="button"
                style={{
                  ...styles.toggleBtn,
                  ...(modelType === 'baseline' ? styles.toggleBtnActive : {})
                }}
                onClick={() => setModelType('baseline')}
              >
                Baseline (TF-IDF + LR)
              </button>
              <button
                type="button"
                style={{
                  ...styles.toggleBtn,
                  ...(modelType === 'mbert' ? styles.toggleBtnActive : {})
                }}
                onClick={() => setModelType('mbert')}
              >
                Fine-tuned mBERT
              </button>
            </div>
          </div>

          <textarea
            className="text-area-calm"
            placeholder="Type your Hinglish text here... (e.g., 'Yaar aaj bohot stress ho rha hai...')"
            value={text}
            onChange={(e) => setText(e.target.value)}
            disabled={loading}
          />

          <div style={styles.sampleContainer}>
            <span style={styles.sampleLabel}>Try sample inputs:</span>
            <div style={styles.sampleList}>
              {sampleTexts.map((sample, i) => (
                <button
                  key={i}
                  type="button"
                  style={styles.sampleBtn}
                  onClick={() => handleSampleClick(sample.text)}
                  disabled={loading}
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          <div style={styles.actionContainer}>
            <button
              type="submit"
              className="btn-calm"
              disabled={loading || !text.trim()}
              style={styles.submitBtn}
            >
              {loading ? 'Analyzing Signals...' : 'Analyze Signals'}
            </button>
            {text && (
              <button
                type="button"
                style={styles.clearBtn}
                onClick={() => { setText(''); setResult(null); setError(null); }}
                disabled={loading}
              >
                Clear
              </button>
            )}
          </div>
        </form>
      </div>

      {error && (
        <div style={styles.errorCard} className="fade-in">
          <div style={styles.errorHeader}>⚠️ Connection Alert</div>
          <p style={styles.errorText}>{error}</p>
          <div style={styles.errorSub}>
            Tip: Run the FastAPI backend server using <code>uvicorn backend.app:app --reload</code>
          </div>
        </div>
      )}

      {result && (
        <div className="glass-panel fade-in" style={styles.resultCard}>
          <div style={styles.resultHeader}>
            <h3>Analysis Results</h3>
            <span style={styles.modelBadge}>{result.model_used}</span>
          </div>

          <div style={styles.resultGrid}>
            <div style={styles.gaugeSection}>
              <div
                style={{
                  ...styles.gaugeRing,
                  borderColor: getStatusColor(result.color)
                }}
              >
                <div style={styles.gaugeLabel}>Confidence</div>
                <div style={{ ...styles.gaugeValue, color: getStatusColor(result.color) }}>
                  {(result.confidence * 100).toFixed(1)}%
                </div>
              </div>
              <div
                style={{
                  ...styles.statusBadge,
                  backgroundColor: `${getStatusColor(result.color)}12`,
                  borderColor: getStatusColor(result.color),
                  color: getStatusColor(result.color)
                }}
              >
                {result.status}
              </div>
            </div>

            <div style={styles.detailsSection}>
              <h4 style={styles.detailsTitle}>Model Interpretation</h4>
              <p style={styles.detailsDesc}>{result.description}</p>
              
              <div style={styles.suggestionsHeader}>Recommended Self-Care / Action:</div>
              <ul style={styles.suggestionsList}>
                {result.suggestions.map((sug, i) => (
                  <li key={i} style={styles.suggestionItem}>
                    <span style={{ ...styles.bullet, backgroundColor: getStatusColor(result.color) }}></span>
                    <span>{sug}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    maxWidth: '850px',
    margin: '0 auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '2rem',
  },
  inputCard: {
    padding: '2rem',
  },
  cardTitle: {
    margin: '0 0 0.5rem 0',
    fontSize: '1.4rem',
  },
  cardDesc: {
    margin: '0 0 1.5rem 0',
    color: '#718096',
    fontSize: '0.95rem',
  },
  modelToggle: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: '1.2rem',
    flexWrap: 'wrap',
    gap: '0.8rem',
  },
  toggleLabel: {
    fontWeight: '500',
    fontSize: '0.9rem',
    color: '#4a5568',
  },
  toggleGroup: {
    display: 'flex',
    background: '#edf2f7',
    padding: '0.25rem',
    borderRadius: '8px',
  },
  toggleBtn: {
    border: 'none',
    background: 'transparent',
    padding: '0.4rem 1rem',
    fontSize: '0.85rem',
    fontWeight: '500',
    borderRadius: '6px',
    cursor: 'pointer',
    transition: 'all 0.2s ease',
    color: '#4a5568',
  },
  toggleBtnActive: {
    background: '#ffffff',
    color: '#3a5a40',
    boxShadow: '0 2px 4px rgba(0,0,0,0.06)',
  },
  sampleContainer: {
    marginTop: '1rem',
  },
  sampleLabel: {
    fontSize: '0.85rem',
    color: '#718096',
    display: 'block',
    marginBottom: '0.4rem',
  },
  sampleList: {
    display: 'flex',
    gap: '0.5rem',
    flexWrap: 'wrap',
  },
  sampleBtn: {
    border: '1px solid rgba(88, 129, 87, 0.15)',
    background: 'rgba(255, 255, 255, 0.7)',
    borderRadius: '16px',
    padding: '0.3rem 0.8rem',
    fontSize: '0.8rem',
    cursor: 'pointer',
    color: '#588157',
    transition: 'all 0.2s ease',
  },
  actionContainer: {
    display: 'flex',
    alignItems: 'center',
    gap: '1rem',
    marginTop: '1.5rem',
  },
  submitBtn: {
    flexGrow: 1,
  },
  clearBtn: {
    background: 'transparent',
    border: 'none',
    color: '#718096',
    cursor: 'pointer',
    fontSize: '0.95rem',
    textDecoration: 'underline',
    padding: '0.5rem 1rem',
  },
  errorCard: {
    background: '#fff5f5',
    border: '1px solid #fed7d7',
    borderRadius: '12px',
    padding: '1.2rem',
  },
  errorHeader: {
    color: '#c53030',
    fontWeight: '600',
    marginBottom: '0.5rem',
    fontSize: '0.95rem',
  },
  errorText: {
    margin: 0,
    color: '#9b2c2c',
    fontSize: '0.9rem',
  },
  errorSub: {
    marginTop: '0.6rem',
    fontSize: '0.8rem',
    color: '#718096',
  },
  resultCard: {
    padding: '2rem',
    borderLeft: '4px solid var(--primary-color)',
  },
  resultHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    borderBottom: '1px solid #edf2f7',
    paddingBottom: '1rem',
    marginBottom: '1.5rem',
  },
  modelBadge: {
    background: '#f0f4f1',
    color: '#588157',
    padding: '0.3rem 0.7rem',
    borderRadius: '6px',
    fontSize: '0.8rem',
    fontWeight: '500',
  },
  resultGrid: {
    display: 'grid',
    gridTemplateColumns: '1fr 2.5fr',
    gap: '2rem',
  },
  gaugeSection: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
    gap: '1rem',
  },
  gaugeRing: {
    width: '120px',
    height: '120px',
    borderRadius: '50%',
    border: '8px solid',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
  },
  gaugeLabel: {
    fontSize: '0.75rem',
    color: '#718096',
    textTransform: 'uppercase',
    letterSpacing: '0.5px',
  },
  gaugeValue: {
    fontSize: '1.5rem',
    fontWeight: '700',
  },
  statusBadge: {
    padding: '0.4rem 1.2rem',
    borderRadius: '20px',
    fontWeight: '600',
    fontSize: '0.95rem',
    border: '1px solid',
    textAlign: 'center',
    width: '80%',
  },
  detailsSection: {
    display: 'flex',
    flexDirection: 'column',
    gap: '0.8rem',
  },
  detailsTitle: {
    margin: 0,
    fontSize: '1.1rem',
    color: '#2d3748',
  },
  detailsDesc: {
    margin: 0,
    color: '#4a5568',
    fontSize: '0.95rem',
    lineHeight: '1.5',
  },
  suggestionsHeader: {
    fontWeight: '600',
    fontSize: '0.9rem',
    color: '#2d3748',
    marginTop: '0.5rem',
  },
  suggestionsList: {
    listStyle: 'none',
    padding: 0,
    margin: 0,
    display: 'flex',
    flexDirection: 'column',
    gap: '0.6rem',
  },
  suggestionItem: {
    display: 'flex',
    gap: '0.6rem',
    alignItems: 'flex-start',
    fontSize: '0.9rem',
    color: '#4a5568',
  },
  bullet: {
    width: '6px',
    height: '6px',
    borderRadius: '50%',
    marginTop: '0.45rem',
    flexShrink: 0,
  }
};
