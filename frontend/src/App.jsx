import React, { useState } from 'react';
import Header from './components/Header';
import Detector from './components/Detector';
import Analytics from './components/Analytics';
import Resources from './components/Resources';

export default function App() {
  const [activeTab, setActiveTab] = useState('detector');

  return (
    <div style={styles.appContainer}>
      <div style={styles.contentWrapper}>
        <Header />
        
        {/* Navigation Tabs */}
        <div className="tab-container">
          <button
            className={`tab-btn ${activeTab === 'detector' ? 'active' : ''}`}
            onClick={() => setActiveTab('detector')}
          >
            🔍 Distress Detector
          </button>
          <button
            className={`tab-btn ${activeTab === 'analytics' ? 'active' : ''}`}
            onClick={() => setActiveTab('analytics')}
          >
            📊 Model Analytics
          </button>
          <button
            className={`tab-btn ${activeTab === 'resources' ? 'active' : ''}`}
            onClick={() => setActiveTab('resources')}
          >
            🌱 Wellness Resources
          </button>
        </div>

        {/* Dynamic Tab Body */}
        <main style={styles.mainContent}>
          {activeTab === 'detector' && <Detector />}
          {activeTab === 'analytics' && <Analytics />}
          {activeTab === 'resources' && <Resources />}
        </main>

        <footer style={styles.footer}>
          <p>© {new Date().getFullYear()} MindLens. Built for early mental health distress detection in Hinglish.</p>
        </footer>
      </div>
    </div>
  );
}

const styles = {
  appContainer: {
    minHeight: '100vh',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    padding: '1.5rem',
    boxSizing: 'border-box',
  },
  contentWrapper: {
    width: '100%',
    maxWidth: '1000px',
    display: 'flex',
    flexDirection: 'column',
    minHeight: 'calc(100vh - 3rem)',
  },
  mainContent: {
    flexGrow: 1,
    paddingBottom: '2.5rem',
  },
  footer: {
    textAlign: 'center',
    padding: '2rem 0 1rem 0',
    borderTop: '1px solid rgba(88, 129, 87, 0.08)',
    marginTop: 'auto',
    color: '#718096',
    fontSize: '0.8rem',
  }
};
