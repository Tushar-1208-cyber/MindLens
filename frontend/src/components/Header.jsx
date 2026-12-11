import React from 'react';

export default function Header() {
  return (
    <header style={styles.header}>
      <div style={styles.logoContainer}>
        <div style={styles.iconRing}>
          <div style={styles.iconInner}>🧠</div>
        </div>
        <div>
          <h1 style={styles.title}>MindLens</h1>
          <p style={styles.subtitle}>Hinglish Mental Health Signal Detector</p>
        </div>
      </div>
      <div style={styles.badge}>
        <span style={styles.badgeDot}></span> NLP Powered
      </div>
    </header>
  );
}

const styles = {
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: '1.5rem 0',
    borderBottom: '1px solid rgba(88, 129, 87, 0.12)',
    marginBottom: '2.5rem',
  },
  logoContainer: {
    display: 'flex',
    alignItems: 'center',
    gap: '1rem',
  },
  iconRing: {
    width: '48px',
    height: '48px',
    borderRadius: '12px',
    background: 'rgba(88, 129, 87, 0.1)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    border: '1px solid rgba(88, 129, 87, 0.2)',
  },
  iconInner: {
    fontSize: '1.6rem',
  },
  title: {
    fontSize: '1.8rem',
    margin: 0,
    fontWeight: '700',
    letterSpacing: '-0.5px',
    background: 'linear-gradient(135deg, #3a5a40 0%, #588157 100%)',
    WebkitBackgroundClip: 'text',
    WebkitTextFillColor: 'transparent',
  },
  subtitle: {
    fontSize: '0.9rem',
    margin: 0,
    color: '#718096',
    fontWeight: '400',
  },
  badge: {
    background: 'rgba(88, 129, 87, 0.08)',
    border: '1px solid rgba(88, 129, 87, 0.18)',
    color: '#3a5a40',
    padding: '0.4rem 0.9rem',
    borderRadius: '20px',
    fontSize: '0.85rem',
    fontWeight: '500',
    display: 'flex',
    alignItems: 'center',
    gap: '0.4rem',
  },
  badgeDot: {
    width: '6px',
    height: '6px',
    borderRadius: '50%',
    backgroundColor: '#2a9d8f',
    display: 'inline-block',
  }
};
