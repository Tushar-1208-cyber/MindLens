import React, { useState, useEffect } from 'react';

export default function Resources() {
  const [breathPhase, setBreathPhase] = useState('Inhale');
  const [counter, setCounter] = useState(4);

  // Calming breathing box cycle (4s Inhale, 4s Hold, 4s Exhale)
  useEffect(() => {
    const timer = setInterval(() => {
      setCounter((prev) => {
        if (prev === 1) {
          // Switch phase
          setBreathPhase((currentPhase) => {
            if (currentPhase === 'Inhale') return 'Hold';
            if (currentPhase === 'Hold') return 'Exhale';
            return 'Inhale';
          });
          return 4; // Reset to 4 seconds
        }
        return prev - 1;
      });
    }, 1000);

    return () => clearInterval(timer);
  }, []);

  const helplines = [
    { name: "KIRAN Mental Health Helpline", number: "1800-599-0019", time: "24/7", desc: "Government of India initiative, free & confidential support." },
    { name: "AASRA Helpline", number: "91-9820466726", time: "24/7", desc: "Professional crisis prevention and suicide support network." },
    { name: "Vandrevala Foundation", number: "+91 9999 666 555", time: "24/7", desc: "Free psychological counselling and crisis management." },
    { name: "Fortis Stress Helpline", number: "+91 8376804102", time: "24/7", desc: "Specialist distress support helpline managed by psychologists." }
  ];

  const getBreathColor = () => {
    if (breathPhase === 'Inhale') return '#588157';
    if (breathPhase === 'Hold') return '#a3b18a';
    return '#3a5a40';
  };

  return (
    <div className="fade-in" style={styles.container}>
      <div className="glass-panel" style={styles.bubbleCard}>
        <h3 style={styles.sectionTitle}>Mindful Breathing Grounding</h3>
        <p style={styles.sectionDesc}>
          If you are feeling stressed or anxious right now, try to sync your breathing with the bubble below. It follows a 4-second box-breathing rhythm.
        </p>
        
        <div 
          className="breathing-bubble" 
          style={{ 
            background: `radial-gradient(circle, #e2ece9 0%, ${getBreathColor()} 100%)`,
          }}
        >
          <div style={styles.bubbleContent}>
            <span style={styles.breathText}>{breathPhase}</span>
            <span style={styles.breathCounter}>{counter}s</span>
          </div>
        </div>
        
        <p style={styles.breathingGuide}>
          {breathPhase === 'Inhale' && 'Slowly breathe in through your nose, filling your lungs.'}
          {breathPhase === 'Hold' && 'Hold your breath gently. Focus on the stillness.'}
          {breathPhase === 'Exhale' && 'Slowly release the breath, letting go of all tension.'}
        </p>
      </div>

      <div className="glass-panel" style={styles.helplineCard}>
        <h3 style={styles.sectionTitle}>Crisis Support Resources</h3>
        <p style={styles.sectionDesc}>
          If you or someone you know is going through a tough time and needs professional guidance, please reach out to any of the following helpline services:
        </p>

        <div style={styles.helplineGrid}>
          {helplines.map((help, idx) => (
            <div key={idx} style={styles.helplineItem}>
              <div style={styles.helplineHeader}>
                <span style={styles.helplineName}>{help.name}</span>
                <span style={styles.helplineTime}>{help.time}</span>
              </div>
              <div style={styles.helplinePhone}>{help.number}</div>
              <p style={styles.helplineDesc}>{help.desc}</p>
            </div>
          ))}
        </div>
      </div>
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
  bubbleCard: {
    padding: '2rem',
    textAlign: 'center',
  },
  sectionTitle: {
    margin: '0 0 0.5rem 0',
    fontSize: '1.3rem',
    color: '#3a5a40',
  },
  sectionDesc: {
    margin: '0 auto 1.5rem auto',
    color: '#718096',
    fontSize: '0.9rem',
    maxWidth: '650px',
  },
  bubbleContent: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: '2px',
    color: '#ffffff',
    textShadow: '0 1px 3px rgba(0,0,0,0.2)',
  },
  breathText: {
    fontSize: '1.2rem',
    fontWeight: '700',
  },
  breathCounter: {
    fontSize: '0.85rem',
    opacity: 0.85,
  },
  breathingGuide: {
    color: '#4a5568',
    fontSize: '0.95rem',
    fontWeight: '500',
    marginTop: '1.5rem',
    minHeight: '24px',
  },
  helplineCard: {
    padding: '2rem',
  },
  helplineGrid: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '1.5rem',
    marginTop: '1.5rem',
    '@media (max-width: 600px)': {
      gridTemplateColumns: '1fr',
    }
  },
  helplineItem: {
    background: 'rgba(88, 129, 87, 0.03)',
    border: '1px solid rgba(88, 129, 87, 0.08)',
    borderRadius: '12px',
    padding: '1.2rem',
    transition: 'border-color 0.25s ease',
    ':hover': {
      borderColor: 'rgba(88, 129, 87, 0.2)',
    }
  },
  helplineHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '0.4rem',
  },
  helplineName: {
    fontWeight: '600',
    fontSize: '0.95rem',
    color: '#2d3748',
  },
  helplineTime: {
    fontSize: '0.75rem',
    background: '#e6ede9',
    color: '#3a5a40',
    padding: '0.2rem 0.5rem',
    borderRadius: '4px',
    fontWeight: '600',
  },
  helplinePhone: {
    fontSize: '1.2rem',
    fontWeight: '700',
    color: '#588157',
    margin: '0.3rem 0',
  },
  helplineDesc: {
    margin: 0,
    fontSize: '0.82rem',
    color: '#718096',
    lineHeight: '1.4',
  }
};
