import React, { useEffect, useState } from 'react';
import axios from 'axios';
import EvidenceGraph from './EvidenceGraph.jsx';
import ConfidenceGauge from './ConfidenceGauge.jsx';
import SourceRadar from './SourceRadar.jsx';
import DomainBreakdown from './DomainBreakdown.jsx';
import './App.css';

const DOMAIN_LABELS = {
  politics: 'Politics',
  science: 'Science',
  health: 'Health',
  finance: 'Finance',
  law: 'Law',
  sports: 'Sports',
  history: 'History',
  general: 'General',
};

function App() {
  const [claim, setClaim] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [deepDive, setDeepDive] = useState(null);
  const [deepDiveTab, setDeepDiveTab] = useState('summary');
  const [deepDiveLoading, setDeepDiveLoading] = useState(false);
  const [deepDiveError, setDeepDiveError] = useState('');

  // Domain trust threshold state
  const [domainDefaults, setDomainDefaults] = useState({});
  const [trustOverrides, setTrustOverrides] = useState({});
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Fetch domain defaults from backend on mount
  useEffect(() => {
    axios.get('http://localhost:8000/domains')
      .then(res => {
        setDomainDefaults(res.data);
        // Pre-populate overrides with the defaults so sliders show correct starting values
        const defaults = {};
        Object.entries(res.data).forEach(([domain, val]) => {
          defaults[domain] = val.min_trust;
        });
        setTrustOverrides(defaults);
      })
      .catch(() => {
        // Backend not reachable yet — use hardcoded fallbacks
        const fallback = { politics: 0.55, science: 0.55, health: 0.55, finance: 0.50, law: 0.55, sports: 0.45, history: 0.38, general: 0.0 };
        setDomainDefaults(Object.fromEntries(Object.entries(fallback).map(([k, v]) => [k, { min_trust: v }])));
        setTrustOverrides(fallback);
      });
  }, []);

  const handleVerify = async () => {
    if (!claim) return;

    setLoading(true);
    setResult(null);
    setError('');
    setDeepDive(null);
    setDeepDiveTab('summary');
    setDeepDiveError('');

    try {
      const response = await axios.post('http://localhost:8000/verify', {
        claim,
        trust_overrides: trustOverrides,
      });
      setResult(response.data);
    } catch (error) {
      console.error('Verification failed:', error);
      const message =
        error.response?.data?.detail ||
        error.message ||
        'Verification failed. Make sure the backend is running on port 8000.';
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const handleDeepDive = async () => {
    if (!result) return;

    setDeepDiveLoading(true);
    setDeepDiveError('');

    try {
      const response = await axios.post('http://localhost:8000/deep-dive', {
        claim: result.claim ?? claim,
        verdict: result.verdict,
        evidence_nodes: result.evidence_nodes ?? [],
      });
      setDeepDive(response.data);
      setDeepDiveTab('summary');
    } catch (error) {
      console.error('Deep dive failed:', error);
      const message =
        error.response?.data?.detail ||
        error.message ||
        'Deep dive could not be generated.';
      setDeepDiveError(message);
    } finally {
      setDeepDiveLoading(false);
    }
  };

  const evidenceNodes = result?.evidence_nodes ?? [];
  const sourceAuthority = result?.source_authority ?? [];
  const supportNodes = evidenceNodes.filter((node) => node.status === 'supports');
  const refuteNodes = evidenceNodes.filter((node) => node.status === 'refutes');
  const neutralNodes = evidenceNodes.filter((node) => node.status === 'neutral');
  const deepDiveReferences = deepDive?.references ?? [];
  const formatEvidenceStatus = (status = 'neutral') => {
    if (status === 'supports') return 'Supporting';
    if (status === 'refutes') return 'Contradicting';
    return 'Relevant';
  };

  return (
    <div className="container">
      <header className="header">
        <h1 className="logo">Truth Finder</h1>
        <div className="search-bar">
          <input
            type="text"
            placeholder="Enter claim to verify... e.g., Italy is an Asian country"
            value={claim}
            onChange={(e) => setClaim(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleVerify()}
          />
          <button onClick={handleVerify} disabled={loading}>
            {loading ? 'Analyzing...' : 'Verify Claim'}
          </button>
          <button
            className="settings-toggle"
            onClick={() => setSettingsOpen(o => !o)}
            title="Adjust minimum source trust thresholds per domain"
            aria-expanded={settingsOpen}
          >
            {settingsOpen ? '▲ Source Filters' : '▼ Domain Trust Thresholds'}
          </button>
        </div>
      </header>

      {settingsOpen && (
        <div className="card settings-panel">
          <div className="settings-header">
            <h3>SOURCE TRUST THRESHOLDS</h3>
            <button
              className="settings-reset"
              onClick={() => {
                const defaults = {};
                Object.entries(domainDefaults).forEach(([domain, val]) => {
                  defaults[domain] = val.min_trust;
                });
                setTrustOverrides(defaults);
              }}
            >
              Reset to defaults
            </button>
          </div>
          <p className="settings-description">
            Raise the slider to admit only high-authority sources for that domain.
            Lower it to include more (potentially lower-quality) sources.
          </p>
          <div className="settings-grid">
            {Object.entries(trustOverrides).map(([domain, value]) => (
              <div key={domain} className="settings-row">
                <label className="settings-label">
                  {DOMAIN_LABELS[domain] ?? domain}
                </label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={value}
                  onChange={e => setTrustOverrides(prev => ({ ...prev, [domain]: parseFloat(e.target.value) }))}
                  className="settings-slider"
                />
                <span className="settings-value">{value.toFixed(2)}</span>
                {domainDefaults[domain] && Math.abs(value - domainDefaults[domain].min_trust) > 0.001 && (
                  <span className="settings-modified" title="Modified from default">●</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {!result && !loading && !error && (
        <div className="card intro-card">
          <div className="intro-heading">
            <h3>START HERE</h3>
            <p>Start with one factual claim. Review the verdict, evidence trail, and source authority before drawing a conclusion.</p>
          </div>
          <div className="surface-preview">
            <div className="preview-item">
              <span className="preview-number">1</span>
              <strong>Verdict</strong>
              <p>True, false, or not enough info.</p>
            </div>
            <div className="preview-item">
              <span className="preview-number">2</span>
              <strong>Evidence Wall</strong>
              <p>Supporting and contradicting snippets.</p>
            </div>
            <div className="preview-item">
              <span className="preview-number">3</span>
              <strong>Sources</strong>
              <p>Authority scores and reference links.</p>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="card" style={{ marginBottom: '20px', border: '1px solid rgba(214, 90, 90, 0.6)' }}>
          <h3>REQUEST ERROR</h3>
          <p style={{ margin: 0, lineHeight: 1.5 }}>{error}</p>
        </div>
      )}

      {result && (
        <div className="dashboard">
          <div className="card verdict-card">
            <h3>VERDICT</h3>
            {result.message && (
              <p style={{ marginTop: 0, marginBottom: '15px', lineHeight: 1.5, opacity: 0.85 }}>
                {result.message}
              </p>
            )}
            <div className={`verdict-badge ${result.verdict.toLowerCase().replace(/\s/g, '-')}`}>
              {result.verdict}
            </div>
            <div className="stat-row">
              <div className="stat-item">
                <span className="stat-value">{result.confidence}%</span>
                <span className="stat-label">Confidence</span>
              </div>
              <div className="stat-item">
                <span className="stat-value">{result.consistency}%</span>
                <span className="stat-label">Consistency</span>
              </div>
            </div>
            <ConfidenceGauge confidence={result.confidence} verdict={result.verdict} />
            <div style ={{ marginTop: '20px' }} className="progress-bg">
              <div className="progress-fill" style={{ width: `${result.consistency}%` }}></div>
            </div>
            <button
              className="deep-dive-button"
              onClick={handleDeepDive}
              disabled={deepDiveLoading || evidenceNodes.length === 0}
            >
              {deepDiveLoading ? 'Preparing Deep Dive...' : 'Deep Dive'}
            </button>
            {deepDiveError && (
              <div className="deep-dive-panel deep-dive-error">
                <strong>Deep Dive Error</strong>
                <p>{deepDiveError}</p>
              </div>
            )}
            {deepDive && (
              <div className="deep-dive-panel">
                <div className="deep-dive-header">
                  <strong>Deep Dive</strong>
                  <span className="deep-dive-tag">{deepDive.llm_used ? 'LLM Summary' : 'Evidence Summary'}</span>
                </div>
                <div className="deep-dive-tabs" role="tablist" aria-label="Deep dive sections">
                  <button
                    className={`deep-dive-tab ${deepDiveTab === 'summary' ? 'active' : ''}`}
                    onClick={() => setDeepDiveTab('summary')}
                    type="button"
                  >
                    Summary
                  </button>
                  <button
                    className={`deep-dive-tab ${deepDiveTab === 'references' ? 'active' : ''}`}
                    onClick={() => setDeepDiveTab('references')}
                    type="button"
                  >
                    Top 5 References
                  </button>
                </div>
                <div className="deep-dive-content">
                  {deepDiveTab === 'summary' && <p>{deepDive.summary}</p>}
                  {deepDiveTab === 'references' && (
                    <div className="references-list">
                      {deepDiveReferences.length === 0 && <p>No references returned.</p>}
                      {deepDiveReferences.map((reference) => (
                        <div
                          key={`${reference.rank}-${reference.source}-${reference.url}`}
                          className={`reference-item ${reference.status}`}
                        >
                          <div className="reference-meta">
                            <span className="reference-source">
                              {reference.rank}. {reference.source}
                            </span>
                            <span className="reference-status">{formatEvidenceStatus(reference.status)}</span>
                          </div>
                          <p>{reference.snippet}</p>
                          {reference.url && reference.url !== '#' && (
                            <a href={reference.url} target="_blank" rel="noreferrer" className="reference-link">
                              Open source
                            </a>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="card evidence-card">
            <h3>EVIDENCE WALL</h3>
            {evidenceNodes.length > 0 && (
              <div style={{ display: 'flex', height: '6px', borderRadius: '4px', overflow: 'hidden', marginBottom: '16px' }}>
                <div style={{ width: `${Math.round((supportNodes.length / evidenceNodes.length) * 100)}%`, background: '#4caf82', transition: 'width 0.8s ease' }} />
                <div style={{ flex: 1, background: '#d65a5a' }} />
              </div>
            )}
            <div className="evidence-grid">
              {evidenceNodes.length === 0 && (
                <div style={{ gridColumn: '1 / -1', textAlign: 'center', opacity: 0.7, padding: '20px' }}>
                  No relevant evidence found to support or refute this claim.
                  {result.search_query && (
                    <>
                      <br />
                      Search query used: <code>{result.search_query}</code>
                    </>
                  )}
                </div>
              )}

              {evidenceNodes.length > 0 && supportNodes.length === 0 && refuteNodes.length === 0 && (
                <div style={{ gridColumn: '1 / -1', opacity: 0.85 }}>
                  <p style={{ marginTop: 0 }}>
                    Sources were found, but none of the retrieved snippets explicitly supported or refuted the claim.
                  </p>
                  {neutralNodes.map((node) => (
                    <a key={node.id} href={node.url} target="_blank" rel="noreferrer" className="evidence-link">
                      <div className="evidence-box" style={{ marginBottom: '15px' }}>
                        <strong>{node.source} -&gt;</strong>
                        <p>{node.text}</p>
                      </div>
                    </a>
                  ))}
                </div>
              )}

              <div className="evidence-col">
                <h4 className="support-text">SUPPORTING ({supportNodes.length})</h4>
                {supportNodes.map((node) => (
                  <a key={node.id} href={node.url} target="_blank" rel="noreferrer" className="evidence-link">
                    <div className="evidence-box support-border">
                      <strong>{node.source} -&gt;</strong>
                      <p>{node.text}</p>
                    </div>
                  </a>
                ))}
              </div>
              <div className="evidence-col">
                <h4 className="refute-text">CONTRADICTING ({refuteNodes.length})</h4>
                {refuteNodes.map((node) => (
                  <a key={node.id} href={node.url} target="_blank" rel="noreferrer" className="evidence-link">
                    <div className="evidence-box refute-border">
                      <strong>{node.source} -&gt;</strong>
                      <p>{node.text}</p>
                    </div>
                  </a>
                ))}
              </div>
            </div>
          </div>

          <div className="card source-card">
            <h3>SOURCE AUTHORITY</h3>
            <div className="source-list">
              {sourceAuthority.length === 0 && <p style={{ opacity: 0.7 }}>No sources.</p>}
              {sourceAuthority.map((src, i) => (
                <div key={i} className="source-item">
                  <div className="source-info">
                    <span>{src.name}</span>
                    <span>{src.score}%</span>
                  </div>
                  <div className="auth-bar-bg">
                    <div className="auth-bar-fill" style={{ width: `${src.score}%` }}></div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {(evidenceNodes.length > 0 || sourceAuthority.length > 1) && (
            <div className="bottom-row">
              {evidenceNodes.length > 0 && (
                <div className="card">
                  <h3>SOURCE DOMAIN BREAKDOWN</h3>
                  <p style={{ opacity: 0.7, marginBottom: '16px', fontSize: '0.85rem' }}>
                    Types of domains backing the retrieved evidence.
                  </p>
                  <DomainBreakdown evidenceNodes={evidenceNodes} />
                </div>
              )}
              {evidenceNodes.length > 0 && (
                <div className="card">
                  <h3>EVIDENCE GRAPH</h3>
                  <p style={{ opacity: 0.7, marginBottom: '12px', fontSize: '0.85rem' }}>
                    Central node&nbsp;=&nbsp;claim&nbsp;&nbsp;|&nbsp;&nbsp;
                    <span style={{ color: '#4caf82' }}>&#9632;</span> Supporting&nbsp;&nbsp;
                    <span style={{ color: '#d65a5a' }}>&#9632;</span> Contradicting&nbsp;&nbsp;
                    <span style={{ color: '#888' }}>&#9632;</span> Neutral&nbsp;&mdash;&nbsp;click a source node to open its URL
                  </p>
                  <EvidenceGraph
                    claim={result.claim ?? claim}
                    verdict={result.verdict}
                    evidenceNodes={evidenceNodes}
                  />
                </div>
              )}
              {sourceAuthority.length > 1 && (
                <div className="card">
                  <h3>AUTHORITY RADAR</h3>
                  <p style={{ opacity: 0.7, marginBottom: '12px', fontSize: '0.85rem' }}>
                    Authority score of each source retrieved for this claim.
                  </p>
                  <SourceRadar sourceAuthority={sourceAuthority} />
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
