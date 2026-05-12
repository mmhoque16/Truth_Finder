const DOMAIN_TYPES = [
  { key: 'wikipedia', label: 'Wikipedia', color: '#6ea8fe', test: (h) => h.includes('wikipedia') || h.includes('wiki') },
  { key: 'gov',       label: 'Government', color: '#4caf82', test: (h) => h.endsWith('.gov') || h.includes('.gov.') },
  { key: 'edu',       label: 'Academic',   color: '#a78bfa', test: (h) => h.endsWith('.edu') || h.includes('.edu.') },
  { key: 'org',       label: 'Non-profit', color: '#f0a500', test: (h) => h.endsWith('.org') || h.includes('.org.') },
  { key: 'com',       label: 'Commercial', color: '#888',    test: (h) => h.endsWith('.com') || h.includes('.com.') },
];

function classify(url) {
  try {
    const hostname = new URL(url).hostname.toLowerCase().replace(/^www\./, '');
    for (const type of DOMAIN_TYPES) {
      if (type.test(hostname)) return type.key;
    }
  } catch {
    // ignore unparseable URLs
  }
  return 'other';
}

export default function DomainBreakdown({ evidenceNodes }) {
  const nodes = (evidenceNodes ?? []).filter((n) => n.url && n.url !== '#');
  if (nodes.length === 0) return null;

  // Count per category
  const counts = {};
  for (const node of nodes) {
    const key = classify(node.url);
    counts[key] = (counts[key] || 0) + 1;
  }

  const total = nodes.length;
  const allTypes = [
    ...DOMAIN_TYPES,
    { key: 'other', label: 'Other', color: '#555' },
  ].filter((t) => counts[t.key]);

  return (
    <div>
      {/* Stacked horizontal bar */}
      <div style={{ display: 'flex', height: '24px', borderRadius: '6px', overflow: 'hidden', marginBottom: '20px' }}>
        {allTypes.map((t) => (
          <div
            key={t.key}
            title={`${t.label}: ${counts[t.key]} source${counts[t.key] > 1 ? 's' : ''}`}
            style={{
              width: `${(counts[t.key] / total) * 100}%`,
              background: t.color,
              transition: 'width 0.8s ease',
            }}
          />
        ))}
      </div>

      {/* Legend rows */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        {allTypes.map((t) => {
          const pct = Math.round((counts[t.key] / total) * 100);
          return (
            <div key={t.key} style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <div style={{ width: '12px', height: '12px', borderRadius: '3px', background: t.color, flexShrink: 0 }} />
              <span style={{ flex: 1, fontSize: '0.88rem' }}>{t.label}</span>
              <span style={{ fontSize: '0.8rem', opacity: 0.7 }}>{counts[t.key]} source{counts[t.key] > 1 ? 's' : ''}</span>
              <div style={{ width: '80px', background: 'rgba(255,255,255,0.12)', borderRadius: '4px', height: '6px', overflow: 'hidden' }}>
                <div style={{ width: `${pct}%`, background: t.color, height: '100%', transition: 'width 0.8s ease' }} />
              </div>
              <span style={{ fontSize: '0.78rem', opacity: 0.6, width: '32px', textAlign: 'right' }}>{pct}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
