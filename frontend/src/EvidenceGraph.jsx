import { useRef, useEffect, useCallback } from 'react';
import ForceGraph2D from 'react-force-graph-2d';

const STATUS_COLOR = {
  supports: '#4caf82',
  refutes: '#d65a5a',
  neutral: '#888',
};

const VERDICT_COLOR = {
  TRUE: '#4caf82',
  FALSE: '#d65a5a',
  'NOT ENOUGH INFO': '#f0a500',
};

export default function EvidenceGraph({ claim, verdict, evidenceNodes }) {
  const fgRef = useRef();

  const claimId = '__claim__';

  const nodes = [
    {
      id: claimId,
      label: claim.length > 55 ? claim.slice(0, 52) + '…' : claim,
      type: 'claim',
      color: VERDICT_COLOR[verdict] ?? '#888',
      size: 14,
    },
    ...evidenceNodes.map((node) => ({
      id: String(node.id),
      label: node.source,
      type: 'evidence',
      color: STATUS_COLOR[node.status] ?? '#888',
      status: node.status,
      url: node.url,
      text: node.text,
      trustScore: node.trust_score ?? 0.5,
      // Map trust_score [0, 1] → node radius [5, 13]
      size: 5 + Math.round((node.trust_score ?? 0.5) * 8),
    })),
  ];

  const links = evidenceNodes.map((node) => ({
    source: claimId,
    target: String(node.id),
    status: node.status,
    color: STATUS_COLOR[node.status] ?? '#888',
  }));

  const graphData = { nodes, links };

  useEffect(() => {
    if (fgRef.current) {
      setTimeout(() => fgRef.current.zoomToFit(400, 48), 400);
    }
  }, [evidenceNodes]);

  const handleNodeClick = useCallback((node) => {
    if (node.url && node.url !== '#') {
      window.open(node.url, '_blank', 'noreferrer');
    }
  }, []);

  const paintNode = useCallback((node, ctx, globalScale) => {
    const isClaim = node.type === 'claim';
    const radius = node.size;

    // Glow ring for claim node
    if (isClaim) {
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius + 4, 0, 2 * Math.PI);
      ctx.fillStyle = node.color + '33';
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(node.x, node.y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = node.color;
    ctx.fill();

    // Label below node
    const fontSize = Math.max(isClaim ? 5 / globalScale : 4 / globalScale, 2.5);
    ctx.font = `${fontSize}px Sans-Serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#ccc';
    const maxLen = isClaim ? 20 : 12;
    const label =
      node.label.length > maxLen ? node.label.slice(0, maxLen - 1) + '…' : node.label;
    ctx.fillText(label, node.x, node.y + radius + 2);
  }, []);

  return (
    <div style={{ borderRadius: '8px', overflow: 'hidden', background: '#111' }}>
      <ForceGraph2D
        ref={fgRef}
        graphData={graphData}
        nodeCanvasObject={paintNode}
        nodeCanvasObjectMode={() => 'replace'}
        nodeLabel={(node) =>
          node.type === 'claim'
            ? node.label
            : `${node.label} (trust: ${((node.trustScore ?? 0.5) * 100).toFixed(0)}%)\n${node.text?.slice(0, 120) ?? ''}`
        }
        linkColor={(link) => link.color}
        linkWidth={1.5}
        linkDirectionalArrowLength={5}
        linkDirectionalArrowRelPos={1}
        linkDirectionalParticles={2}
        linkDirectionalParticleSpeed={0.004}
        linkDirectionalParticleColor={(link) => link.color}
        onNodeClick={handleNodeClick}
        backgroundColor="#111"
        width={620}
        height={360}
        nodePointerAreaPaint={(node, color, ctx) => {
          const r = node.size;
          ctx.beginPath();
          ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
          ctx.fillStyle = color;
          ctx.fill();
        }}
      />
    </div>
  );
}
