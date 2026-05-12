// Pure SVG semicircular gauge; no extra library needed.
const FALSE_ZONE = { start: -180, end: -120 };
const UNCERTAIN_ZONE = { start: -120, end: -60 };
const TRUE_ZONE = { start: -60, end: 0 };

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function getNeedleColor(verdict, confidence) {
  if (verdict === 'FALSE') return '#d65a5a';
  if (verdict === 'TRUE') return '#4caf82';
  if (verdict === 'NOT ENOUGH INFO') return '#f0a500';

  if (confidence <= 33) return '#d65a5a';
  if (confidence <= 66) return '#f0a500';
  return '#4caf82';
}

function getNeedleAngle(confidence, verdict) {
  const normalizedConfidence = clamp(Number(confidence) || 0, 0, 100);
  const confidenceProgress = clamp((normalizedConfidence - 50) / 50, 0, 1);

  if (verdict === 'FALSE') {
    return FALSE_ZONE.end + confidenceProgress * (FALSE_ZONE.start - FALSE_ZONE.end);
  }

  if (verdict === 'TRUE') {
    return TRUE_ZONE.start + confidenceProgress * (TRUE_ZONE.end - TRUE_ZONE.start);
  }

  if (verdict === 'NOT ENOUGH INFO') {
    return (UNCERTAIN_ZONE.start + UNCERTAIN_ZONE.end) / 2;
  }

  return -180 + (normalizedConfidence / 100) * 180;
}

export default function ConfidenceGauge({ confidence = 0, verdict = '' }) {
  const cx = 110;
  const cy = 110;
  const r = 80;

  const angleDeg = getNeedleAngle(confidence, verdict);
  const angleRad = (angleDeg * Math.PI) / 180;
  const needleX = cx + r * 0.75 * Math.cos(angleRad);
  const needleY = cy + r * 0.75 * Math.sin(angleRad);
  const color = getNeedleColor(verdict, confidence);

  function arcPath(startDeg, endDeg, innerR, outerR) {
    const toRad = (d) => (d * Math.PI) / 180;
    const x1 = cx + outerR * Math.cos(toRad(startDeg));
    const y1 = cy + outerR * Math.sin(toRad(startDeg));
    const x2 = cx + outerR * Math.cos(toRad(endDeg));
    const y2 = cy + outerR * Math.sin(toRad(endDeg));
    const x3 = cx + innerR * Math.cos(toRad(endDeg));
    const y3 = cy + innerR * Math.sin(toRad(endDeg));
    const x4 = cx + innerR * Math.cos(toRad(startDeg));
    const y4 = cy + innerR * Math.sin(toRad(startDeg));
    return `M${x1},${y1} A${outerR},${outerR} 0 0,1 ${x2},${y2} L${x3},${y3} A${innerR},${innerR} 0 0,0 ${x4},${y4} Z`;
  }

  return (
    <svg width="220" height="140" style={{ display: 'block', margin: '0 auto' }}>
      <style>{`line.needle { transition: x2 0.6s ease, y2 0.6s ease; }`}</style>
      <path d={arcPath(-180, -120, 65, 82)} fill="#d65a5a" opacity="0.85" />
      <path d={arcPath(-120, -60, 65, 82)} fill="#f0a500" opacity="0.85" />
      <path d={arcPath(-60, 0, 65, 82)} fill="#4caf82" opacity="0.85" />

      <text x="18" y="120" fill="#d65a5a" fontSize="9" fontWeight="600">FALSE</text>
      <text x="110" y="20" fill="#ffffff" fontSize="9" fontWeight="700" textAnchor="middle" stroke="#1a1a1a" strokeWidth="3" paintOrder="stroke">UNCERTAIN</text>
      <text x="202" y="120" fill="#4caf82" fontSize="9" fontWeight="600" textAnchor="end">TRUE</text>

      <line
        className="needle"
        x1={cx}
        y1={cy}
        x2={needleX}
        y2={needleY}
        stroke={color}
        strokeWidth="3"
        strokeLinecap="round"
      />
      <circle cx={cx} cy={cy} r="5" fill={color} />

      <text x={cx} y={cy + 22} textAnchor="middle" fill="#fff" fontSize="14" fontWeight="700">
        {confidence}%
      </text>
    </svg>
  );
}
