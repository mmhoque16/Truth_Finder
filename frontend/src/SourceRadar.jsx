import {
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';

export default function SourceRadar({ sourceAuthority }) {
  if (!sourceAuthority || sourceAuthority.length < 2) return null;

  const data = sourceAuthority.map((src) => ({
    source: src.name.length > 12 ? src.name.slice(0, 11) + '…' : src.name,
    score: src.score,
  }));

  return (
    <ResponsiveContainer width="100%" height={240}>
      <RadarChart data={data} margin={{ top: 10, right: 30, bottom: 10, left: 30 }}>
        <PolarGrid stroke="rgba(255,255,255,0.15)" />
        <PolarAngleAxis dataKey="source" tick={{ fill: '#ccc', fontSize: 11 }} />
        <PolarRadiusAxis
          domain={[0, 100]}
          tick={{ fill: '#35a317', fontSize: 9 }}
          tickCount={4}
          angle={30}
        />
        <Radar
          name="Authority"
          dataKey="score"
          stroke="#4caf82"
          fill="#4caf82"
          fillOpacity={0.35}
        />
        <Tooltip
          contentStyle={{ background: '#1e2a40', border: 'none', borderRadius: 6 }}
          labelStyle={{ color: '#fff' }}
          formatter={(v) => [`${v}%`, 'Authority Score']}
        />
      </RadarChart>
    </ResponsiveContainer>
  );
}
