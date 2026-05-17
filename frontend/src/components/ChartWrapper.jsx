import React from 'react';
import { ResponsiveContainer } from 'recharts';

export default function ChartWrapper({ children, height = 400 }) {
  return (
    <div style={{ width: '100%', height: `${height}px` }} className="relative">
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}
