import React, { useState, useMemo } from 'react';

export default function MetricsTable({ data }) {
  const [sortConfig, setSortConfig] = useState({ key: 'test_r2', direction: 'desc' });

  const sortedData = useMemo(() => {
    let sortableItems = [...data];
    if (sortConfig !== null) {
      sortableItems.sort((a, b) => {
        if (a[sortConfig.key] < b[sortConfig.key]) {
          return sortConfig.direction === 'asc' ? -1 : 1;
        }
        if (a[sortConfig.key] > b[sortConfig.key]) {
          return sortConfig.direction === 'asc' ? 1 : -1;
        }
        return 0;
      });
    }
    return sortableItems;
  }, [data, sortConfig]);

  const requestSort = (key) => {
    let direction = 'asc';
    if (sortConfig && sortConfig.key === key && sortConfig.direction === 'asc') {
      direction = 'desc';
    }
    setSortConfig({ key, direction });
  };

  const getSortIcon = (key) => {
    if (!sortConfig || sortConfig.key !== key) return <span className="ml-1 opacity-20">↕</span>;
    return sortConfig.direction === 'asc' ? <span className="ml-1 text-teal-400">↑</span> : <span className="ml-1 text-teal-400">↓</span>;
  };

  // Find min/max for highlighting
  const maxTestR2 = Math.max(...data.map(d => d.test_r2));
  const minTestR2 = Math.min(...data.map(d => d.test_r2));
  const minRmse = Math.min(...data.map(d => d.rmse));
  const maxRmse = Math.max(...data.map(d => d.rmse));

  return (
    <div className="overflow-x-auto rounded-lg border border-[#334155]">
      <table className="w-full text-sm text-left text-gray-300">
        <thead className="text-xs text-gray-400 uppercase bg-[#0f172a]">
          <tr>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors" onClick={() => requestSort('model')}>Model {getSortIcon('model')}</th>
            {data[0]?.type && <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors" onClick={() => requestSort('type')}>Type {getSortIcon('type')}</th>}
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('mse')}>MSE {getSortIcon('mse')}</th>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('rmse')}>RMSE {getSortIcon('rmse')}</th>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('mae')}>MAE {getSortIcon('mae')}</th>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('train_r2')}>Train R² {getSortIcon('train_r2')}</th>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('test_r2')}>Test R² {getSortIcon('test_r2')}</th>
            <th className="px-4 py-3 cursor-pointer hover:text-white transition-colors text-right" onClick={() => requestSort('train_time_ms')}>Time (ms) {getSortIcon('train_time_ms')}</th>
          </tr>
        </thead>
        <tbody>
          {sortedData.map((row, idx) => (
            <tr key={row.model} className="border-b border-[#334155] hover:bg-[#334155]/50 transition-colors">
              <td className="px-4 py-3 font-medium text-white whitespace-nowrap">{row.model}</td>
              {row.type && (
                <td className="px-4 py-3">
                  <span className={`px-2 py-1 rounded text-xs ${row.type === 'Ensemble' ? 'bg-orange-900/50 text-orange-400 border border-orange-500/30' : 'bg-blue-900/50 text-blue-400 border border-blue-500/30'}`}>
                    {row.type}
                  </span>
                </td>
              )}
              <td className="px-4 py-3 text-right font-mono">{row.mse.toFixed(2)}</td>
              <td className={`px-4 py-3 text-right font-mono ${row.rmse === minRmse ? 'text-green-400 font-bold bg-green-900/10' : row.rmse === maxRmse ? 'text-red-400 bg-red-900/10' : ''}`}>
                {row.rmse.toFixed(2)}
              </td>
              <td className="px-4 py-3 text-right font-mono">{row.mae.toFixed(2)}</td>
              <td className="px-4 py-3 text-right font-mono">{row.train_r2.toFixed(4)}</td>
              <td className={`px-4 py-3 text-right font-mono ${row.test_r2 === maxTestR2 ? 'text-green-400 font-bold bg-green-900/10' : row.test_r2 === minTestR2 ? 'text-red-400 bg-red-900/10' : ''}`}>
                {row.test_r2.toFixed(4)}
              </td>
              <td className="px-4 py-3 text-right font-mono text-gray-500">{row.train_time_ms}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
