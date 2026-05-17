import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, BarChart, Bar, Cell } from 'recharts';
import ChartWrapper from '../components/ChartWrapper';
import MetricsTable from '../components/MetricsTable';

export default function EnsembleResults({ results }) {
  const [activeTab, setActiveTab] = useState('random_forest');
  const [visibleLines, setVisibleLines] = useState({
    actual: true,
    random_forest: true,
    xgboost: true,
    gradient_boosting: false,
    adaboost: false,
  });

  if (!results) return null;

  const { ensemble_results, actual_prices, dates, ensemble_comparison } = results;
  const models = Object.keys(ensemble_results);

  // 1. Prepare Chart Data (Actual vs Predicted)
  const chartData = dates.test.map((date, i) => {
    const point = { date, actual: actual_prices.test[i] };
    models.forEach(m => {
      point[m] = ensemble_results[m].test_pred[i];
    });
    return point;
  });

  // 2. Prepare Metrics Table Data
  const metricsData = models.map(m => ({
    id: m,
    model: ensemble_results[m].name,
    ...ensemble_results[m].metrics
  }));

  // 3. Prepare Feature Importance Data
  const importanceData = Object.entries(ensemble_results[activeTab].feature_importances || {})
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 10); // Top 10

  const lineColors = {
    actual: '#ffffff',
    random_forest: '#3b82f6', // blue
    xgboost: '#22c55e',       // green
    gradient_boosting: '#f97316', // orange
    adaboost: '#ef4444'       // red
  };

  const toggleLine = (line) => {
    setVisibleLines(prev => ({ ...prev, [line]: !prev[line] }));
  };

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 pb-12">
      <div>
        <h2 className="text-3xl font-bold text-white">Ensemble Results</h2>
        <p className="text-gray-400 mt-1">Evaluation of 4 tree-based ensemble models and feature importances</p>
      </div>

      {/* Metrics Table */}
      <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
        <h3 className="text-xl font-semibold mb-4 text-cyan-400">Model Performance Metrics</h3>
        <MetricsTable data={metricsData} />
      </div>

      {/* Actual vs Predicted Time Series Chart */}
      <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
        <div className="flex justify-between items-center mb-6">
          <h3 className="text-xl font-semibold text-white">Actual vs Predicted Price (Test Set)</h3>
          <div className="flex flex-wrap gap-3">
            {Object.keys(visibleLines).map(line => (
              <label key={line} className="flex items-center space-x-2 text-sm cursor-pointer hover:bg-[#334155] px-2 py-1 rounded transition-colors">
                <input 
                  type="checkbox" 
                  checked={visibleLines[line]} 
                  onChange={() => toggleLine(line)}
                  className="rounded bg-[#0f172a] border-[#334155] text-teal-500 focus:ring-teal-500 focus:ring-offset-[#1e293b]"
                />
                <span className="capitalize" style={{ color: lineColors[line] }}>
                  {line === 'actual' ? 'Actual' : ensemble_results[line]?.name}
                </span>
              </label>
            ))}
          </div>
        </div>
        <ChartWrapper height={400}>
          <LineChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
            <XAxis dataKey="date" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} minTickGap={30} />
            <YAxis stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} domain={['auto', 'auto']} tickFormatter={val => `₹${val}`} />
            <RechartsTooltip 
              contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
              itemStyle={{ fontSize: '14px' }}
              labelStyle={{ color: '#94a3b8', marginBottom: '4px' }}
              formatter={(value) => [`₹${value.toFixed(2)}`, '']}
            />
            {visibleLines.actual && <Line type="monotone" dataKey="actual" name="Actual Price" stroke={lineColors.actual} strokeWidth={2} dot={false} activeDot={{ r: 6 }} />}
            {visibleLines.random_forest && <Line type="monotone" dataKey="random_forest" name="Random Forest" stroke={lineColors.random_forest} strokeWidth={1.5} dot={false} />}
            {visibleLines.xgboost && <Line type="monotone" dataKey="xgboost" name="XGBoost" stroke={lineColors.xgboost} strokeWidth={1.5} dot={false} />}
            {visibleLines.gradient_boosting && <Line type="monotone" dataKey="gradient_boosting" name="Gradient Boosting" stroke={lineColors.gradient_boosting} strokeWidth={1.5} dot={false} />}
            {visibleLines.adaboost && <Line type="monotone" dataKey="adaboost" name="AdaBoost" stroke={lineColors.adaboost} strokeWidth={1.5} dot={false} />}
          </LineChart>
        </ChartWrapper>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Feature Importance Chart */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg flex flex-col">
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-xl font-semibold text-white">Feature Importances (Top 10)</h3>
            <select 
              value={activeTab} 
              onChange={e => setActiveTab(e.target.value)}
              className="bg-[#0f172a] border border-[#334155] text-sm text-white rounded-lg px-3 py-1.5 focus:outline-none focus:border-cyan-500"
            >
              {models.filter(m => ensemble_results[m].feature_importances).map(m => (
                <option key={m} value={m}>{ensemble_results[m].name}</option>
              ))}
            </select>
          </div>
          <div className="flex-1">
            <ChartWrapper height={350}>
              <BarChart layout="vertical" data={importanceData} margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={true} vertical={false} />
                <XAxis type="number" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                <YAxis dataKey="name" type="category" stroke="#94a3b8" tick={{ fill: '#e2e8f0', fontSize: 11 }} width={120} />
                <RechartsTooltip 
                  cursor={{ fill: '#334155', opacity: 0.4 }}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
                  formatter={(value) => [value.toFixed(4), 'Importance']}
                />
                <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                  {importanceData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={`hsl(180, 100%, ${Math.max(20, 70 - index * 5)}%)`} />
                  ))}
                </Bar>
              </BarChart>
            </ChartWrapper>
          </div>
        </div>

        {/* Ensemble vs Base Comparison Table */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg flex flex-col">
          <h3 className="text-xl font-semibold mb-6 text-white">Ensemble vs Base Model Comparison</h3>
          <p className="text-sm text-gray-400 mb-4">
            Comparing each ensemble model against the best-performing base regression model.
          </p>
          <div className="overflow-x-auto rounded-lg border border-[#334155] flex-1">
            <table className="w-full text-sm text-left text-gray-300 whitespace-nowrap">
              <thead className="text-xs text-gray-400 uppercase bg-[#0f172a]">
                <tr>
                  <th className="px-4 py-3">Ensemble Model</th>
                  <th className="px-4 py-3">Base Model</th>
                  <th className="px-4 py-3 text-right">RMSE Impr.</th>
                  <th className="px-4 py-3 text-right">R² Impr.</th>
                </tr>
              </thead>
              <tbody>
                {ensemble_comparison.map((comp, idx) => (
                  <tr key={idx} className="border-b border-[#334155] hover:bg-[#334155]/50 transition-colors">
                    <td className="px-4 py-3 font-medium text-white">{comp.ensemble_model}</td>
                    <td className="px-4 py-3 text-gray-400">{comp.best_base_model}</td>
                    <td className={`px-4 py-3 text-right font-mono font-medium ${comp.rmse_improvement > 0 ? 'text-green-400' : 'text-red-400'}`}>
                      {comp.rmse_improvement > 0 ? '+' : ''}{comp.rmse_improvement.toFixed(2)}
                    </td>
                    <td className={`px-4 py-3 text-right font-mono font-medium ${comp.r2_improvement > 0 ? 'text-green-400' : 'text-red-400'}`}>
                      {comp.r2_improvement > 0 ? '+' : ''}{comp.r2_improvement.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
