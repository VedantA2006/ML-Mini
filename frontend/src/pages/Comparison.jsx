import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, Cell } from 'recharts';
import ChartWrapper from '../components/ChartWrapper';
import MetricsTable from '../components/MetricsTable';

export default function Comparison({ results }) {
  if (!results) return null;

  const { comparison_table, overfitting_analysis, final_recommendation } = results;

  // Data for RMSE Bar Chart
  const rmseData = [...comparison_table].sort((a, b) => a.rmse - b.rmse);

  // Data for R2 Grouped Bar Chart
  const r2Data = [...comparison_table].sort((a, b) => b.test_r2 - a.test_r2);

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 pb-12">
      <div>
        <h2 className="text-3xl font-bold text-white">Consolidated Comparison & Analysis</h2>
        <p className="text-gray-400 mt-1">Master overview of all 9 models and final conclusion</p>
      </div>

      {/* Final Recommendation Box */}
      <div className="bg-gradient-to-br from-teal-900/40 to-cyan-900/40 p-1 rounded-2xl shadow-2xl relative overflow-hidden">
        <div className="absolute top-0 right-0 p-4 opacity-10">
          <svg className="w-32 h-32 text-white" fill="currentColor" viewBox="0 0 24 24"><path d="M9 16.2L4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4L9 16.2z"/></svg>
        </div>
        <div className="bg-[#1e293b] rounded-xl p-8 border border-cyan-500/30 relative z-10">
          <div className="flex items-center space-x-3 mb-4">
            <span className="flex items-center justify-center w-10 h-10 rounded-full bg-cyan-500/20 text-cyan-400">
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12l2 2 4-4M7.835 4.697a3.42 3.42 0 001.946-.806 3.42 3.42 0 014.438 0 3.42 3.42 0 001.946.806 3.42 3.42 0 013.138 3.138 3.42 3.42 0 00.806 1.946 3.42 3.42 0 010 4.438 3.42 3.42 0 00-.806 1.946 3.42 3.42 0 01-3.138 3.138 3.42 3.42 0 00-1.946.806 3.42 3.42 0 01-4.438 0 3.42 3.42 0 00-1.946-.806 3.42 3.42 0 01-3.138-3.138 3.42 3.42 0 00-.806-1.946 3.42 3.42 0 010-4.438 3.42 3.42 0 00.806-1.946 3.42 3.42 0 013.138-3.138z"></path></svg>
            </span>
            <h3 className="text-2xl font-bold text-white">Final Recommendation: <span className="text-cyan-400">{final_recommendation.best_model}</span></h3>
          </div>
          <p className="text-lg text-gray-300 leading-relaxed max-w-4xl">
            {final_recommendation.reason}
          </p>
          <div className="mt-6 flex gap-6">
            <div className="bg-[#0f172a] px-4 py-2 rounded-lg border border-[#334155]">
              <div className="text-xs text-gray-400">Test R² Score</div>
              <div className="text-xl font-bold text-green-400">{final_recommendation.metrics.test_r2.toFixed(4)}</div>
            </div>
            <div className="bg-[#0f172a] px-4 py-2 rounded-lg border border-[#334155]">
              <div className="text-xs text-gray-400">RMSE (Error)</div>
              <div className="text-xl font-bold text-teal-400">₹{final_recommendation.metrics.rmse.toFixed(2)}</div>
            </div>
            <div className="bg-[#0f172a] px-4 py-2 rounded-lg border border-[#334155]">
              <div className="text-xs text-gray-400">Fit Status</div>
              <div className="text-xl font-bold text-cyan-400">{final_recommendation.metrics.fit_status}</div>
            </div>
          </div>
        </div>
      </div>

      {/* Master Metrics Table */}
      <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
        <h3 className="text-xl font-semibold mb-4 text-white">Master Metrics Table (All 9 Models)</h3>
        <MetricsTable data={comparison_table} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* RMSE Comparison Bar Chart */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-xl font-semibold text-white">RMSE Comparison</h3>
            <span className="text-xs bg-gray-800 text-gray-300 px-2 py-1 rounded">Lower is better</span>
          </div>
          <ChartWrapper height={350}>
            <BarChart data={rmseData} margin={{ top: 10, right: 10, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="model" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 11 }} interval={0} angle={-30} textAnchor="end" />
              <YAxis stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} domain={['auto', 'auto']} tickFormatter={v => `₹${v}`} />
              <RechartsTooltip 
                cursor={{ fill: '#334155', opacity: 0.4 }}
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
                formatter={(value) => [`₹${value.toFixed(2)}`, 'RMSE']}
              />
              <Bar dataKey="rmse" radius={[4, 4, 0, 0]}>
                {rmseData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.type === 'Regression' ? '#3b82f6' : '#f97316'} />
                ))}
              </Bar>
            </BarChart>
          </ChartWrapper>
          <div className="flex justify-center mt-4 space-x-4 text-sm">
            <div className="flex items-center"><span className="w-3 h-3 bg-blue-500 rounded-full mr-2"></span> Regression</div>
            <div className="flex items-center"><span className="w-3 h-3 bg-orange-500 rounded-full mr-2"></span> Ensemble</div>
          </div>
        </div>

        {/* R2 Score Comparison Chart */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-xl font-semibold text-white">R² Score Comparison</h3>
            <span className="text-xs bg-gray-800 text-gray-300 px-2 py-1 rounded">Higher is better (Max 1.0)</span>
          </div>
          <ChartWrapper height={350}>
            <BarChart data={r2Data} margin={{ top: 10, right: 10, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="model" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 11 }} interval={0} angle={-30} textAnchor="end" />
              <YAxis stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} domain={[0, 1]} />
              <RechartsTooltip 
                cursor={{ fill: '#334155', opacity: 0.4 }}
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
                formatter={(value) => [value.toFixed(4), 'R² Score']}
              />
              <Legend verticalAlign="top" height={36} wrapperStyle={{ color: '#94a3b8' }} />
              <Bar dataKey="train_r2" name="Train R²" fill="#0d9488" radius={[4, 4, 0, 0]} />
              <Bar dataKey="test_r2" name="Test R²" fill="#06b6d4" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ChartWrapper>
        </div>
      </div>

      {/* Overfitting Analysis Panel */}
      <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
        <h3 className="text-xl font-semibold mb-6 text-white">Overfitting Analysis Panel</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {overfitting_analysis.map((model, idx) => (
            <div key={idx} className="bg-[#0f172a] p-4 rounded-lg border border-[#334155] hover:border-cyan-500/50 transition-colors">
              <div className="flex justify-between items-start mb-3">
                <h4 className="font-semibold text-white text-sm">{model.model}</h4>
                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                  model.fit_status === 'Good Fit' ? 'bg-green-900/50 text-green-400 border border-green-500/30' :
                  model.fit_status === 'Overfitting' ? 'bg-yellow-900/50 text-yellow-400 border border-yellow-500/30' :
                  'bg-red-900/50 text-red-400 border border-red-500/30'
                }`}>
                  {model.fit_status}
                </span>
              </div>
              <div className="space-y-3">
                <div>
                  <div className="flex justify-between text-xs text-gray-400 mb-1">
                    <span>Train R²</span>
                    <span>{model.train_r2.toFixed(4)}</span>
                  </div>
                  <div className="w-full bg-gray-800 rounded-full h-1.5">
                    <div className="bg-teal-500 h-1.5 rounded-full" style={{ width: `${Math.max(0, model.train_r2 * 100)}%` }}></div>
                  </div>
                </div>
                <div>
                  <div className="flex justify-between text-xs text-gray-400 mb-1">
                    <span>Test R²</span>
                    <span>{model.test_r2.toFixed(4)}</span>
                  </div>
                  <div className="w-full bg-gray-800 rounded-full h-1.5">
                    <div className="bg-cyan-500 h-1.5 rounded-full" style={{ width: `${Math.max(0, model.test_r2 * 100)}%` }}></div>
                  </div>
                </div>
                <div className="flex justify-between items-center text-xs pt-2 border-t border-[#334155]">
                  <span className="text-gray-500">Train-Test Gap:</span>
                  <span className={`font-mono ${model.gap > 0.15 ? 'text-yellow-400' : 'text-green-400'}`}>
                    {(model.gap).toFixed(4)}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
