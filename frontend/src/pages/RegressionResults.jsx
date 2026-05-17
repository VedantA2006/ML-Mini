import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, BarChart, Bar, ScatterChart, Scatter, ZAxis } from 'recharts';
import ChartWrapper from '../components/ChartWrapper';
import MetricsTable from '../components/MetricsTable';

export default function RegressionResults({ results }) {
  const [activeTab, setActiveTab] = useState('scatter');
  const [selectedScatterModel, setSelectedScatterModel] = useState('linear');
  const [visibleLines, setVisibleLines] = useState({
    actual: true,
    linear: true,
    ridge: true,
    polynomial: false,
    lasso: false,
    svr: false,
  });

  if (!results) return null;

  const { regression_results, actual_prices, dates } = results;
  const models = Object.keys(regression_results);

  // 1. Prepare Chart Data (Actual vs Predicted)
  const chartData = dates.test.map((date, i) => {
    const point = { date, actual: actual_prices.test[i] };
    models.forEach(m => {
      point[m] = regression_results[m].test_pred[i];
    });
    return point;
  });

  // 2. Prepare Metrics Table Data
  const metricsData = models.map(m => ({
    id: m,
    model: regression_results[m].name,
    ...regression_results[m].metrics
  }));

  // 3. Prepare R2 Comparison Data
  const r2Data = models.map(m => ({
    name: regression_results[m].name,
    Train: regression_results[m].metrics.train_r2,
    Test: regression_results[m].metrics.test_r2,
  }));

  // 4. Prepare Scatter Data
  const scatterData = actual_prices.test.map((actual, i) => ({
    actual,
    predicted: regression_results[selectedScatterModel].test_pred[i]
  }));

  const scatterColors = {
    linear: '#3b82f6', // blue
    ridge: '#22c55e',  // green
    polynomial: '#f97316', // orange
    lasso: '#a855f7', // purple
    svr: '#ef4444' // red
  };

  const lineColors = {
    actual: '#ffffff',
    ...scatterColors
  };

  const toggleLine = (line) => {
    setVisibleLines(prev => ({ ...prev, [line]: !prev[line] }));
  };

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 pb-12">
      <div>
        <h2 className="text-3xl font-bold text-white">Regression Results</h2>
        <p className="text-gray-400 mt-1">Evaluation of 5 base regression models on the test set</p>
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
                  {line === 'actual' ? 'Actual' : regression_results[line]?.name.split(' ')[0]}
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
            {visibleLines.linear && <Line type="monotone" dataKey="linear" name="Linear" stroke={lineColors.linear} strokeWidth={1.5} dot={false} />}
            {visibleLines.ridge && <Line type="monotone" dataKey="ridge" name="Ridge" stroke={lineColors.ridge} strokeWidth={1.5} dot={false} />}
            {visibleLines.polynomial && <Line type="monotone" dataKey="polynomial" name="Polynomial" stroke={lineColors.polynomial} strokeWidth={1.5} dot={false} />}
            {visibleLines.lasso && <Line type="monotone" dataKey="lasso" name="Lasso" stroke={lineColors.lasso} strokeWidth={1.5} dot={false} />}
            {visibleLines.svr && <Line type="monotone" dataKey="svr" name="SVR" stroke={lineColors.svr} strokeWidth={1.5} dot={false} />}
          </LineChart>
        </ChartWrapper>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Train vs Test R2 Bar Chart */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
          <h3 className="text-xl font-semibold mb-6 text-white">Overfitting Analysis (R² Score)</h3>
          <ChartWrapper height={300}>
            <BarChart data={r2Data} margin={{ top: 10, right: 10, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="name" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 11 }} interval={0} angle={-30} textAnchor="end" />
              <YAxis stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} domain={[0, 1]} />
              <RechartsTooltip 
                cursor={{ fill: '#334155', opacity: 0.4 }}
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
                formatter={(value) => [value.toFixed(4), '']}
              />
              <Legend verticalAlign="top" height={36} wrapperStyle={{ color: '#94a3b8' }} />
              <Bar dataKey="Train" fill="#0d9488" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Test" fill="#06b6d4" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ChartWrapper>
        </div>

        {/* Scatter Plot */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg flex flex-col">
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-xl font-semibold text-white">Actual vs Predicted Scatter</h3>
            <select 
              value={selectedScatterModel} 
              onChange={e => setSelectedScatterModel(e.target.value)}
              className="bg-[#0f172a] border border-[#334155] text-sm text-white rounded-lg px-3 py-1.5 focus:outline-none focus:border-cyan-500"
            >
              {models.map(m => <option key={m} value={m}>{regression_results[m].name}</option>)}
            </select>
          </div>
          <div className="flex-1">
            <ChartWrapper height={300}>
              <ScatterChart margin={{ top: 10, right: 10, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis type="number" dataKey="actual" name="Actual" domain={['auto', 'auto']} stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} label={{ value: 'Actual Price', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 12 }} />
                <YAxis type="number" dataKey="predicted" name="Predicted" domain={['auto', 'auto']} stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 12 }} label={{ value: 'Predicted Price', angle: -90, position: 'insideLeft', fill: '#94a3b8', fontSize: 12 }} />
                <ZAxis range={[20, 20]} />
                <RechartsTooltip 
                  cursor={{ strokeDasharray: '3 3' }} 
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#fff' }}
                  formatter={(value) => `₹${value.toFixed(2)}`}
                />
                {/* Perfect prediction diagonal line */}
                <Line type="monotone" dataKey="predicted" stroke="#475569" strokeDasharray="5 5" />
                <Scatter name="Predictions" data={scatterData} fill={scatterColors[selectedScatterModel]} opacity={0.7} />
              </ScatterChart>
            </ChartWrapper>
          </div>
        </div>
      </div>
    </div>
  );
}
