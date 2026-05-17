import React, { useState, useEffect } from 'react';
import axios from 'axios';

export default function DatasetPreview({ results }) {
  const [previewData, setPreviewData] = useState({ data: [], columns: [] });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (results) {
      axios.get('http://localhost:8000/api/data-preview')
        .then(res => {
          setPreviewData(res.data);
          setLoading(false);
        })
        .catch(err => {
          console.error("Failed to fetch data preview", err);
          setLoading(false);
        });
    }
  }, [results]);

  if (!results) return null;

  const { dataset_info } = results;

  return (
    <div className="max-w-6xl mx-auto space-y-8 animate-in fade-in duration-500 pb-12">
      <div>
        <h2 className="text-3xl font-bold text-white">Dataset & Preprocessing</h2>
        <p className="text-gray-400 mt-1">Raw data, engineered features, and pipeline summary</p>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-[#1e293b] p-4 rounded-xl border border-[#334155] text-center">
          <div className="text-sm text-gray-400 mb-1">Ticker</div>
          <div className="text-2xl font-bold text-cyan-400">{dataset_info.ticker}</div>
        </div>
        <div className="bg-[#1e293b] p-4 rounded-xl border border-[#334155] text-center">
          <div className="text-sm text-gray-400 mb-1">Total Rows</div>
          <div className="text-2xl font-bold text-white">{dataset_info.total_rows.toLocaleString()}</div>
        </div>
        <div className="bg-[#1e293b] p-4 rounded-xl border border-[#334155] text-center">
          <div className="text-sm text-gray-400 mb-1">Features</div>
          <div className="text-2xl font-bold text-white">{dataset_info.features}</div>
        </div>
        <div className="bg-[#1e293b] p-4 rounded-xl border border-[#334155] text-center">
          <div className="text-sm text-gray-400 mb-1">Date Range</div>
          <div className="text-sm font-semibold text-white mt-1">
            {dataset_info.date_range.start} <br />to {dataset_info.date_range.end}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Preprocessing Stepper */}
        <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
          <h3 className="text-xl font-semibold mb-6 text-teal-400">Preprocessing Pipeline</h3>
          <ol className="relative border-l border-[#334155] ml-3 space-y-6">
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-teal-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-teal-400 text-xs font-bold border border-teal-500">1</span>
              <h4 className="font-semibold text-white">Fetch Data</h4>
              <p className="text-sm text-gray-400 mt-1">OHLCV data from Yahoo Finance via yfinance</p>
            </li>
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-teal-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-teal-400 text-xs font-bold border border-teal-500">2</span>
              <h4 className="font-semibold text-white">Feature Engineering</h4>
              <p className="text-sm text-gray-400 mt-1">Lag, rolling stats, RSI, MACD, and volume</p>
            </li>
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-teal-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-teal-400 text-xs font-bold border border-teal-500">3</span>
              <h4 className="font-semibold text-white">Clean Data</h4>
              <p className="text-sm text-gray-400 mt-1">Drop NaN rows produced by shifts/rolling windows</p>
            </li>
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-teal-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-teal-400 text-xs font-bold border border-teal-500">4</span>
              <h4 className="font-semibold text-white">Target Definition</h4>
              <p className="text-sm text-gray-400 mt-1">Shift Close price by -1 for Next_Close</p>
            </li>
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-cyan-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-cyan-400 text-xs font-bold border border-cyan-500">5</span>
              <h4 className="font-semibold text-white">Train/Test Split</h4>
              <p className="text-sm text-gray-400 mt-1">Time-based 80/20 split (Strictly no shuffling)</p>
            </li>
            <li className="pl-6">
              <span className="absolute flex items-center justify-center w-6 h-6 bg-cyan-900 rounded-full -left-3 ring-4 ring-[#1e293b] text-cyan-400 text-xs font-bold border border-cyan-500">6</span>
              <h4 className="font-semibold text-white">Scaling</h4>
              <p className="text-sm text-gray-400 mt-1">StandardScaler (fit on train only, transform both)</p>
            </li>
          </ol>
        </div>

        {/* Features Table */}
        <div className="lg:col-span-2 bg-[#1e293b] rounded-xl border border-[#334155] shadow-lg overflow-hidden flex flex-col">
          <div className="p-6 border-b border-[#334155] bg-[#1e293b]">
            <h3 className="text-xl font-semibold text-cyan-400">Engineered Features</h3>
          </div>
          <div className="overflow-y-auto flex-1 p-0">
            <table className="w-full text-sm text-left text-gray-300">
              <thead className="text-xs text-gray-400 uppercase bg-[#0f172a] sticky top-0">
                <tr>
                  <th className="px-6 py-3">Feature Name</th>
                  <th className="px-6 py-3">Type</th>
                  <th className="px-6 py-3">Description</th>
                </tr>
              </thead>
              <tbody>
                {dataset_info.feature_descriptions.map((feat, idx) => (
                  <tr key={idx} className="border-b border-[#334155] hover:bg-[#334155]/50 transition-colors">
                    <td className="px-6 py-3 font-medium text-white">{feat.name}</td>
                    <td className="px-6 py-3">
                      <span className={`px-2 py-1 rounded text-xs ${
                        feat.type === 'Target' ? 'bg-purple-900/50 text-purple-300 border border-purple-500/30' :
                        feat.type === 'Lag' ? 'bg-blue-900/50 text-blue-300 border border-blue-500/30' :
                        feat.type === 'Rolling' ? 'bg-green-900/50 text-green-300 border border-green-500/30' :
                        'bg-orange-900/50 text-orange-300 border border-orange-500/30'
                      }`}>
                        {feat.type}
                      </span>
                    </td>
                    <td className="px-6 py-3 text-gray-400">{feat.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Train/Test Split Visual */}
      <div className="bg-[#1e293b] p-6 rounded-xl border border-[#334155] shadow-lg">
        <h3 className="text-lg font-semibold mb-4 text-white">Time-based Split Validation</h3>
        <div className="flex h-8 rounded-lg overflow-hidden mb-2">
          <div className="bg-teal-500/80 flex items-center justify-center text-xs font-bold text-teal-900" style={{ width: '80%' }}>
            TRAIN SET (80% - {dataset_info.train_size} samples)
          </div>
          <div className="bg-cyan-500/80 flex items-center justify-center text-xs font-bold text-cyan-900" style={{ width: '20%' }}>
            TEST SET (20% - {dataset_info.test_size} samples)
          </div>
        </div>
        <div className="flex justify-between text-xs text-gray-500 px-1">
          <span>{dataset_info.date_range.start}</span>
          <span className="text-gray-300 font-medium bg-[#334155] px-2 py-1 rounded -mt-2 border border-gray-600 shadow-lg">Split: {dataset_info.split_date}</span>
          <span>{dataset_info.date_range.end}</span>
        </div>
      </div>

      {/* Data Preview Table */}
      <div className="bg-[#1e293b] rounded-xl border border-[#334155] shadow-lg overflow-hidden">
        <div className="p-6 border-b border-[#334155] flex justify-between items-center">
          <h3 className="text-xl font-semibold text-white">Data Preview (Last 15 rows)</h3>
          {loading && <span className="text-sm text-cyan-400 animate-pulse">Loading data...</span>}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left text-gray-300 whitespace-nowrap">
            <thead className="text-xs text-gray-400 uppercase bg-[#0f172a]">
              <tr>
                {previewData.columns.map(col => (
                  <th key={col} className={`px-4 py-3 ${col === 'Next_Close' ? 'bg-purple-900/20 text-purple-300' : ''}`}>{col}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {previewData.data.map((row, idx) => (
                <tr key={idx} className="border-b border-[#334155] hover:bg-[#334155]/50">
                  {previewData.columns.map(col => (
                    <td key={col} className={`px-4 py-2 ${col === 'Date' ? 'font-medium text-gray-400 border-r border-[#334155] bg-[#0f172a]/50' : col === 'Next_Close' ? 'bg-purple-900/10 text-purple-200 font-medium' : ''}`}>
                      {typeof row[col] === 'number' ? row[col].toFixed(4) : row[col]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
