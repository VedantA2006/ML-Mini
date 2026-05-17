import React, { useState } from 'react';
import axios from 'axios';

const tickers = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS"];

export default function ControlPanel({ setResults, isRunning, setIsRunning }) {
  const [config, setConfig] = useState({
    ticker: 'RELIANCE.NS',
    start_date: '',
    end_date: ''
  });
  
  const [progressStep, setProgressStep] = useState(-1);
  const [error, setError] = useState(null);

  const steps = [
    "Fetching stock data...",
    "Engineering features...",
    "Training Linear Regression...",
    "Training Ridge Regression...",
    "Training Polynomial Regression...",
    "Training Lasso Regression...",
    "Training SVR...",
    "Training Random Forest...",
    "Training XGBoost...",
    "Training Gradient Boosting...",
    "Training AdaBoost...",
    "Evaluating all models...",
    "Done!"
  ];



  const handleRun = async () => {
    setIsRunning(true);
    setResults(null);
    setError(null);
    setProgressStep(0);

    // Simulate progress visually while actual API call happens
    const interval = setInterval(() => {
      setProgressStep(prev => {
        if (prev >= steps.length - 2) {
          clearInterval(interval);
          return prev;
        }
        return prev + 1;
      });
    }, 800);

    try {
      const response = await axios.post('http://localhost:8000/api/run', {
        ticker: config.ticker,
        start_date: config.start_date || null,
        end_date: config.end_date || null
      });
      
      clearInterval(interval);
      setProgressStep(steps.length - 1); // Done
      setResults(response.data);
      
      setTimeout(() => {
        setIsRunning(false);
      }, 1000);
      
    } catch (err) {
      clearInterval(interval);
      setIsRunning(false);
      setProgressStep(-1);
      setError(err.response?.data?.detail || err.message || "Failed to run analysis");
    }
  };

  return (
    <div className="max-w-5xl mx-auto space-y-8 animate-in fade-in duration-500">
      <div className="text-center space-y-2">
        <h1 className="text-4xl font-extrabold tracking-tight text-white">Stock Market Trend Prediction</h1>
        <p className="text-gray-400">Machine Learning Dashboard</p>
      </div>

      <div className="max-w-2xl mx-auto">

        {/* Configuration Card */}
        <div className="bg-[#1e293b] rounded-xl p-6 border border-[#334155] shadow-lg flex flex-col">
          <h2 className="text-xl font-semibold mb-4 text-cyan-400 border-b border-[#334155] pb-2">Analysis Configuration</h2>
          <div className="space-y-5 flex-1">
            <div>
              <label className="block text-sm text-gray-300 mb-1">Ticker Symbol</label>
              <select 
                value={config.ticker} 
                onChange={(e) => setConfig({...config, ticker: e.target.value})}
                disabled={isRunning}
                className="w-full bg-[#0f172a] border border-[#334155] rounded-lg px-4 py-3 focus:outline-none focus:border-cyan-500 disabled:opacity-50"
              >
                {tickers.map(t => <option key={t} value={t}>{t}</option>)}
              </select>
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm text-gray-300 mb-1">Start Date (Optional)</label>
                <input type="date" value={config.start_date} onChange={(e) => setConfig({...config, start_date: e.target.value})} disabled={isRunning} className="w-full bg-[#0f172a] border border-[#334155] rounded-lg px-4 py-3 text-sm focus:outline-none focus:border-cyan-500 disabled:opacity-50 [color-scheme:dark]" />
              </div>
              <div>
                <label className="block text-sm text-gray-300 mb-1">End Date (Optional)</label>
                <input type="date" value={config.end_date} onChange={(e) => setConfig({...config, end_date: e.target.value})} disabled={isRunning} className="w-full bg-[#0f172a] border border-[#334155] rounded-lg px-4 py-3 text-sm focus:outline-none focus:border-cyan-500 disabled:opacity-50 [color-scheme:dark]" />
              </div>
            </div>
          </div>
          
          <div className="mt-6 pt-6 border-t border-[#334155]">
            <button 
              onClick={handleRun}
              disabled={isRunning}
              className="w-full py-4 rounded-lg bg-gradient-to-r from-teal-500 to-cyan-500 hover:from-teal-400 hover:to-cyan-400 text-white font-bold text-lg shadow-lg hover:shadow-cyan-500/25 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex justify-center items-center"
            >
              {isRunning ? (
                <><svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg> Running Analysis...</>
              ) : "Run Full ML Pipeline"}
            </button>
          </div>
        </div>
      </div>

      {/* Error Message */}
      {error && (
        <div className="bg-red-500/10 border border-red-500/50 text-red-400 px-6 py-4 rounded-lg flex items-start">
          <svg className="w-6 h-6 mr-3 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
          <div>
            <h3 className="font-bold">Error</h3>
            <p className="text-sm mt-1">{error}</p>
          </div>
        </div>
      )}

      {/* Progress Indicator */}
      {isRunning && (
        <div className="bg-[#1e293b] rounded-xl p-6 border border-[#334155] shadow-lg">
          <h3 className="text-lg font-semibold mb-4 flex items-center">
            <span className="relative flex h-3 w-3 mr-3">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-cyan-500"></span>
            </span>
            Execution Progress
          </h3>
          <div className="space-y-2">
            {steps.map((step, idx) => (
              <div key={idx} className={`flex items-center text-sm transition-all duration-300 ${idx < progressStep ? 'text-teal-400' : idx === progressStep ? 'text-white font-medium scale-105 origin-left' : 'text-gray-600'}`}>
                {idx < progressStep ? (
                  <svg className="w-4 h-4 mr-3 text-teal-500 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd"></path></svg>
                ) : idx === progressStep ? (
                  <svg className="animate-spin w-4 h-4 mr-3 text-cyan-500 flex-shrink-0" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                ) : (
                  <span className="w-4 h-4 mr-3 border border-gray-600 rounded-full flex-shrink-0"></span>
                )}
                {step}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
