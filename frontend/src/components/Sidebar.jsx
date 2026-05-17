import React from 'react';

const navItems = [
  { id: 'home', label: 'Home (Control Panel)' },
  { id: 'data', label: 'Dataset & Preprocessing' },
  { id: 'regression', label: 'Regression Results' },
  { id: 'ensemble', label: 'Ensemble Results' },
  { id: 'compare', label: 'Comparison & Analysis' },
];

export default function Sidebar({ activePage, setActivePage, hasResults }) {
  return (
    <div className="w-64 bg-[#1e293b] border-r border-[#334155] flex flex-col h-full shadow-lg">
      <div className="p-6 border-b border-[#334155]">
        <h1 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-teal-400 to-cyan-400">
          ML Stock Predictor
        </h1>
        <p className="text-xs text-gray-400 mt-1">Machine Learning Dashboard</p>
      </div>
      
      <nav className="flex-1 overflow-y-auto py-4">
        <ul>
          {navItems.map((item) => {
            const isDisabled = !hasResults && item.id !== 'home';
            const isActive = activePage === item.id;
            
            return (
              <li key={item.id} className="mb-1 px-3">
                <button
                  onClick={() => setActivePage(item.id)}
                  disabled={isDisabled}
                  className={`w-full text-left px-4 py-2.5 rounded-lg transition-colors duration-200 flex items-center ${
                    isActive 
                      ? 'bg-teal-500/20 text-teal-300 font-medium border border-teal-500/30' 
                      : isDisabled 
                        ? 'text-gray-500 cursor-not-allowed opacity-50' 
                        : 'text-gray-300 hover:bg-[#334155] hover:text-white'
                  }`}
                >
                  {item.label}
                  {isDisabled && <span className="ml-auto text-[10px] bg-[#334155] px-2 py-0.5 rounded text-gray-400">Lock</span>}
                </button>
              </li>
            );
          })}
        </ul>
      </nav>
      
      <div className="p-4 border-t border-[#334155] text-xs text-center text-gray-500">
        Stock Market Trend Predictor
      </div>
    </div>
  );
}
