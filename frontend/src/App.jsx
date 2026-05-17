import React, { useState } from 'react';
import Sidebar from './components/Sidebar';
import ControlPanel from './pages/ControlPanel';
import DatasetPreview from './pages/DatasetPreview';
import RegressionResults from './pages/RegressionResults';
import EnsembleResults from './pages/EnsembleResults';
import Comparison from './pages/Comparison';

function App() {
  const [activePage, setActivePage] = useState('home');
  const [results, setResults] = useState(null);
  const [isRunning, setIsRunning] = useState(false);

  const renderPage = () => {
    switch (activePage) {
      case 'home':
        return <ControlPanel 
                  setResults={setResults} 
                  isRunning={isRunning} 
                  setIsRunning={setIsRunning} 
               />;
      case 'data':
        return <DatasetPreview results={results} />;
      case 'regression':
        return <RegressionResults results={results} />;
      case 'ensemble':
        return <EnsembleResults results={results} />;
      case 'compare':
        return <Comparison results={results} />;
      default:
        return <ControlPanel setResults={setResults} isRunning={isRunning} setIsRunning={setIsRunning} />;
    }
  };

  return (
    <div className="flex h-screen bg-[#0f172a] text-white font-sans overflow-hidden">
      <Sidebar activePage={activePage} setActivePage={setActivePage} hasResults={!!results} />
      <main className="flex-1 overflow-y-auto p-8 relative">
        {renderPage()}
      </main>
    </div>
  );
}

export default App;
