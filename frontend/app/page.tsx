'use client'

import { useState } from 'react'
import Navigation from './components/Navigation'
import EnhancedDashboard from './components/EnhancedDashboard'
import Chat from './components/Chat'
import Upload from './components/Upload'
import Search from './components/Search'
import Analytics from './components/Analytics'
import Recommendations from './components/Recommendations'
import ModelMetrics from './components/ModelMetrics'
import SystemMonitoring from './components/SystemMonitoring'

export default function Home() {
  const [activeTab, setActiveTab] = useState('dashboard')

  const renderContent = () => {
    switch (activeTab) {
      case 'dashboard':
        return <EnhancedDashboard />
      case 'upload':
        return <Upload />
      case 'search':
        return <Search />
      case 'recommendations':
        return <Recommendations />
      case 'chat':
        return <Chat />
      case 'model-metrics':
        return <ModelMetrics />
      case 'system-monitoring':
        return <SystemMonitoring />
      case 'analytics':
        return <Analytics />
      default:
        return <EnhancedDashboard />
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <Navigation activeTab={activeTab} setActiveTab={setActiveTab} />
      <main className="container mx-auto px-4 py-8 max-w-7xl">
        {renderContent()}
      </main>
    </div>
  )
}