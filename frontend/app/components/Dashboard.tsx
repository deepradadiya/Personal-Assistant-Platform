'use client'

import { useState, useEffect } from 'react'
import axios from 'axios'
import { 
  CpuChipIcon, 
  CloudIcon, 
  ChartBarIcon,
  UserGroupIcon 
} from '@heroicons/react/24/outline'

interface ServiceStatus {
  status: string
  response_time_ms?: number
  error?: string
}

interface ServicesStatus {
  [key: string]: ServiceStatus
}

export default function Dashboard() {
  const [servicesStatus, setServicesStatus] = useState<ServicesStatus>({})
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchServicesStatus()
    const interval = setInterval(fetchServicesStatus, 30000) // Refresh every 30 seconds
    return () => clearInterval(interval)
  }, [])

  const fetchServicesStatus = async () => {
    try {
      const response = await axios.get(`${process.env.NEXT_PUBLIC_API_URL}/services/status`)
      setServicesStatus(response.data.services)
    } catch (error) {
      console.error('Error fetching services status:', error)
    } finally {
      setLoading(false)
    }
  }

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'healthy':
        return 'text-green-600 bg-green-100'
      case 'unhealthy':
        return 'text-yellow-600 bg-yellow-100'
      case 'unreachable':
        return 'text-red-600 bg-red-100'
      default:
        return 'text-gray-600 bg-gray-100'
    }
  }

  const services = [
    { 
      key: 'multimodal', 
      name: 'Multimodal AI', 
      description: 'Image, audio, video, and text processing',
      icon: CpuChipIcon 
    },
    { 
      key: 'recommendation', 
      name: 'Recommendations', 
      description: 'Personalized content recommendations',
      icon: UserGroupIcon 
    },
    { 
      key: 'search', 
      name: 'Search Engine', 
      description: 'Vector and text-based search',
      icon: CloudIcon 
    },
    { 
      key: 'llm', 
      name: 'LLM Service', 
      description: 'Chat, Q&A, and summarization',
      icon: ChartBarIcon 
    },
  ]

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-2xl font-bold text-gray-900 mb-6">Platform Overview</h2>
        
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {services.map((service) => {
            const status = servicesStatus[service.key]
            const Icon = service.icon
            
            return (
              <div key={service.key} className="bg-gray-50 rounded-lg p-4">
                <div className="flex items-center justify-between mb-3">
                  <Icon className="w-8 h-8 text-gray-600" />
                  <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                    status ? getStatusColor(status.status) : 'text-gray-600 bg-gray-100'
                  }`}>
                    {status?.status || 'Unknown'}
                  </span>
                </div>
                
                <h3 className="font-semibold text-gray-900 mb-1">{service.name}</h3>
                <p className="text-sm text-gray-600 mb-2">{service.description}</p>
                
                {status?.response_time_ms && (
                  <p className="text-xs text-gray-500">
                    Response: {Math.round(status.response_time_ms)}ms
                  </p>
                )}
                
                {status?.error && (
                  <p className="text-xs text-red-600 mt-1">
                    Error: {status.error}
                  </p>
                )}
              </div>
            )
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Quick Actions</h3>
          <div className="space-y-3">
            <button className="w-full text-left p-3 rounded-lg border border-gray-200 hover:bg-gray-50 transition-colors">
              <div className="font-medium text-gray-900">Upload Content</div>
              <div className="text-sm text-gray-600">Process images, audio, or documents</div>
            </button>
            <button className="w-full text-left p-3 rounded-lg border border-gray-200 hover:bg-gray-50 transition-colors">
              <div className="font-medium text-gray-900">Start Chat</div>
              <div className="text-sm text-gray-600">Ask questions and get AI responses</div>
            </button>
            <button className="w-full text-left p-3 rounded-lg border border-gray-200 hover:bg-gray-50 transition-colors">
              <div className="font-medium text-gray-900">Search Content</div>
              <div className="text-sm text-gray-600">Find relevant information quickly</div>
            </button>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">System Health</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-600">Overall Status</span>
              <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                Object.values(servicesStatus).every(s => s.status === 'healthy')
                  ? 'text-green-600 bg-green-100'
                  : 'text-yellow-600 bg-yellow-100'
              }`}>
                {Object.values(servicesStatus).every(s => s.status === 'healthy') 
                  ? 'All Systems Operational' 
                  : 'Some Issues Detected'
                }
              </span>
            </div>
            
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-600">Active Services</span>
              <span className="text-sm font-medium text-gray-900">
                {Object.values(servicesStatus).filter(s => s.status === 'healthy').length} / {Object.keys(servicesStatus).length}
              </span>
            </div>
            
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-600">Average Response Time</span>
              <span className="text-sm font-medium text-gray-900">
                {Object.values(servicesStatus)
                  .filter(s => s.response_time_ms)
                  .reduce((acc, s) => acc + (s.response_time_ms || 0), 0) / 
                 Object.values(servicesStatus).filter(s => s.response_time_ms).length || 0
                }ms
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}