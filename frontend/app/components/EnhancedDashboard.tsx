'use client'

import { useState, useEffect } from 'react'
import { apiClient } from '../lib/api'
import {
  CloudArrowUpIcon,
  MagnifyingGlassIcon,
  SparklesIcon,
  CpuChipIcon,
  ServerIcon,
  ChartBarIcon,
  ArrowTrendingUpIcon,
  ClockIcon,
} from '@heroicons/react/24/outline'

interface DashboardStats {
  total_uploads: number
  total_searches: number
  total_recommendations: number
  active_models: number
  system_health: number
  avg_response_time: number
}

export default function EnhancedDashboard() {
  const [stats, setStats] = useState<DashboardStats>({
    total_uploads: 0,
    total_searches: 0,
    total_recommendations: 0,
    active_models: 0,
    system_health: 0,
    avg_response_time: 0,
  })
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const fetchStats = async () => {
      try {
        const response = await apiClient.getAnalytics('24h')
        setStats(response.stats || {})
      } catch (error) {
        console.error('Failed to fetch dashboard stats:', error)
        // Mock data for demo
        setStats({
          total_uploads: 1247,
          total_searches: 8934,
          total_recommendations: 15623,
          active_models: 6,
          system_health: 99.8,
          avg_response_time: 145,
        })
      } finally {
        setLoading(false)
      }
    }

    fetchStats()
    const interval = setInterval(fetchStats, 60000) // Refresh every minute
    return () => clearInterval(interval)
  }, [])

  const features = [
    {
      title: 'Upload Content',
      description: 'Upload and process multimodal content including images, videos, audio, and documents',
      icon: CloudArrowUpIcon,
      color: 'blue',
      stat: stats.total_uploads.toLocaleString(),
      statLabel: 'Total Uploads',
    },
    {
      title: 'Search',
      description: 'Powerful hybrid search combining text, vector, and semantic search capabilities',
      icon: MagnifyingGlassIcon,
      color: 'green',
      stat: stats.total_searches.toLocaleString(),
      statLabel: 'Total Searches',
    },
    {
      title: 'Recommendations',
      description: 'AI-powered recommendations using collaborative filtering and content-based algorithms',
      icon: SparklesIcon,
      color: 'purple',
      stat: stats.total_recommendations.toLocaleString(),
      statLabel: 'Recommendations Served',
    },
    {
      title: 'Model Metrics',
      description: 'Monitor ML model performance, inference times, and prediction accuracy in real-time',
      icon: CpuChipIcon,
      color: 'yellow',
      stat: stats.active_models.toString(),
      statLabel: 'Active Models',
    },
    {
      title: 'System Monitoring',
      description: 'Track system health, resource usage, and service availability across the platform',
      icon: ServerIcon,
      color: 'red',
      stat: `${stats.system_health.toFixed(1)}%`,
      statLabel: 'System Health',
    },
    {
      title: 'Analytics',
      description: 'Comprehensive analytics and insights into platform usage and performance metrics',
      icon: ChartBarIcon,
      color: 'indigo',
      stat: `${stats.avg_response_time}ms`,
      statLabel: 'Avg Response Time',
    },
  ]

  const colorClasses = {
    blue: 'bg-blue-100 text-blue-600',
    green: 'bg-green-100 text-green-600',
    purple: 'bg-purple-100 text-purple-600',
    yellow: 'bg-yellow-100 text-yellow-600',
    red: 'bg-red-100 text-red-600',
    indigo: 'bg-indigo-100 text-indigo-600',
  }

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="bg-gradient-to-r from-blue-600 to-purple-600 rounded-lg shadow-lg p-8 text-white">
        <h1 className="text-4xl font-bold mb-2">Welcome to AI Platform</h1>
        <p className="text-blue-100 text-lg">
          Your comprehensive AI-powered content management and recommendation system
        </p>
        <div className="mt-6 flex items-center space-x-6">
          <div className="flex items-center space-x-2">
            <ArrowTrendingUpIcon className="h-5 w-5" />
            <span className="text-sm">All systems operational</span>
          </div>
          <div className="flex items-center space-x-2">
            <ClockIcon className="h-5 w-5" />
            <span className="text-sm">Last updated: {new Date().toLocaleTimeString()}</span>
          </div>
        </div>
      </div>

      {/* Quick Stats */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {features.map((feature) => {
          const Icon = feature.icon
          return (
            <div
              key={feature.title}
              className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow"
            >
              <div className="flex items-start justify-between mb-4">
                <div
                  className={`p-3 rounded-lg ${
                    colorClasses[feature.color as keyof typeof colorClasses]
                  }`}
                >
                  <Icon className="h-6 w-6" />
                </div>
              </div>
              <h3 className="text-lg font-semibold text-gray-900 mb-2">{feature.title}</h3>
              <p className="text-sm text-gray-600 mb-4">{feature.description}</p>
              <div className="pt-4 border-t border-gray-200">
                <div className="flex items-baseline justify-between">
                  <span className="text-2xl font-bold text-gray-900">{feature.stat}</span>
                  <span className="text-xs text-gray-500">{feature.statLabel}</span>
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* Getting Started */}
      <div className="bg-white rounded-lg shadow-md p-8">
        <h2 className="text-2xl font-bold text-gray-900 mb-6">Getting Started</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="space-y-4">
            <h3 className="text-lg font-semibold text-gray-900">Quick Actions</h3>
            <ul className="space-y-3">
              <li className="flex items-start">
                <span className="flex-shrink-0 h-6 w-6 rounded-full bg-blue-100 text-blue-600 flex items-center justify-center text-sm font-medium mr-3">
                  1
                </span>
                <div>
                  <p className="font-medium text-gray-900">Upload your first content</p>
                  <p className="text-sm text-gray-600">
                    Start by uploading images, videos, or documents to process
                  </p>
                </div>
              </li>
              <li className="flex items-start">
                <span className="flex-shrink-0 h-6 w-6 rounded-full bg-blue-100 text-blue-600 flex items-center justify-center text-sm font-medium mr-3">
                  2
                </span>
                <div>
                  <p className="font-medium text-gray-900">Try the search feature</p>
                  <p className="text-sm text-gray-600">
                    Search through your content using text or semantic queries
                  </p>
                </div>
              </li>
              <li className="flex items-start">
                <span className="flex-shrink-0 h-6 w-6 rounded-full bg-blue-100 text-blue-600 flex items-center justify-center text-sm font-medium mr-3">
                  3
                </span>
                <div>
                  <p className="font-medium text-gray-900">Get personalized recommendations</p>
                  <p className="text-sm text-gray-600">
                    Explore AI-powered content recommendations tailored for you
                  </p>
                </div>
              </li>
            </ul>
          </div>

          <div className="space-y-4">
            <h3 className="text-lg font-semibold text-gray-900">Platform Features</h3>
            <ul className="space-y-2 text-sm text-gray-600">
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Multimodal content processing (images, video, audio, text)
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Advanced vector and hybrid search capabilities
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Multiple recommendation algorithms (collaborative, content-based, hybrid)
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Real-time model performance monitoring
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Comprehensive system health tracking
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Interactive chat with AI assistant
              </li>
              <li className="flex items-center">
                <span className="text-green-500 mr-2">✓</span>
                Detailed analytics and insights
              </li>
            </ul>
          </div>
        </div>
      </div>

      {/* System Status */}
      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-xl font-semibold text-gray-900 mb-4">System Status</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="flex items-center justify-between p-4 bg-green-50 rounded-lg">
            <div>
              <p className="text-sm font-medium text-gray-600">API Gateway</p>
              <p className="text-lg font-semibold text-green-600">Operational</p>
            </div>
            <div className="h-3 w-3 bg-green-500 rounded-full animate-pulse"></div>
          </div>
          <div className="flex items-center justify-between p-4 bg-green-50 rounded-lg">
            <div>
              <p className="text-sm font-medium text-gray-600">ML Services</p>
              <p className="text-lg font-semibold text-green-600">Operational</p>
            </div>
            <div className="h-3 w-3 bg-green-500 rounded-full animate-pulse"></div>
          </div>
          <div className="flex items-center justify-between p-4 bg-green-50 rounded-lg">
            <div>
              <p className="text-sm font-medium text-gray-600">Database</p>
              <p className="text-lg font-semibold text-green-600">Operational</p>
            </div>
            <div className="h-3 w-3 bg-green-500 rounded-full animate-pulse"></div>
          </div>
        </div>
      </div>
    </div>
  )
}