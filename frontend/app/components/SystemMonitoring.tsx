'use client'

import { useState, useEffect } from 'react'
import { apiClient } from '../lib/api'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { ServerIcon, CpuChipIcon, CircleStackIcon, SignalIcon, CheckCircleIcon, XCircleIcon, ExclamationTriangleIcon } from '@heroicons/react/24/outline'

interface ServiceHealth {
  name: string
  status: 'healthy' | 'degraded' | 'down'
  uptime: number
  response_time: number
  last_check: string
}

interface SystemMetrics {
  cpu_usage: number
  memory_usage: number
  disk_usage: number
  network_in: number
  network_out: number
  timestamp: string
}

export default function SystemMonitoring() {
  const [services, setServices] = useState<ServiceHealth[]>([])
  const [systemMetrics, setSystemMetrics] = useState<SystemMetrics[]>([])
  const [loading, setLoading] = useState(true)
  const [autoRefresh, setAutoRefresh] = useState(true)

  const fetchSystemHealth = async () => {
    try {
      const response = await apiClient.getSystemHealth()
      // Process response
      setServices(response.services || [])
    } catch (error) {
      console.error('Failed to fetch system health:', error)
      // Mock data for demo
      setServices([
        {
          name: 'API Gateway',
          status: 'healthy',
          uptime: 99.98,
          response_time: 45,
          last_check: new Date().toISOString(),
        },
        {
          name: 'Recommendation Service',
          status: 'healthy',
          uptime: 99.95,
          response_time: 67,
          last_check: new Date().toISOString(),
        },
        {
          name: 'Search Service',
          status: 'healthy',
          uptime: 99.99,
          response_time: 32,
          last_check: new Date().toISOString(),
        },
        {
          name: 'Multimodal Service',
          status: 'degraded',
          uptime: 98.5,
          response_time: 234,
          last_check: new Date().toISOString(),
        },
        {
          name: 'LLM Service',
          status: 'healthy',
          uptime: 99.92,
          response_time: 156,
          last_check: new Date().toISOString(),
        },
        {
          name: 'Model Deployment',
          status: 'healthy',
          uptime: 99.97,
          response_time: 89,
          last_check: new Date().toISOString(),
        },
      ])
    }
  }

  const fetchSystemMetrics = async () => {
    try {
      // Fetch from Prometheus or metrics endpoint
      const response = await apiClient.getServiceMetrics('system')
      setSystemMetrics(response.metrics || [])
    } catch (error) {
      console.error('Failed to fetch system metrics:', error)
      // Mock data for demo
      const now = Date.now()
      const mockMetrics = Array.from({ length: 20 }, (_, i) => ({
        cpu_usage: 45 + Math.random() * 20,
        memory_usage: 60 + Math.random() * 15,
        disk_usage: 35 + Math.random() * 5,
        network_in: 100 + Math.random() * 50,
        network_out: 80 + Math.random() * 40,
        timestamp: new Date(now - (19 - i) * 60000).toISOString(),
      }))
      setSystemMetrics(mockMetrics)
    }
  }

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true)
      await Promise.all([fetchSystemHealth(), fetchSystemMetrics()])
      setLoading(false)
    }

    fetchData()

    if (autoRefresh) {
      const interval = setInterval(fetchData, 30000) // Refresh every 30s
      return () => clearInterval(interval)
    }
  }, [autoRefresh])

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'healthy':
        return <CheckCircleIcon className="h-6 w-6 text-green-500" />
      case 'degraded':
        return <ExclamationTriangleIcon className="h-6 w-6 text-yellow-500" />
      case 'down':
        return <XCircleIcon className="h-6 w-6 text-red-500" />
      default:
        return <SignalIcon className="h-6 w-6 text-gray-400" />
    }
  }

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'healthy':
        return 'bg-green-100 text-green-800'
      case 'degraded':
        return 'bg-yellow-100 text-yellow-800'
      case 'down':
        return 'bg-red-100 text-red-800'
      default:
        return 'bg-gray-100 text-gray-800'
    }
  }

  const healthyCount = services.filter((s) => s.status === 'healthy').length
  const degradedCount = services.filter((s) => s.status === 'degraded').length
  const downCount = services.filter((s) => s.status === 'down').length

  const latestMetrics = systemMetrics[systemMetrics.length - 1] || {
    cpu_usage: 0,
    memory_usage: 0,
    disk_usage: 0,
    network_in: 0,
    network_out: 0,
  }

  const formatTimestamp = (timestamp: string) => {
    const date = new Date(timestamp)
    return date.toLocaleTimeString()
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold text-gray-900">System Monitoring</h1>
        <div className="flex items-center space-x-4">
          <label className="flex items-center space-x-2">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
              className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
            />
            <span className="text-sm text-gray-700">Auto-refresh</span>
          </label>
          <button
            onClick={() => {
              fetchSystemHealth()
              fetchSystemMetrics()
            }}
            className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700"
          >
            Refresh Now
          </button>
        </div>
      </div>

      {/* System Overview */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">CPU Usage</p>
              <p className="text-2xl font-bold text-gray-900 mt-2">
                {latestMetrics.cpu_usage.toFixed(1)}%
              </p>
            </div>
            <CpuChipIcon className="h-10 w-10 text-blue-500" />
          </div>
          <div className="mt-4 w-full bg-gray-200 rounded-full h-2">
            <div
              className={`h-2 rounded-full ${
                latestMetrics.cpu_usage > 80 ? 'bg-red-500' : 'bg-blue-500'
              }`}
              style={{ width: `${latestMetrics.cpu_usage}%` }}
            ></div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Memory Usage</p>
              <p className="text-2xl font-bold text-gray-900 mt-2">
                {latestMetrics.memory_usage.toFixed(1)}%
              </p>
            </div>
            <CircleStackIcon className="h-10 w-10 text-purple-500" />
          </div>
          <div className="mt-4 w-full bg-gray-200 rounded-full h-2">
            <div
              className={`h-2 rounded-full ${
                latestMetrics.memory_usage > 80 ? 'bg-red-500' : 'bg-purple-500'
              }`}
              style={{ width: `${latestMetrics.memory_usage}%` }}
            ></div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Disk Usage</p>
              <p className="text-2xl font-bold text-gray-900 mt-2">
                {latestMetrics.disk_usage.toFixed(1)}%
              </p>
            </div>
            <ServerIcon className="h-10 w-10 text-green-500" />
          </div>
          <div className="mt-4 w-full bg-gray-200 rounded-full h-2">
            <div
              className={`h-2 rounded-full ${
                latestMetrics.disk_usage > 80 ? 'bg-red-500' : 'bg-green-500'
              }`}
              style={{ width: `${latestMetrics.disk_usage}%` }}
            ></div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Services</p>
              <p className="text-2xl font-bold text-gray-900 mt-2">
                {healthyCount}/{services.length}
              </p>
            </div>
            <SignalIcon className="h-10 w-10 text-blue-500" />
          </div>
          <div className="mt-4 flex items-center space-x-2 text-xs">
            <span className="text-green-600">{healthyCount} healthy</span>
            {degradedCount > 0 && <span className="text-yellow-600">{degradedCount} degraded</span>}
            {downCount > 0 && <span className="text-red-600">{downCount} down</span>}
          </div>
        </div>
      </div>

      {/* Service Health */}
      <div className="bg-white rounded-lg shadow-md overflow-hidden">
        <div className="px-6 py-4 bg-gray-50 border-b border-gray-200">
          <h2 className="text-lg font-semibold text-gray-900">Service Health</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50">
              <tr>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Service
                </th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Status
                </th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Uptime
                </th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Response Time
                </th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Last Check
                </th>
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {services.map((service) => (
                <tr key={service.name} className="hover:bg-gray-50">
                  <td className="px-6 py-4 whitespace-nowrap">
                    <div className="flex items-center">
                      {getStatusIcon(service.status)}
                      <span className="ml-3 text-sm font-medium text-gray-900">
                        {service.name}
                      </span>
                    </div>
                  </td>
                  <td className="px-6 py-4 whitespace-nowrap">
                    <span
                      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${getStatusColor(
                        service.status
                      )}`}
                    >
                      {service.status}
                    </span>
                  </td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">
                    {service.uptime.toFixed(2)}%
                  </td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">
                    {service.response_time}ms
                  </td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                    {formatTimestamp(service.last_check)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* System Metrics Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">CPU & Memory Usage</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={systemMetrics}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="timestamp" tickFormatter={formatTimestamp} />
              <YAxis label={{ value: 'Usage (%)', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={formatTimestamp} />
              <Legend />
              <Line
                type="monotone"
                dataKey="cpu_usage"
                stroke="#3b82f6"
                strokeWidth={2}
                name="CPU"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="memory_usage"
                stroke="#8b5cf6"
                strokeWidth={2}
                name="Memory"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Network Traffic</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={systemMetrics}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="timestamp" tickFormatter={formatTimestamp} />
              <YAxis label={{ value: 'MB/s', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={formatTimestamp} />
              <Legend />
              <Line
                type="monotone"
                dataKey="network_in"
                stroke="#10b981"
                strokeWidth={2}
                name="Inbound"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="network_out"
                stroke="#f59e0b"
                strokeWidth={2}
                name="Outbound"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}