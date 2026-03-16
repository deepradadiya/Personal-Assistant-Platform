'use client'

import { useState, useEffect } from 'react'
import { apiClient } from '../lib/api'
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts'
import { CpuChipIcon, ClockIcon, CheckCircleIcon, XCircleIcon } from '@heroicons/react/24/outline'

interface ModelMetric {
  model_name: string
  version: string
  inference_time_avg: number
  inference_time_p95: number
  predictions_total: number
  error_rate: number
  cache_hit_rate: number
  last_updated: string
}

export default function ModelMetrics() {
  const [metrics, setMetrics] = useState<ModelMetric[]>([])
  const [loading, setLoading] = useState(true)
  const [selectedModel, setSelectedModel] = useState<string | null>(null)
  const [timeRange, setTimeRange] = useState('1h')

  const fetchMetrics = async () => {
    setLoading(true)
    try {
      const response = await apiClient.getModelMetrics()
      setMetrics(response.models || [])
      if (response.models && response.models.length > 0 && !selectedModel) {
        setSelectedModel(response.models[0].model_name)
      }
    } catch (error) {
      console.error('Failed to fetch model metrics:', error)
      // Mock data for demo
      setMetrics([
        {
          model_name: 'recommendation_model',
          version: 'v1.2.0',
          inference_time_avg: 0.045,
          inference_time_p95: 0.089,
          predictions_total: 15420,
          error_rate: 0.012,
          cache_hit_rate: 0.87,
          last_updated: new Date().toISOString(),
        },
        {
          model_name: 'embedding_model',
          version: 'v2.1.0',
          inference_time_avg: 0.023,
          inference_time_p95: 0.051,
          predictions_total: 28950,
          error_rate: 0.005,
          cache_hit_rate: 0.92,
          last_updated: new Date().toISOString(),
        },
        {
          model_name: 'classification_model',
          version: 'v1.0.5',
          inference_time_avg: 0.067,
          inference_time_p95: 0.134,
          predictions_total: 9340,
          error_rate: 0.018,
          cache_hit_rate: 0.78,
          last_updated: new Date().toISOString(),
        },
      ])
      if (!selectedModel) setSelectedModel('recommendation_model')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchMetrics()
    const interval = setInterval(fetchMetrics, 30000) // Refresh every 30s
    return () => clearInterval(interval)
  }, [timeRange])

  const selectedMetric = metrics.find((m) => m.model_name === selectedModel)

  // Mock time series data
  const timeSeriesData = [
    { time: '00:00', latency: 45, predictions: 120 },
    { time: '00:15', latency: 48, predictions: 135 },
    { time: '00:30', latency: 43, predictions: 142 },
    { time: '00:45', latency: 51, predictions: 128 },
    { time: '01:00', latency: 46, predictions: 155 },
  ]

  const cacheData = selectedMetric
    ? [
        { name: 'Hits', value: selectedMetric.cache_hit_rate * 100 },
        { name: 'Misses', value: (1 - selectedMetric.cache_hit_rate) * 100 },
      ]
    : []

  const COLORS = ['#10b981', '#ef4444']

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold text-gray-900">Model Metrics</h1>
        <div className="flex items-center space-x-4">
          <select
            value={timeRange}
            onChange={(e) => setTimeRange(e.target.value)}
            className="px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
          >
            <option value="1h">Last Hour</option>
            <option value="6h">Last 6 Hours</option>
            <option value="24h">Last 24 Hours</option>
            <option value="7d">Last 7 Days</option>
          </select>
          <button
            onClick={fetchMetrics}
            className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700"
          >
            Refresh
          </button>
        </div>
      </div>

      {/* Model Selection */}
      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Select Model</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {metrics.map((model) => (
            <button
              key={model.model_name}
              onClick={() => setSelectedModel(model.model_name)}
              className={`p-4 rounded-lg border-2 text-left transition-all ${
                selectedModel === model.model_name
                  ? 'border-blue-500 bg-blue-50'
                  : 'border-gray-200 hover:border-gray-300'
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <CpuChipIcon className="h-6 w-6 text-blue-600" />
                <span className="text-xs text-gray-500">{model.version}</span>
              </div>
              <h3 className="font-semibold text-gray-900">{model.model_name}</h3>
              <p className="text-sm text-gray-500 mt-1">
                {model.predictions_total.toLocaleString()} predictions
              </p>
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-12">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
        </div>
      ) : selectedMetric ? (
        <>
          {/* Key Metrics Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <div className="bg-white rounded-lg shadow-md p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-gray-600">Avg Latency</p>
                  <p className="text-2xl font-bold text-gray-900 mt-2">
                    {(selectedMetric.inference_time_avg * 1000).toFixed(1)}ms
                  </p>
                </div>
                <ClockIcon className="h-10 w-10 text-blue-500" />
              </div>
              <p className="text-xs text-gray-500 mt-2">
                P95: {(selectedMetric.inference_time_p95 * 1000).toFixed(1)}ms
              </p>
            </div>

            <div className="bg-white rounded-lg shadow-md p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-gray-600">Total Predictions</p>
                  <p className="text-2xl font-bold text-gray-900 mt-2">
                    {selectedMetric.predictions_total.toLocaleString()}
                  </p>
                </div>
                <CheckCircleIcon className="h-10 w-10 text-green-500" />
              </div>
              <p className="text-xs text-gray-500 mt-2">Last {timeRange}</p>
            </div>

            <div className="bg-white rounded-lg shadow-md p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-gray-600">Error Rate</p>
                  <p className="text-2xl font-bold text-gray-900 mt-2">
                    {(selectedMetric.error_rate * 100).toFixed(2)}%
                  </p>
                </div>
                <XCircleIcon
                  className={`h-10 w-10 ${
                    selectedMetric.error_rate > 0.05 ? 'text-red-500' : 'text-gray-400'
                  }`}
                />
              </div>
              <p className="text-xs text-gray-500 mt-2">
                {selectedMetric.error_rate < 0.01 ? 'Excellent' : 'Needs attention'}
              </p>
            </div>

            <div className="bg-white rounded-lg shadow-md p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-gray-600">Cache Hit Rate</p>
                  <p className="text-2xl font-bold text-gray-900 mt-2">
                    {(selectedMetric.cache_hit_rate * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="h-10 w-10 rounded-full bg-green-100 flex items-center justify-center">
                  <span className="text-green-600 font-bold">✓</span>
                </div>
              </div>
              <p className="text-xs text-gray-500 mt-2">
                {selectedMetric.cache_hit_rate > 0.8 ? 'Optimal' : 'Could improve'}
              </p>
            </div>
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Latency Over Time */}
            <div className="bg-white rounded-lg shadow-md p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">
                Inference Latency Over Time
              </h3>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={timeSeriesData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="time" />
                  <YAxis label={{ value: 'Latency (ms)', angle: -90, position: 'insideLeft' }} />
                  <Tooltip />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="latency"
                    stroke="#3b82f6"
                    strokeWidth={2}
                    name="Latency (ms)"
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {/* Predictions Over Time */}
            <div className="bg-white rounded-lg shadow-md p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">
                Predictions Over Time
              </h3>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={timeSeriesData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="time" />
                  <YAxis label={{ value: 'Predictions', angle: -90, position: 'insideLeft' }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="predictions" fill="#10b981" name="Predictions" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Cache Performance */}
            <div className="bg-white rounded-lg shadow-md p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Cache Performance</h3>
              <ResponsiveContainer width="100%" height={300}>
                <PieChart>
                  <Pie
                    data={cacheData}
                    cx="50%"
                    cy="50%"
                    labelLine={false}
                    label={({ name, value }) => `${name}: ${value.toFixed(1)}%`}
                    outerRadius={100}
                    fill="#8884d8"
                    dataKey="value"
                  >
                    {cacheData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>

            {/* Model Info */}
            <div className="bg-white rounded-lg shadow-md p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Model Information</h3>
              <dl className="space-y-3">
                <div className="flex justify-between">
                  <dt className="text-sm font-medium text-gray-600">Model Name:</dt>
                  <dd className="text-sm text-gray-900">{selectedMetric.model_name}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-sm font-medium text-gray-600">Version:</dt>
                  <dd className="text-sm text-gray-900">{selectedMetric.version}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-sm font-medium text-gray-600">Last Updated:</dt>
                  <dd className="text-sm text-gray-900">
                    {new Date(selectedMetric.last_updated).toLocaleString()}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-sm font-medium text-gray-600">Status:</dt>
                  <dd>
                    <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-green-100 text-green-800">
                      Healthy
                    </span>
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </>
      ) : (
        <div className="text-center py-12 bg-white rounded-lg shadow-md">
          <CpuChipIcon className="mx-auto h-12 w-12 text-gray-400" />
          <h3 className="mt-2 text-sm font-medium text-gray-900">No model selected</h3>
          <p className="mt-1 text-sm text-gray-500">Select a model to view metrics</p>
        </div>
      )}
    </div>
  )
}