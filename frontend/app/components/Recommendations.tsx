'use client'

import { useState, useEffect } from 'react'
import { apiClient } from '../lib/api'
import { SparklesIcon, HeartIcon, ClockIcon, FireIcon } from '@heroicons/react/24/outline'
import { HeartIcon as HeartSolidIcon } from '@heroicons/react/24/solid'

interface Recommendation {
  item_id: string
  title: string
  description: string
  score: number
  reason: string
  category: string
  thumbnail?: string
}

export default function Recommendations() {
  const [recommendations, setRecommendations] = useState<Recommendation[]>([])
  const [loading, setLoading] = useState(false)
  const [algorithm, setAlgorithm] = useState('hybrid')
  const [userId, setUserId] = useState('user_123')
  const [likedItems, setLikedItems] = useState<Set<string>>(new Set())

  const algorithms = [
    { value: 'hybrid', label: 'Hybrid', icon: SparklesIcon, description: 'Best of all methods' },
    { value: 'collaborative', label: 'Collaborative', icon: FireIcon, description: 'Based on similar users' },
    { value: 'content_based', label: 'Content-Based', icon: ClockIcon, description: 'Based on your history' },
  ]

  const fetchRecommendations = async () => {
    setLoading(true)
    try {
      const response = await apiClient.getRecommendations(userId, algorithm, 12)
      setRecommendations(response.recommendations || [])
    } catch (error) {
      console.error('Failed to fetch recommendations:', error)
      // Mock data for demo
      setRecommendations([
        {
          item_id: '1',
          title: 'Introduction to Machine Learning',
          description: 'Learn the fundamentals of ML with practical examples',
          score: 0.95,
          reason: 'Based on your interest in AI',
          category: 'Education',
        },
        {
          item_id: '2',
          title: 'Advanced React Patterns',
          description: 'Master advanced React concepts and patterns',
          score: 0.89,
          reason: 'Similar to items you liked',
          category: 'Programming',
        },
        {
          item_id: '3',
          title: 'Data Science Fundamentals',
          description: 'Complete guide to data science and analytics',
          score: 0.87,
          reason: 'Popular in your network',
          category: 'Data Science',
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchRecommendations()
  }, [algorithm])

  const handleLike = async (itemId: string) => {
    const newLiked = new Set(likedItems)
    if (newLiked.has(itemId)) {
      newLiked.delete(itemId)
    } else {
      newLiked.add(itemId)
      // Record click
      try {
        await apiClient.recordRecommendationClick(userId, itemId, `rec_${Date.now()}`)
      } catch (error) {
        console.error('Failed to record click:', error)
      }
    }
    setLikedItems(newLiked)
  }

  const getScoreColor = (score: number) => {
    if (score >= 0.9) return 'text-green-600 bg-green-100'
    if (score >= 0.7) return 'text-blue-600 bg-blue-100'
    return 'text-gray-600 bg-gray-100'
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold text-gray-900">Recommendations</h1>
        <button
          onClick={fetchRecommendations}
          disabled={loading}
          className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50"
        >
          {loading ? 'Loading...' : 'Refresh'}
        </button>
      </div>

      {/* Algorithm Selection */}
      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Recommendation Algorithm</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {algorithms.map((algo) => {
            const Icon = algo.icon
            return (
              <button
                key={algo.value}
                onClick={() => setAlgorithm(algo.value)}
                className={`p-4 rounded-lg border-2 transition-all ${
                  algorithm === algo.value
                    ? 'border-blue-500 bg-blue-50'
                    : 'border-gray-200 hover:border-gray-300'
                }`}
              >
                <Icon className="h-8 w-8 mx-auto mb-2 text-blue-600" />
                <h3 className="font-semibold text-gray-900">{algo.label}</h3>
                <p className="text-sm text-gray-500 mt-1">{algo.description}</p>
              </button>
            )
          })}
        </div>
      </div>

      {/* User ID Input */}
      <div className="bg-white rounded-lg shadow-md p-6">
        <label className="block text-sm font-medium text-gray-700 mb-2">
          User ID (for personalization)
        </label>
        <input
          type="text"
          value={userId}
          onChange={(e) => setUserId(e.target.value)}
          className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          placeholder="Enter user ID"
        />
      </div>

      {/* Recommendations Grid */}
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {recommendations.map((rec) => (
            <div
              key={rec.item_id}
              className="bg-white rounded-lg shadow-md overflow-hidden hover:shadow-lg transition-shadow"
            >
              {rec.thumbnail && (
                <img
                  src={rec.thumbnail}
                  alt={rec.title}
                  className="w-full h-48 object-cover"
                />
              )}
              <div className="p-6">
                <div className="flex items-start justify-between mb-2">
                  <h3 className="text-lg font-semibold text-gray-900 flex-1">
                    {rec.title}
                  </h3>
                  <button
                    onClick={() => handleLike(rec.item_id)}
                    className="ml-2 flex-shrink-0"
                  >
                    {likedItems.has(rec.item_id) ? (
                      <HeartSolidIcon className="h-6 w-6 text-red-500" />
                    ) : (
                      <HeartIcon className="h-6 w-6 text-gray-400 hover:text-red-500" />
                    )}
                  </button>
                </div>
                <p className="text-sm text-gray-600 mb-4">{rec.description}</p>
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-blue-100 text-blue-800">
                    {rec.category}
                  </span>
                  <span
                    className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${getScoreColor(
                      rec.score
                    )}`}
                  >
                    {(rec.score * 100).toFixed(0)}% match
                  </span>
                </div>
                <div className="mt-4 pt-4 border-t border-gray-200">
                  <p className="text-xs text-gray-500 italic">{rec.reason}</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {!loading && recommendations.length === 0 && (
        <div className="text-center py-12 bg-white rounded-lg shadow-md">
          <SparklesIcon className="mx-auto h-12 w-12 text-gray-400" />
          <h3 className="mt-2 text-sm font-medium text-gray-900">No recommendations</h3>
          <p className="mt-1 text-sm text-gray-500">
            Try changing the algorithm or user ID
          </p>
        </div>
      )}
    </div>
  )
}