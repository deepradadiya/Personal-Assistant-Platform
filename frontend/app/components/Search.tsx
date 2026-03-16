'use client'

import { useState } from 'react'
import axios from 'axios'
import { MagnifyingGlassIcon, ClockIcon, StarIcon } from '@heroicons/react/24/outline'

interface SearchResult {
  content_id: number
  title: string
  description: string
  content_type: string
  similarity_score?: number
  relevance_score?: number
  created_at: string
}

interface SearchResponse {
  query: string
  results: SearchResult[]
  total_results: number
  search_time: number
}

export default function Search() {
  const [query, setQuery] = useState('')
  const [searchResults, setSearchResults] = useState<SearchResponse | null>(null)
  const [isSearching, setIsSearching] = useState(false)
  const [contentTypeFilter, setContentTypeFilter] = useState('')

  const handleSearch = async () => {
    if (!query.trim()) return

    setIsSearching(true)
    
    try {
      const params = new URLSearchParams({
        query: query,
        limit: '20'
      })
      
      if (contentTypeFilter) {
        params.append('content_type', contentTypeFilter)
      }

      const response = await axios.post(
        `${process.env.NEXT_PUBLIC_API_URL}/search?${params.toString()}`
      )

      setSearchResults(response.data)
    } catch (error) {
      console.error('Search error:', error)
      setSearchResults({
        query: query,
        results: [],
        total_results: 0,
        search_time: 0
      })
    } finally {
      setIsSearching(false)
    }
  }

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

  const getContentTypeColor = (contentType: string) => {
    const colors = {
      image: 'bg-blue-100 text-blue-800',
      audio: 'bg-green-100 text-green-800',
      video: 'bg-purple-100 text-purple-800',
      text: 'bg-gray-100 text-gray-800',
      document: 'bg-yellow-100 text-yellow-800'
    }
    return colors[contentType as keyof typeof colors] || 'bg-gray-100 text-gray-800'
  }

  const contentTypes = [
    { value: '', label: 'All Types' },
    { value: 'image', label: 'Images' },
    { value: 'audio', label: 'Audio' },
    { value: 'video', label: 'Video' },
    { value: 'text', label: 'Text' },
    { value: 'document', label: 'Documents' }
  ]

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-2xl font-bold text-gray-900 mb-6">Search Content</h2>
        
        {/* Search Input */}
        <div className="flex space-x-4 mb-4">
          <div className="flex-1 relative">
            <MagnifyingGlassIcon className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-gray-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Search for content..."
              className="w-full pl-10 pr-4 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
            />
          </div>
          
          <select
            value={contentTypeFilter}
            onChange={(e) => setContentTypeFilter(e.target.value)}
            className="px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          >
            {contentTypes.map((type) => (
              <option key={type.value} value={type.value}>
                {type.label}
              </option>
            ))}
          </select>
          
          <button
            onClick={handleSearch}
            disabled={!query.trim() || isSearching}
            className="px-6 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isSearching ? 'Searching...' : 'Search'}
          </button>
        </div>
      </div>

      {/* Search Results */}
      {searchResults && (
        <div className="bg-white rounded-lg shadow p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-gray-900">
              Search Results for "{searchResults.query}"
            </h3>
            <div className="text-sm text-gray-500">
              {searchResults.total_results} results in {searchResults.search_time.toFixed(3)}s
            </div>
          </div>

          {searchResults.results.length === 0 ? (
            <div className="text-center py-8">
              <MagnifyingGlassIcon className="w-12 h-12 text-gray-400 mx-auto mb-4" />
              <p className="text-gray-600">No results found for your search.</p>
              <p className="text-sm text-gray-500 mt-1">Try different keywords or remove filters.</p>
            </div>
          ) : (
            <div className="space-y-4">
              {searchResults.results.map((result) => (
                <div key={result.content_id} className="border border-gray-200 rounded-lg p-4 hover:bg-gray-50 transition-colors">
                  <div className="flex items-start justify-between mb-2">
                    <h4 className="font-medium text-gray-900 flex-1">
                      {result.title || `Content ${result.content_id}`}
                    </h4>
                    <div className="flex items-center space-x-2 ml-4">
                      <span className={`px-2 py-1 rounded-full text-xs font-medium ${getContentTypeColor(result.content_type)}`}>
                        {result.content_type}
                      </span>
                      {(result.similarity_score || result.relevance_score) && (
                        <div className="flex items-center text-sm text-gray-500">
                          <StarIcon className="w-4 h-4 mr-1" />
                          {((result.similarity_score || result.relevance_score || 0) * 100).toFixed(1)}%
                        </div>
                      )}
                    </div>
                  </div>
                  
                  {result.description && (
                    <p className="text-gray-600 text-sm mb-2 line-clamp-2">
                      {result.description}
                    </p>
                  )}
                  
                  <div className="flex items-center text-xs text-gray-500">
                    <ClockIcon className="w-4 h-4 mr-1" />
                    {new Date(result.created_at).toLocaleDateString()}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}