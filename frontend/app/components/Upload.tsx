'use client'

import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import axios from 'axios'
import { CloudArrowUpIcon, DocumentIcon, PhotoIcon, MusicalNoteIcon, VideoCameraIcon } from '@heroicons/react/24/outline'

interface UploadResult {
  task: string
  result: any
  processing_time: number
  model_used?: string
}

export default function Upload() {
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null)
  const [isUploading, setIsUploading] = useState(false)
  const [selectedTask, setSelectedTask] = useState('analyze')

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    if (acceptedFiles.length === 0) return

    const file = acceptedFiles[0]
    setIsUploading(true)
    setUploadResult(null)

    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('task', selectedTask)
      formData.append('user_id', '1') // Mock user ID

      const response = await axios.post(
        `${process.env.NEXT_PUBLIC_API_URL}/upload`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        }
      )

      setUploadResult(response.data)
    } catch (error) {
      console.error('Upload error:', error)
      setUploadResult({
        task: selectedTask,
        result: { error: 'Upload failed. Please try again.' },
        processing_time: 0
      })
    } finally {
      setIsUploading(false)
    }
  }, [selectedTask])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    multiple: false,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg', '.gif'],
      'audio/*': ['.mp3', '.wav', '.m4a'],
      'video/*': ['.mp4', '.avi', '.mov'],
      'text/*': ['.txt', '.md'],
      'application/pdf': ['.pdf']
    }
  })

  const getFileIcon = (fileName: string) => {
    const extension = fileName.split('.').pop()?.toLowerCase()
    
    if (['jpg', 'jpeg', 'png', 'gif'].includes(extension || '')) {
      return <PhotoIcon className="w-8 h-8 text-blue-500" />
    } else if (['mp3', 'wav', 'm4a'].includes(extension || '')) {
      return <MusicalNoteIcon className="w-8 h-8 text-green-500" />
    } else if (['mp4', 'avi', 'mov'].includes(extension || '')) {
      return <VideoCameraIcon className="w-8 h-8 text-purple-500" />
    } else {
      return <DocumentIcon className="w-8 h-8 text-gray-500" />
    }
  }

  const tasks = [
    { value: 'analyze', label: 'Analyze Content', description: 'Comprehensive analysis' },
    { value: 'extract_features', label: 'Extract Features', description: 'Get embeddings and features' },
    { value: 'transcribe', label: 'Transcribe', description: 'Audio/video to text' },
    { value: 'summarize', label: 'Summarize', description: 'Generate summary' },
    { value: 'caption', label: 'Caption', description: 'Generate image captions' }
  ]

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-2xl font-bold text-gray-900 mb-6">Upload & Process Content</h2>
        
        {/* Task Selection */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Processing Task
          </label>
          <select
            value={selectedTask}
            onChange={(e) => setSelectedTask(e.target.value)}
            className="block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-blue-500 focus:border-blue-500"
          >
            {tasks.map((task) => (
              <option key={task.value} value={task.value}>
                {task.label} - {task.description}
              </option>
            ))}
          </select>
        </div>

        {/* Upload Zone */}
        <div
          {...getRootProps()}
          className={`upload-zone ${isDragActive ? 'dragover' : ''} ${isUploading ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
        >
          <input {...getInputProps()} disabled={isUploading} />
          
          <CloudArrowUpIcon className="w-12 h-12 text-gray-400 mx-auto mb-4" />
          
          {isUploading ? (
            <div className="text-center">
              <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mx-auto mb-2"></div>
              <p className="text-gray-600">Processing your file...</p>
            </div>
          ) : isDragActive ? (
            <p className="text-blue-600 font-medium">Drop the file here...</p>
          ) : (
            <div className="text-center">
              <p className="text-gray-600 mb-2">
                Drag & drop a file here, or click to select
              </p>
              <p className="text-sm text-gray-500">
                Supports images, audio, video, text, and PDF files
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Results */}
      {uploadResult && (
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Processing Results</h3>
          
          <div className="space-y-4">
            <div className="flex items-center justify-between text-sm">
              <span className="text-gray-600">Task:</span>
              <span className="font-medium">{uploadResult.task}</span>
            </div>
            
            <div className="flex items-center justify-between text-sm">
              <span className="text-gray-600">Processing Time:</span>
              <span className="font-medium">{uploadResult.processing_time.toFixed(2)}s</span>
            </div>
            
            {uploadResult.model_used && (
              <div className="flex items-center justify-between text-sm">
                <span className="text-gray-600">Model Used:</span>
                <span className="font-medium">{uploadResult.model_used}</span>
              </div>
            )}
            
            <div className="border-t pt-4">
              <h4 className="font-medium text-gray-900 mb-2">Results:</h4>
              <div className="bg-gray-50 rounded-md p-4">
                <pre className="text-sm text-gray-700 whitespace-pre-wrap overflow-auto max-h-96">
                  {JSON.stringify(uploadResult.result, null, 2)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}