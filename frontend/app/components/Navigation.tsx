import { 
  HomeIcon, 
  ChatBubbleLeftRightIcon, 
  CloudArrowUpIcon, 
  MagnifyingGlassIcon,
  ChartBarIcon,
  SparklesIcon,
  CpuChipIcon,
  ServerIcon
} from '@heroicons/react/24/outline'

interface NavigationProps {
  activeTab: string
  setActiveTab: (tab: string) => void
}

export default function Navigation({ activeTab, setActiveTab }: NavigationProps) {
  const tabs = [
    { id: 'dashboard', name: 'Dashboard', icon: HomeIcon },
    { id: 'upload', name: 'Upload', icon: CloudArrowUpIcon },
    { id: 'search', name: 'Search', icon: MagnifyingGlassIcon },
    { id: 'recommendations', name: 'Recommendations', icon: SparklesIcon },
    { id: 'chat', name: 'Chat', icon: ChatBubbleLeftRightIcon },
    { id: 'model-metrics', name: 'Model Metrics', icon: CpuChipIcon },
    { id: 'system-monitoring', name: 'System', icon: ServerIcon },
    { id: 'analytics', name: 'Analytics', icon: ChartBarIcon },
  ]

  return (
    <nav className="bg-white shadow-sm border-b sticky top-0 z-50">
      <div className="container mx-auto px-4 max-w-7xl">
        <div className="flex items-center justify-between h-16">
          <div className="flex items-center">
            <div className="flex items-center space-x-2">
              <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <span className="text-white font-bold text-sm">AI</span>
              </div>
              <h1 className="text-xl font-bold text-gray-900">
                AI Platform
              </h1>
            </div>
          </div>
          
          <div className="flex space-x-1">
            {tabs.map((tab) => {
              const Icon = tab.icon
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                    activeTab === tab.id
                      ? 'bg-blue-100 text-blue-700'
                      : 'text-gray-600 hover:text-gray-900 hover:bg-gray-100'
                  }`}
                  title={tab.name}
                >
                  <Icon className="w-5 h-5 mr-1.5" />
                  <span className="hidden lg:inline">{tab.name}</span>
                </button>
              )
            })}
          </div>
        </div>
      </div>
    </nav>
  )
}