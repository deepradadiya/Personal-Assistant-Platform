# AI Platform Frontend

Modern React + Next.js dashboard for the AI Personal Assistant Platform with comprehensive features for content management, search, recommendations, and system monitoring.

## 🎨 Features

### Core Functionality
- **Upload Content**: Drag-and-drop multimodal content upload (images, videos, audio, documents)
- **Search**: Advanced search with text, vector, and hybrid search capabilities
- **Recommendations**: AI-powered personalized recommendations with multiple algorithms
- **Chat**: Interactive chat interface with AI assistant
- **Model Metrics**: Real-time ML model performance monitoring
- **System Monitoring**: Comprehensive system health and resource tracking
- **Analytics**: Detailed platform usage analytics and insights

### UI/UX Features
- Clean, modern interface with Tailwind CSS
- Responsive design for all screen sizes
- Real-time data updates
- Interactive charts and visualizations
- Smooth animations and transitions
- Accessible components

## 🚀 Quick Start

### Prerequisites
- Node.js 18+ and npm/yarn
- Backend services running (API Gateway, ML services, etc.)

### Installation

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install
# or
yarn install

# Set up environment variables
cp .env.example .env.local

# Edit .env.local with your API URL
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### Development

```bash
# Start development server
npm run dev
# or
yarn dev

# Open http://localhost:3000 in your browser
```

### Production Build

```bash
# Build for production
npm run build

# Start production server
npm start
```

## 📁 Project Structure

```
frontend/
├── app/
│   ├── components/
│   │   ├── Navigation.tsx          # Main navigation bar
│   │   ├── EnhancedDashboard.tsx   # Dashboard overview
│   │   ├── Upload.tsx              # Content upload interface
│   │   ├── Search.tsx              # Search interface
│   │   ├── Recommendations.tsx     # Recommendations display
│   │   ├── Chat.tsx                # Chat interface
│   │   ├── ModelMetrics.tsx        # Model performance metrics
│   │   ├── SystemMonitoring.tsx    # System health monitoring
│   │   └── Analytics.tsx           # Analytics dashboard
│   ├── lib/
│   │   └── api.ts                  # API client and utilities
│   ├── globals.css                 # Global styles
│   ├── layout.tsx                  # Root layout
│   └── page.tsx                    # Main page component
├── public/                         # Static assets
├── next.config.js                  # Next.js configuration
├── tailwind.config.js              # Tailwind CSS configuration
├── package.json                    # Dependencies
└── README.md                       # This file
```

## 🔧 Configuration

### Environment Variables

Create a `.env.local` file:

```env
# API Configuration
NEXT_PUBLIC_API_URL=http://localhost:8000

# Optional: Analytics
NEXT_PUBLIC_ANALYTICS_ID=your-analytics-id
```

### API Integration

The frontend communicates with the backend through the API client (`app/lib/api.ts`):

```typescript
import { apiClient } from '../lib/api'

// Upload content
const result = await apiClient.uploadContent(file, 'image')

// Search
const results = await apiClient.search('query', 'hybrid')

// Get recommendations
const recs = await apiClient.getRecommendations('user_123', 'hybrid', 10)

// Get model metrics
const metrics = await apiClient.getModelMetrics()

// Get system health
const health = await apiClient.getSystemHealth()
```

## 📊 Components

### Dashboard
- Overview of platform statistics
- Quick access to all features
- System status indicators
- Getting started guide

### Upload
- Drag-and-drop file upload
- Support for multiple file types
- Real-time upload progress
- Processing results display

### Search
- Text, vector, and hybrid search
- Advanced filters
- Search results with relevance scores
- Search history

### Recommendations
- Multiple recommendation algorithms
- Personalized content suggestions
- Like/dislike interactions
- Recommendation explanations

### Model Metrics
- Real-time model performance
- Inference latency tracking
- Prediction accuracy
- Cache performance
- Interactive charts

### System Monitoring
- Service health status
- CPU, memory, disk usage
- Network traffic
- Real-time metrics charts
- Auto-refresh capability

### Analytics
- Platform usage statistics
- User engagement metrics
- Content performance
- Trend analysis

## 🎨 Styling

The project uses Tailwind CSS for styling:

```javascript
// tailwind.config.js
module.exports = {
  content: [
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          50: '#eff6ff',
          500: '#3b82f6',
          600: '#2563eb',
          700: '#1d4ed8',
        },
      },
    },
  },
}
```

## 📈 Charts and Visualizations

Using Recharts for data visualization:

```typescript
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from 'recharts'

<ResponsiveContainer width="100%" height={300}>
  <LineChart data={data}>
    <CartesianGrid strokeDasharray="3 3" />
    <XAxis dataKey="time" />
    <YAxis />
    <Tooltip />
    <Legend />
    <Line type="monotone" dataKey="value" stroke="#3b82f6" />
  </LineChart>
</ResponsiveContainer>
```

## 🔒 Security

- API authentication with JWT tokens
- CORS configuration
- Input validation
- XSS protection
- Secure file uploads

## 🚀 Deployment

### Docker Deployment

```bash
# Build Docker image
docker build -t ai-platform-frontend .

# Run container
docker run -p 3000:3000 -e NEXT_PUBLIC_API_URL=http://api:8000 ai-platform-frontend
```

### Vercel Deployment

```bash
# Install Vercel CLI
npm i -g vercel

# Deploy
vercel
```

### Environment Variables for Production

Set these in your deployment platform:

```
NEXT_PUBLIC_API_URL=https://your-api-domain.com
```

## 🧪 Testing

```bash
# Run linter
npm run lint

# Type checking
npx tsc --noEmit
```

## 📱 Responsive Design

The dashboard is fully responsive:

- **Mobile**: Single column layout, hamburger menu
- **Tablet**: Two-column grid, condensed navigation
- **Desktop**: Full multi-column layout, expanded navigation

## ⚡ Performance

- Server-side rendering with Next.js
- Automatic code splitting
- Image optimization
- Lazy loading components
- Efficient re-rendering with React hooks

## 🤝 Contributing

1. Follow the existing code style
2. Use TypeScript for type safety
3. Write clean, documented code
4. Test on multiple screen sizes
5. Ensure accessibility compliance

## 📚 Resources

- [Next.js Documentation](https://nextjs.org/docs)
- [React Documentation](https://react.dev)
- [Tailwind CSS](https://tailwindcss.com/docs)
- [Recharts](https://recharts.org/en-US/)
- [Heroicons](https://heroicons.com/)

## 🐛 Troubleshooting

### Common Issues

**API Connection Failed**
```bash
# Check API URL in .env.local
# Ensure backend services are running
# Check CORS configuration
```

**Build Errors**
```bash
# Clear cache and reinstall
rm -rf .next node_modules
npm install
npm run build
```

**Styling Issues**
```bash
# Rebuild Tailwind
npm run build:css
```

## 📄 License

This project is part of the AI Personal Assistant Platform.

## 🎉 Features Showcase

The dashboard provides a comprehensive interface for:

✅ Multimodal content upload and processing
✅ Advanced search capabilities
✅ AI-powered recommendations
✅ Real-time model performance monitoring
✅ System health tracking
✅ Interactive analytics
✅ Chat interface with AI assistant

All with a clean, modern UI and excellent user experience!