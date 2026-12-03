import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { TrendingUp } from 'lucide-react'

const PatternScan = lazy(() => import('./Page').then((m) => ({ default: m.PatternScan })))

const extension: FrontendExtension = {
  id: 'official.pattern-scan',
  apiVersion: 1,
  routes: [{ id: 'pattern-scan', path: '/pattern-scan', component: PatternScan }],
  navigation: [
    { id: 'pattern-scan', routeId: 'pattern-scan', label: '形态扫描', icon: TrendingUp },
  ],
}

export default extension
