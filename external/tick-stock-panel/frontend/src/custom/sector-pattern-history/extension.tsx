import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { History } from 'lucide-react'

const SectorPatternHistory = lazy(() =>
  import('./Page').then((m) => ({ default: m.SectorPatternHistory })),
)

const extension: FrontendExtension = {
  id: 'official.sector-pattern-history',
  apiVersion: 1,
  routes: [
    {
      id: 'sector-pattern-history',
      path: '/sector-pattern-history',
      component: SectorPatternHistory,
    },
  ],
  navigation: [
    {
      id: 'sector-pattern-history',
      routeId: 'sector-pattern-history',
      label: '板块形态历史',
      icon: History,
    },
  ],
}

export default extension
