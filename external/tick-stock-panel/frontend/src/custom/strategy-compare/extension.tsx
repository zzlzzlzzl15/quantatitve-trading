import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { LineChart } from 'lucide-react'

const StrategyCompare = lazy(() =>
  import('./Page').then((m) => ({ default: m.StrategyCompare })),
)

const extension: FrontendExtension = {
  id: 'official.strategy-compare',
  apiVersion: 1,
  routes: [{ id: 'strategy-compare', path: '/strategy-compare', component: StrategyCompare }],
  navigation: [
    { id: 'strategy-compare', routeId: 'strategy-compare', label: '策略对比', icon: LineChart },
  ],
}

export default extension
