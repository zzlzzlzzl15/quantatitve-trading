import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { Activity } from 'lucide-react'

const SectorPriceAction = lazy(
  () => import('./Page').then((m) => ({ default: m.SectorPriceAction })),
)

const extension: FrontendExtension = {
  id: 'official.sector-price-action',
  apiVersion: 1,
  routes: [{ id: 'sector-price-action', path: '/sector-price-action', component: SectorPriceAction }],
  navigation: [
    {
      id: 'sector-price-action',
      routeId: 'sector-price-action',
      label: '板块价格行为',
      icon: Activity,
      order: 520,
    },
  ],
}

export default extension
