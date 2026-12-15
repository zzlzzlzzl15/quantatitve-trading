import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { Activity } from 'lucide-react'

const TimingCurve = lazy(
  () => import('./Page').then((m) => ({ default: m.TimingCurve })),
)

const extension: FrontendExtension = {
  id: 'official.timing-curve',
  apiVersion: 1,
  routes: [{ id: 'timing-curve', path: '/timing-curve', component: TimingCurve }],
  navigation: [
    {
      id: 'timing-curve',
      routeId: 'timing-curve',
      label: '大盘择时',
      icon: Activity,
      order: 530,
    },
  ],
}

export default extension
