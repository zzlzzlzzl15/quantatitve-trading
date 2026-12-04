import { lazy } from 'react'
import type { FrontendExtension } from '@/extensions/types'
import { Layers } from 'lucide-react'

const PatternAnnotation = lazy(() =>
  import('./Page').then((m) => ({ default: m.PatternAnnotation })),
)

const extension: FrontendExtension = {
  id: 'official.pattern-annotation',
  apiVersion: 1,
  routes: [
    {
      id: 'pattern-annotation',
      path: '/pattern-annotation',
      component: PatternAnnotation,
    },
  ],
  navigation: [
    {
      id: 'pattern-annotation',
      routeId: 'pattern-annotation',
      label: '形态标注',
      icon: Layers,
    },
  ],
}

export default extension
