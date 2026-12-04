// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '@/lib/api'
import { PatternAnnotation } from './Page'

/**
 * ECharts 需要 canvas, jsdom 不支持 (getContext 未实现) —— 这里把图表组件
 * mock 掉, 测试只验证**标注数据的组装逻辑** (marker / priceLine / 表格),
 * 图表渲染本身由真实环境验证。
 */
vi.mock('@/components/EChartsCandlestick', async () => {
  const React = await import('react')
  return {
    EChartsCandlestick: (props: any) => {
      const marks = props.markers ?? []
      const lines = props.priceLines ?? []
      return React.createElement(
        'div',
        { 'data-testid': 'chart' },
        React.createElement('span', { 'data-testid': 'marker-count' }, String(marks.length)),
        React.createElement('span', { 'data-testid': 'line-count' }, String(lines.length)),
        React.createElement(
          'span',
          { 'data-testid': 'marker-labels' },
          marks.map((m: any) => m.label).join(','),
        ),
      )
    },
  }
})

/**
 * mock 数据:
 *   - 一个有形态事件的板块 (双底, 含构成点)
 *   - 一条 K 线序列
 *   - 顶部形态 (双顶) 用于验证方向配色
 */
const KLINE_ROWS = Array.from({ length: 120 }, (_, i) => {
  const d = new Date(2024, 0, 1 + i)  // 2024-01-01 起 120 天 → 覆盖 2024-04
  const date = d.toISOString().slice(0, 10)
  const base = 100 + Math.sin(i / 6) * 4 + i * 0.05
  return {
    symbol: '881101.TI', date,
    open: base, high: base + 1.2, low: base - 1.2, close: base + 0.4,
    volume: 1000 + i, amount: 1e8, name: '种植业与林业', tag: 'industry',
  }
})

const EVENTS_ROWS = [
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 形态: '双底', 级别: '小形态',
    方向: '底部(做多候选)', 形成日: '2024-02-20', 突破日: '2024-03-10',
    颈线: 103.5, 突破价: 104.2, 量比: 1.8, 形态分数: 0.72,
    颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2024-02-05', price: 99.5, role: '底1' },
      { date: '2024-02-14', price: 103.4, role: '中间反弹高点' },
      { date: '2024-03-01', price: 100.1, role: '底2' },
    ]),
  },
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 形态: '双顶', 级别: '小形态',
    方向: '顶部(回避/做空)', 形成日: '2024-03-20', 突破日: '2024-04-05',
    颈线: 106.0, 突破价: 105.4, 量比: 1.3, 形态分数: 0.55,
    颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2024-03-22', price: 106.5, role: '顶1' },
      { date: '2024-03-28', price: 104.2, role: '中间回撤低点' },
      { date: '2024-04-01', price: 105.8, role: '顶2' },
    ]),
  },
]

let container: HTMLDivElement
let root: Root

function mount() {
  container = document.createElement('div')
  document.body.appendChild(container)
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  root = createRoot(container)
  act(() => {
    root.render(
      <QueryClientProvider client={qc}>
        <PatternAnnotation />
      </QueryClientProvider>,
    )
  })
}

async function flush() {
  await act(async () => {
    await Promise.resolve()
    await new Promise((r) => setTimeout(r, 30))
  })
}

/**
 * 候选板块是异步加载的 —— 加载完后 active 才确定, 才会触发 K 线/事件查询。
 * 所以需要多冲一轮才能看到最终渲染。
 */
async function flushAll() {
  await flush()
  await flush()
  await flush()
}

function text() {
  return container.textContent ?? ''
}

beforeEach(() => {
  // jsdom 没有 ResizeObserver, EChartsCandlestick 用它做尺寸自适应
  if (!('ResizeObserver' in globalThis)) {
    ;(globalThis as any).ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  }
  vi.spyOn(api, 'extDataRows').mockImplementation((id: string, opts?: any) => {
    if (id === 'ext_pattern_kline') {
      const f = opts?.filter ?? ''
      if (f.includes('symbol:881101.TI')) {
        return Promise.resolve({ rows: KLINE_ROWS, total: KLINE_ROWS.length }) as never
      }
      return Promise.resolve({ rows: [], total: 0 }) as never
    }
    if (id === 'ext_sector_pattern_history') {
      const f = opts?.filter ?? ''
      if (f.includes('板块代码:881101.TI')) {
        return Promise.resolve({ rows: EVENTS_ROWS, total: EVENTS_ROWS.length }) as never
      }
      // 候选列表
      return Promise.resolve({ rows: EVENTS_ROWS, total: EVENTS_ROWS.length }) as never
    }
    return Promise.resolve({ rows: [], total: 0 }) as never
  })
})

afterEach(() => {
  act(() => root?.unmount())
  container?.remove()
  vi.restoreAllMocks()
})

it('渲染板块选择器与 K 线统计', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('种植业与林业')
  expect(text()).toContain('K线')
})

it('事件表列出形态与构成点角色', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('双底')
  expect(text()).toContain('底1')
  expect(text()).toContain('中间反弹高点')
  expect(text()).toContain('底2')
})

it('图例说明各标注含义', async () => {
  mount()
  await flush()
  expect(text()).toContain('图例')
  expect(text()).toContain('底部形态颈线')
  expect(text()).toContain('顶部形态颈线')
})

it('说明为什么不用 /api/kline/daily', async () => {
  mount()
  await flush()
  expect(text()).toContain('ext_pattern_kline')
  expect(text()).toContain('/api/kline/daily')
})

it('K 线数量正确显示', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('120 根')
})

it('组装出构成点 marker 与颈线 priceLine', async () => {
  mount()
  await flushAll()
  const markerCount = Number(container.querySelector('[data-testid="marker-count"]')?.textContent ?? '0')
  const lineCount = Number(container.querySelector('[data-testid="line-count"]')?.textContent ?? '0')
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  // 2 个突破点 + 6 个构成点 = 8
  expect(markerCount).toBe(8)
  // 2 条颈线 (双底 + 双顶)
  expect(lineCount).toBe(2)
  expect(labels).toContain('底1')
  expect(labels).toContain('中间反弹高点')
  expect(labels).toContain('顶1')
  expect(labels).toContain('中间回撤低点')
})

it('extDataRows 透传 filter 参数', async () => {
  mount()
  await flushAll()
  const calls = (api.extDataRows as unknown as ReturnType<typeof vi.fn>).mock.calls
  const filters = calls.map((c: any[]) => c[1]?.filter).filter(Boolean)
  expect(filters.length).toBeGreaterThan(0)
  expect(filters.some((f: string) => f.includes('symbol:'))).toBe(true)
})
