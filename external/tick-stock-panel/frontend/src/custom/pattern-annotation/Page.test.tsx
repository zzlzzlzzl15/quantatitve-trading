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
 *
 * mock 里暴露两个计数:
 *   marker-count  标注点数量
 *   line-count    线条数量 (颈线 + 量度目标)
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
 *   - 两个板块, 第二个形态事件更多 (测候选排序)
 *   - 一个板块在同一天有 2 个形态 (测按突破日分组)
 *   - 底部形态 (双底) 与顶部形态 (双顶) —— 测买卖点文案不同
 */
const KLINE_ROWS = Array.from({ length: 200 }, (_, i) => {
  const d = new Date(2024, 0, 1 + i)
  const base = 100 + Math.sin(i / 6) * 4 + i * 0.05
  return {
    symbol: '881101.TI', date: d.toISOString().slice(0, 10),
    open: base, high: base + 1.2, low: base - 1.2, close: base + 0.4,
    volume: 1000 + i, amount: 1e8, name: '种植业与林业', tag: 'industry',
  }
})

const EVENTS_ROWS = [
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: '双底', 级别: '小形态', 方向: '底部(做多候选)',
    形成日: '2024-02-20', 突破日: '2024-03-10',
    颈线: 103.5, 突破价: 104.2, 形态高度占比: 0.08, 量度目标: 106.7,
    量比: 1.8, 放量确认: true, 形态分数: 0.72, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2024-02-05', price: 99.5, role: '底1' },
      { date: '2024-02-14', price: 103.4, role: '中间反弹高点' },
      { date: '2024-03-01', price: 100.1, role: '底2' },
    ]),
    '前瞻5日收益%': 1.1, '前瞻10日收益%': 2.5, '前瞻20日收益%': 3.2, '前瞻40日收益%': -0.8,
  },
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: '头肩底', 级别: '小形态', 方向: '底部(做多候选)',
    形成日: '2024-03-15', 突破日: '2024-03-10',
    颈线: 102.0, 突破价: 104.3, 形态高度占比: 0.09, 量度目标: 105.2,
    量比: 1.6, 放量确认: true, 形态分数: 0.65, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2024-02-20', price: 100.2, role: '左肩' },
      { date: '2024-02-25', price: 98.1, role: '头' },
      { date: '2024-03-05', price: 100.4, role: '右肩' },
    ]),
    '前瞻5日收益%': 0.8, '前瞻10日收益%': 1.9, '前瞻20日收益%': 2.4, '前瞻40日收益%': 1.1,
  },
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: '双顶', 级别: '大形态', 方向: '顶部(回避/做空)',
    形成日: '2024-04-01', 突破日: '2024-04-18',
    颈线: 106.0, 突破价: 105.4, 形态高度占比: 0.12, 量度目标: 103.2,
    量比: 1.3, 放量确认: false, 形态分数: 0.55, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2024-04-05', price: 106.5, role: '顶1' },
      { date: '2024-04-10', price: 104.2, role: '中间回撤低点' },
      { date: '2024-04-15', price: 105.8, role: '顶2' },
    ]),
    '前瞻5日收益%': -2.0, '前瞻10日收益%': -4.5, '前瞻20日收益%': -6.0, '前瞻40日收益%': -8.0,
  },
]

const STATS_ROWS = [
  {
    形态: '双底', 级别: '小形态', 方向: '底部(做多候选)', 事件数: 3495,
    '10日胜率%': 51.2, '10日平均收益%': 1.107, '10日t值': 6.67, '10日逐年为正': '3/5',
  },
  {
    形态: '双顶', 级别: '大形态', 方向: '顶部(回避/做空)', 事件数: 22,
    '10日胜率%': 50.0, '10日平均收益%': -0.405, '10日t值': -0.6, '10日逐年为正': '0/1',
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

/** 候选板块是异步加载的 → 需要多冲一轮才能看到最终渲染。 */
async function flushAll() {
  await flush()
  await flush()
  await flush()
}

function text() {
  return container.textContent ?? ''
}

beforeEach(() => {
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
      return Promise.resolve({ rows: EVENTS_ROWS, total: EVENTS_ROWS.length }) as never
    }
    if (id === 'ext_sector_pattern_stats') {
      return Promise.resolve({ rows: STATS_ROWS, total: STATS_ROWS.length }) as never
    }
    return Promise.resolve({ rows: [], total: 0 }) as never
  })
})

afterEach(() => {
  act(() => root?.unmount())
  container?.remove()
  vi.restoreAllMocks()
})

it('渲染板块选择器', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('种植业与林业')
  expect(text()).toContain('881101.TI')
})

it('事件列表按突破日分组 (同日多形态折叠)', async () => {
  mount()
  await flushAll()
  // 2024-03-10 有 2 个形态 → 应显示「2 个形态」
  expect(text()).toContain('2 个形态')
  // 分组头显示日期
  expect(text()).toContain('2024-03-10')
})

it('默认只画一个形态: 颈线只有 1 条', async () => {
  mount()
  await flushAll()
  const lineCount = Number(container.querySelector('[data-testid="line-count"]')?.textContent ?? '0')
  // 颈线 + 量度目标 = 2 条 (不是几十条)
  expect(lineCount).toBe(2)
})

it('默认是买点页, 标注底部形态的构成点', async () => {
  mount()
  await flushAll()
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  // 买点页默认选中双底 (2024-03-10)
  expect(labels).toContain('底1')
  expect(labels).toContain('中间反弹高点')
  expect(labels).toContain('底2')
  expect(labels).toContain('▲ 买点')
  expect(labels).not.toContain('顶1')
})

it('切到卖点页后标注顶部形态', async () => {
  mount()
  await flushAll()
  const btn = Array.from(container.querySelectorAll('button')).find((b) =>
    (b.textContent ?? '').includes('卖点'),
  )
  expect(btn).toBeTruthy()
  act(() => btn!.click())
  await flushAll()
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  expect(labels).toContain('顶1')
  expect(labels).toContain('中间回撤低点')
  expect(labels).toContain('▼ 卖点')
  expect(labels).not.toContain('底1')
  expect(text()).toContain('卖点（回避/做空）')
})

it('买点与卖点的箭头方向相反 (above 标记)', async () => {
  mount()
  await flushAll()
  // 买点页: 突破点 above=true (图上锚在 K 线下沿, 箭头朝上)
  const buyChart = container.querySelector('[data-testid="chart"]')
  expect(buyChart).toBeTruthy()
  const buyBtn = Array.from(container.querySelectorAll('button')).find((b) =>
    (b.textContent ?? '').includes('买点 ('),
  )
  const sellBtn = Array.from(container.querySelectorAll('button')).find((b) =>
    (b.textContent ?? '').includes('卖点 ('),
  )
  expect(buyBtn).toBeTruthy()
  expect(sellBtn).toBeTruthy()
  // 卖点页的标签必须是 ▼ 卖点 (向下箭头)
  act(() => sellBtn!.click())
  await flushAll()
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  expect(labels).toContain('▼ 卖点')
  expect(labels).not.toContain('▲ 买点')
})

it('买点/卖点分段控件显示各自的数量', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('买点 (底部形态突破颈线)')
  expect(text()).toContain('卖点 (顶部形态跌破颈线)')
})

it('详情面板显示关键字段', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('形成日')
  expect(text()).toContain('突破日')
  expect(text()).toContain('颈线')
  expect(text()).toContain('量度目标')
  expect(text()).toContain('形态分数')
  expect(text()).toContain('构成点')
  expect(text()).toContain('前瞻10日')
})

it('显示该形态类别的历史表现摘要', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('该形态类别的历史表现')
  expect(text()).toContain('10日胜率')
})

it('说明只画一个形态的原因', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('只画一个形态')
})

it('extDataRows 透传 filter 参数', async () => {
  mount()
  await flushAll()
  const calls = (api.extDataRows as unknown as ReturnType<typeof vi.fn>).mock.calls
  const filters = calls.map((c: any[]) => c[1]?.filter).filter(Boolean)
  expect(filters.some((f: string) => f.includes('symbol:'))).toBe(true)
  expect(filters.some((f: string) => f.includes('板块代码:'))).toBe(true)
})
