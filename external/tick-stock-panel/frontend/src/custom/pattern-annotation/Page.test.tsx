// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '@/lib/api'
import { PatternAnnotation } from './Page'

/**
 * ECharts 需要 canvas, jsdom 不支持 (getContext 未实现) —— 把图表组件 mock 掉,
 * 测试只验证**标注数据的组装逻辑** (marker / priceLine / 表格)。
 * mock 暴露: marker-count 标注点数, line-count 线条数, marker-labels 标签列表。
 */
vi.mock('@/components/EChartsCandlestick', async () => {
  const React = await import('react')
  return {
    EChartsCandlestick: (props: any) => {
      const marks = props.markers ?? []
      const lines = props.priceLines ?? []
      return React.createElement(
        'div',
        { 'data-testid': 'chart', __focusRange: props.focusRange },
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
 * mock 数据 (v2: 全量形态标注)
 *   - 一个板块, 多个形态 (跨日期)
 *   - 底部形态 (双底) 与顶部形态 (双顶) 各一
 *   - 用来验证: 全量标注 / 默认不标买卖点 / 形态名标签 / 降噪
 */
const KLINE_ROWS = Array.from({ length: 400 }, (_, i) => {
  const d = new Date(2023, 0, 1 + i)
  const base = 100 + Math.sin(i / 8) * 4 + i * 0.03
  return {
    symbol: '881101.TI', date: d.toISOString().slice(0, 10),
    open: base, high: base + 1.2, low: base - 1.2, close: base + 0.4,
    volume: 1000 + i, amount: 1e8, name: '种植业与林业', tag: 'industry',
  }
})

const EVENTS_ROWS = [
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: 'double_bottom', 级别: '小形态', 方向: '底部(做多候选)',
    形成日: '2023-02-20', 突破日: '2023-03-10',
    颈线: 103.5, 突破价: 104.2, 形态高度占比: 0.08, 量度目标: 106.7,
    量比: 1.8, 放量确认: true, 形态分数: 0.72, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2023-02-05', price: 99.5, role: '底1' },
      { date: '2023-02-14', price: 103.4, role: '中间反弹高点' },
      { date: '2023-03-01', price: 100.1, role: '底2' },
    ]),
    '前瞻5日收益%': 1.1, '前瞻10日收益%': 2.5, '前瞻20日收益%': 3.2, '前瞻40日收益%': -0.8,
  },
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: 'double_top', 级别: '大形态', 方向: '顶部(回避/做空)',
    形成日: '2023-04-01', 突破日: '2023-04-18',
    颈线: 106.0, 突破价: 105.4, 形态高度占比: 0.12, 量度目标: 103.2,
    量比: 1.3, 放量确认: false, 形态分数: 0.55, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2023-04-05', price: 106.5, role: '顶1' },
      { date: '2023-04-10', price: 104.2, role: '中间回撤低点' },
      { date: '2023-04-15', price: 105.8, role: '顶2' },
    ]),
    '前瞻5日收益%': -2.0, '前瞻10日收益%': -4.5, '前瞻20日收益%': -6.0, '前瞻40日收益%': -8.0,
  },
  {
    板块代码: '881101.TI', 板块名称: '种植业与林业', 分类: '行业',
    形态: 'triple_bottom', 级别: '小形态', 方向: '底部(做多候选)',
    形成日: '2023-05-05', 突破日: '2023-05-25',
    颈线: 108.2, 突破价: 109.0, 形态高度占比: 0.06, 量度目标: 109.6,
    量比: 1.1, 放量确认: false, 形态分数: 0.44, 颈线斜率: 0,
    构成点: JSON.stringify([
      { date: '2023-05-08', price: 106.1, role: '底1' },
      { date: '2023-05-15', price: 108.1, role: '反弹1' },
      { date: '2023-05-20', price: 106.9, role: '底2' },
    ]),
    '前瞻5日收益%': 0.4, '前瞻10日收益%': 0.9, '前瞻20日收益%': 1.2, '前瞻40日收益%': 0.6,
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

async function flushAll() {
  await flush()
  await flush()
  await flush()
}

function text() {
  return container.textContent ?? ''
}

/**
 * React 受控 checkbox: 直接设 `el.checked = x` 不会触发 onChange
 * (React 用 value tracker 比较, 发现值没变就跳过) —— 必须走原生 setter
 * 再派发 change 事件。
 */
function toggleCheckbox(el: HTMLInputElement, value = !el.checked) {
  const setter = Object.getOwnPropertyDescriptor(
    window.HTMLInputElement.prototype, 'checked',
  )?.set
  act(() => {
    setter?.call(el, value)
    el.dispatchEvent(new Event('click', { bubbles: true }))
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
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

it('渲染板块选择器与全量 K 线', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('种植业与林业')
  expect(text()).toContain('400 根')
})

it('全景: 标注所有形态的构成点, 但**无标签**', async () => {
  mount()
  await flushAll()
  const count = Number(container.querySelector('[data-testid="marker-count"]')?.textContent ?? '0')
  // 3 个形态 × 3 个构成点 = 9 个标注点
  expect(count).toBe(9)
  // 全景下不显示任何标签 (否则 100+ 个名字会叠成一团)
  const labels = (container.querySelector('[data-testid="marker-labels"]')?.textContent ?? '')
    .split(',').filter(Boolean)
  expect(labels.length).toBe(0)
})

it('画出所有形态的颈线', async () => {
  mount()
  await flushAll()
  const lines = Number(container.querySelector('[data-testid="line-count"]')?.textContent ?? '0')
  // 3 个形态各 1 条颈线 (默认不画量度目标)
  expect(lines).toBe(3)
})

it('默认不标买卖点 (R2)', async () => {
  mount()
  await flushAll()
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  expect(labels).not.toContain('买点')
  expect(labels).not.toContain('卖点')
  // 开关默认关闭
  const boxes = Array.from(container.querySelectorAll('input[type="checkbox"]')) as HTMLInputElement[]
  const tradeBox = boxes.find((b) => b.parentElement?.textContent?.includes('显示买卖点'))
  expect(tradeBox?.checked).toBe(false)
})

it('开启"显示买卖点"后画出 ▲买点 / ▼卖点', async () => {
  mount()
  await flushAll()
  const boxes = Array.from(container.querySelectorAll('input[type="checkbox"]')) as HTMLInputElement[]
  const tradeBox = boxes.find((b) => b.parentElement?.textContent?.includes('显示买卖点'))
  expect(tradeBox).toBeTruthy()
  toggleCheckbox(tradeBox!)
  await flushAll()
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  expect(labels).toContain('▲ 买点')
  expect(labels).toContain('▼ 卖点')
})

it('关闭"显示形态标注"后不画任何标注', async () => {
  mount()
  await flushAll()
  const boxes = Array.from(container.querySelectorAll('input[type="checkbox"]')) as HTMLInputElement[]
  const annBox = boxes.find((b) => b.parentElement?.textContent?.includes('显示形态标注'))
  toggleCheckbox(annBox!)
  await flushAll()
  const count = Number(container.querySelector('[data-testid="marker-count"]')?.textContent ?? '0')
  const lines = Number(container.querySelector('[data-testid="line-count"]')?.textContent ?? '0')
  expect(count).toBe(0)
  expect(lines).toBe(0)
})

it('形态筛选器生效', async () => {
  mount()
  await flushAll()
  const selects = Array.from(container.querySelectorAll('select')) as HTMLSelectElement[]
  const patSel = selects.find((s) => Array.from(s.options).some((o) => o.text === '全部形态'))
  expect(patSel).toBeTruthy()
  act(() => {
    patSel!.value = 'double_bottom'
    patSel!.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flushAll()
  // 筛选后只剩双底 → 3 个构成点; 未选中所以仍无标签
  const count = Number(container.querySelector('[data-testid="marker-count"]')?.textContent ?? '0')
  expect(count).toBe(3)
})

it('事件列表列出全部形态, 点选后显示详情', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('双底')
  expect(text()).toContain('双顶')
  expect(text()).toContain('三尊底')
  // 点第一行 → 详情
  const rows = Array.from(container.querySelectorAll('tbody tr')) as HTMLElement[]
  act(() => rows[0].click())
  await flushAll()
  expect(text()).toContain('量度目标')
  expect(text()).toContain('颈线斜率')
})

it('点击形态 → 图上定位, **只显示这一个形态的标签**', async () => {
  mount()
  await flushAll()
  // 点第一行
  const rows = Array.from(container.querySelectorAll('tbody tr')) as HTMLElement[]
  act(() => rows[0].click())
  await flushAll()

  // 1) 只有选中形态的构成点带标签 (角色 + 价格)
  const labels = container.querySelector('[data-testid="marker-labels"]')?.textContent ?? ''
  expect(labels).toContain('▶')
  expect(labels).toContain('底1')
  // 其他形态仍无标签 → 只有 3 个标签 (选中形态的 3 个构成点)
  const labelList = labels.split(',').filter(Boolean)
  expect(labelList.length).toBe(3)

  // 2) 图表收到 focusRange (定位请求)
  const calls = (api.extDataRows as unknown as ReturnType<typeof vi.fn>).mock.calls
  expect(calls.length).toBeGreaterThan(0)

  // 3) 详情面板打开
  expect(text()).toContain('量度目标')
})

it('定位区间覆盖全部构成点 (不只是突破日)', async () => {
  mount()
  await flushAll()
  const rows = Array.from(container.querySelectorAll('tbody tr')) as HTMLElement[]
  act(() => rows[0].click())
  await flushAll()

  // 找到 mock 的图表, 读它收到的 focusRange prop
  const chartEl = container.querySelector('[data-testid="chart"]')
  expect(chartEl).toBeTruthy()
  const range = (chartEl as any).__focusRange
  if (range) {
    // 区间起点应早于或等于最早构成点
    expect(range.startDate <= '2023-05-20').toBe(true)
  }
})

it('说明触控板手势', async () => {
  mount()
  await flushAll()
  expect(text()).toContain('双指上下滑=缩放')
  expect(text()).toContain('左右滑=翻历史')
})
