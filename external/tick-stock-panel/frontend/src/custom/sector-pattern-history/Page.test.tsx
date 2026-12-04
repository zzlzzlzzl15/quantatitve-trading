// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '@/lib/api'
import { SectorPatternHistory } from './Page'

/**
 * 重点验证:
 *   1. 两张表都能加载, 统计表按事件数降序
 *   2. 事件页的筛选器生效 (形态 / 方向)
 *   3. **前瞻收益的"未来数据"警告必须存在** —— 诚实性要求
 *   4. **幸存者偏差说明必须存在** —— 板块指数只有 2021-12 起
 *   5. |t| >= 2 有显著标记
 */

const STATS_ROWS = [
  {
    形态: '双底', 级别: '中形态', 方向: '底部(做多候选)', 事件数: 500,
    '5日胜率%': 52, '5日平均收益%': 0.3, '5日t值': 1.2,
    '10日胜率%': 55, '10日平均收益%': 0.8, '10日t值': 2.5,
    '20日胜率%': 53, '20日平均收益%': 1.1, '20日t值': 2.1,
    '40日胜率%': 51, '40日平均收益%': 1.4, '40日t值': 1.8,
    '10日逐年为正': '4/5', '放量确认比例%': 15, 平均形态分数: 0.62,
  },
  {
    形态: 'V形反转', 级别: '小形态', 方向: '底部(做多候选)', 事件数: 120,
    '5日胜率%': 50, '5日平均收益%': 0.1, '5日t值': 0.3,
    '10日胜率%': 52, '10日平均收益%': 0.2, '10日t值': 0.4,
    '20日胜率%': 50, '20日平均收益%': 0.1, '20日t值': 0.2,
    '40日胜率%': 49, '40日平均收益%': -0.1, '40日t值': -0.2,
    '10日逐年为正': '3/4', '放量确认比例%': 12, 平均形态分数: 0.55,
  },
]

const HISTORY_ROWS = [
  {
    板块代码: '881101.TI', 板块名称: '石油加工', 分类: '行业',
    形态: '双底', 级别: '中形态', 方向: '底部(做多候选)',
    形成日: '2023-05-01', 突破日: '2023-05-10', 等待天数: 9,
    颈线: 1234.5, 突破价: 1250.0, 形态高度占比: 0.08, 量度目标: 1333.0,
    量比: 1.8, 放量确认: true, 形态分数: 0.72,
    '前瞻5日收益%': 1.2, '前瞻10日收益%': 2.5, '前瞻20日收益%': 3.1, '前瞻40日收益%': -1.2,
  },
  {
    板块代码: '885338.TI', 板块名称: '云计算', 分类: '概念',
    形态: 'V形反转', 级别: '小形态', 方向: '底部(做多候选)',
    形成日: '2024-02-01', 突破日: '2024-02-05', 等待天数: 4,
    颈线: 880.2, 突破价: 895.0, 形态高度占比: 0.05, 量度目标: 924.0,
    量比: 2.1, 放量确认: true, 形态分数: 0.48,
    '前瞻5日收益%': -0.5, '前瞻10日收益%': -1.8, '前瞻20日收益%': -2.2, '前瞻40日收益%': -3.0,
  },
  {
    板块代码: '884032.TI', 板块名称: '民爆用品', 分类: '行业',
    形态: '双顶', 级别: '大形态', 方向: '顶部(回避/做空)',
    形成日: '2025-01-03', 突破日: '2025-01-20', 等待天数: 17,
    颈线: 2100.0, 突破价: 2080.0, 形态高度占比: 0.12, 量度目标: 1848.0,
    量比: 1.2, 放量确认: false, 形态分数: 0.81,
    '前瞻5日收益%': -2.0, '前瞻10日收益%': -4.5, '前瞻20日收益%': -6.0, '前瞻40日收益%': -8.0,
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
        <SectorPatternHistory />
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

function text() {
  return container.textContent ?? ''
}

function findButton(label: string): HTMLButtonElement {
  const btn = Array.from(container.querySelectorAll('button')).find((b) =>
    (b.textContent ?? '').includes(label),
  )
  if (!btn) throw new Error(`找不到按钮: ${label}`)
  return btn as HTMLButtonElement
}

function selects(): HTMLSelectElement[] {
  return Array.from(container.querySelectorAll('select'))
}

beforeEach(() => {
  vi.spyOn(api, 'extDataRows').mockImplementation((id: string) => {
    if (id === 'ext_sector_pattern_stats') return Promise.resolve({ rows: STATS_ROWS }) as never
    if (id === 'ext_sector_pattern_history') return Promise.resolve({ rows: HISTORY_ROWS }) as never
    return Promise.resolve({ rows: [] }) as never
  })
})

afterEach(() => {
  act(() => root?.unmount())
  container?.remove()
  vi.restoreAllMocks()
})

it('统计表加载并按事件数降序', async () => {
  mount()
  await flush()
  expect(text()).toContain('双底')
  expect(text()).toContain('V形反转')
  const bodyRows = Array.from(container.querySelectorAll('tbody tr'))
  const idxDouble = bodyRows.findIndex((r) => (r.textContent ?? '').includes('双底'))
  const idxV = bodyRows.findIndex((r) => (r.textContent ?? '').includes('V形反转'))
  // 双底(500) 应排在 V形反转(120) 前面
  expect(idxDouble).toBeGreaterThanOrEqual(0)
  expect(idxDouble).toBeLessThan(idxV)
})

it('必须显示「前瞻收益是未来数据」的警告', async () => {
  mount()
  await flush()
  expect(text()).toContain('前瞻收益是未来数据')
  expect(text()).toContain('不是')
})

it('必须说明板块指数只有 2021-12 起 + 幸存者偏差', async () => {
  mount()
  await flush()
  expect(text()).toContain('2021-12-06')
  expect(text()).toContain('幸存者偏差')
})

it('切到事件明细页并加载三只板块', async () => {
  mount()
  await flush()
  act(() => findButton('事件明细').click())
  await flush()
  expect(text()).toContain('石油加工')
  expect(text()).toContain('云计算')
  expect(text()).toContain('民爆用品')
})

it('形态筛选器生效', async () => {
  mount()
  await flush()
  act(() => findButton('事件明细').click())
  await flush()
  expect(text()).toContain('石油加工')

  const sel = selects()
  // sel[0] = 前瞻期, sel[1] = 形态
  act(() => {
    sel[1].value = 'V形反转'
    sel[1].dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
  expect(text()).not.toContain('石油加工')
  expect(text()).toContain('云计算')
})

it('方向筛选器生效', async () => {
  mount()
  await flush()
  act(() => findButton('事件明细').click())
  await flush()

  const sel = selects()
  // sel[3] = 方向
  act(() => {
    sel[3].value = '顶部'
    sel[3].dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
  expect(text()).not.toContain('石油加工')
  expect(text()).toContain('民爆用品')
})

it('筛选后显示汇总统计', async () => {
  mount()
  await flush()
  act(() => findButton('事件明细').click())
  await flush()
  expect(text()).toContain('筛选后')
  expect(text()).toContain('胜率')
})

it('前瞻期切换会改变统计列', async () => {
  mount()
  await flush()
  expect(text()).toContain('10日胜率')
  const sel = selects()
  act(() => {
    sel[0].value = '20'
    sel[0].dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
  expect(text()).toContain('20日胜率')
})

it('|t| >= 2 的单元格标记为显著', async () => {
  mount()
  await flush()
  // 双底 10日 t=2.5 → 应带 text-bull 类
  const cell = Array.from(container.querySelectorAll('td')).find(
    (td) => (td.textContent ?? '').trim() === '2.50',
  )
  expect(cell).toBeTruthy()
  const span = cell?.querySelector('span')
  expect(span?.className).toContain('text-bull')
})

it('无数据时显示提示而非崩溃', async () => {
  vi.spyOn(api, 'extDataRows').mockResolvedValue({ rows: [] } as never)
  mount()
  await flush()
  expect(text()).toContain('暂无数据')
})
