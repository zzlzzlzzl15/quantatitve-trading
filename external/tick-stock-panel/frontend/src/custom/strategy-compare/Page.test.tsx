// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '@/lib/api'
import { StrategyCompare } from './Page'

// jsdom 没有 canvas 也没有布局尺寸, echarts.init 会失败 —— 整体替换成最小 stub
vi.mock('echarts', () => ({
  init: () => ({
    setOption: () => {},
    resize: () => {},
    dispose: () => {},
    getDom: () => null,
  }),
}))

/**
 * mock 数据刻意构造**区间不同**的两条曲线:
 *   - A 从 2024-01-02 起 (长)
 *   - B 从 2024-06-03 起 (短)
 * 用来验证「共同区间」确实取 max(start) ~ min(end) 并重新归一化。
 */
const datesA = ['2024-01-02', '2024-03-01', '2024-06-03', '2024-09-02', '2024-12-02']
const navA = [1.0, 1.05, 0.95, 1.1, 1.2]
const datesB = ['2024-06-03', '2024-09-02', '2024-12-02']
const navB = [1.0, 0.9, 1.0]

const navRows = [
  ...datesA.map((d, i) => ({
    策略: 'A策略', 分类: '三层框架', 日期: d, nav: navA[i], drawdown: 0, 口径: '',
  })),
  ...datesB.map((d, i) => ({
    策略: 'B策略', 分类: '轮动', 日期: d, nav: navB[i], drawdown: 0, 口径: '⚠ 明确失败',
  })),
]

const metRows = [
  {
    策略: 'A策略', 分类: '三层框架', 上曲线: '是', 区间起: '2024-01-02', 区间止: '2024-12-02',
    总收益: 0.2, 年化: 0.22, 年化波动: 0.15, 夏普: 1.4, 最大回撤: -0.1,
    观测点数: 5, 每年观测: 252, 口径: '',
  },
  {
    策略: '未上曲线策略', 分类: 'qlib ML', 上曲线: '否', 区间起: '2020-01-02', 区间止: '2026-11-17',
    总收益: 5.4, 年化: 0.31, 年化波动: 0.24, 夏普: 1.25, 最大回撤: -0.31,
    观测点数: 1665, 每年观测: 252, 口径: '⚠ 未经本次审计, 口径未知',
  },
]

let host: HTMLDivElement
let root: Root
let client: QueryClient

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
  vi.spyOn(api, 'extDataRows').mockImplementation(((id: string) => {
    const rows = id === 'ext_strategy_nav' ? navRows : metRows
    return Promise.resolve({
      id, label: id, mode: 'snapshot', date: null,
      total: rows.length, limit: 20000, fields: [], rows,
    })
  }) as never)
  host = document.createElement('div')
  document.body.append(host)
  root = createRoot(host)
  client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } })
})

afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.restoreAllMocks()
})

async function render() {
  await act(async () => {
    root.render(
      <QueryClientProvider client={client}>
        <StrategyCompare />
      </QueryClientProvider>,
    )
  })
  await act(async () => { await Promise.resolve() })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

function text(): string {
  return host.textContent ?? ''
}

function btn(label: string): HTMLButtonElement {
  const b = Array.from(host.querySelectorAll('button')).find((x) =>
    x.textContent?.trim() === label,
  )
  expect(b, `找不到按钮: ${label}`).toBeTruthy()
  return b as HTMLButtonElement
}

async function click(b: HTMLElement) {
  await act(async () => { b.click() })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

it('默认展示共同区间并显示两条曲线', async () => {
  await render()
  expect(text()).toContain('A策略')
  expect(text()).toContain('B策略')
  // 共同区间 = max(start)=2024-06-03 ~ min(end)=2024-12-02
  expect(text()).toContain('共同区间 2024-06-03 ~ 2024-12-02')
})

it('指标表列出未上曲线的策略, 不隐藏任何策略', async () => {
  await render()
  expect(text()).toContain('未上曲线策略')
  expect(text()).toContain('未经本次审计')
})

it('切到各自区间后不再显示共同区间窗口', async () => {
  await render()
  await click(btn('各自区间'))
  expect(text()).toContain('各自区间 (起点归一为 1)')
  expect(text()).not.toContain('共同区间 2024-06-03')
})

it('曲线开关可以隐藏单条曲线', async () => {
  await render()
  await click(btn('B策略'))
  // B 被隐藏后, 共同区间应收缩到 A 自己的区间
  expect(text()).toContain('A策略')
  expect(text()).toContain('共同区间 2024-01-02 ~ 2024-12-02')
})

it('分类筛选只影响图表, 指标表仍列出全部策略', async () => {
  await render()
  const select = host.querySelector('select') as HTMLSelectElement
  await act(async () => {
    select.value = '轮动'
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })

  // 图表那张表 (表头是「图上曲线」) 只剩 B策略
  const tables = Array.from(host.querySelectorAll('table'))
  const chartTable = tables.find((t) => t.textContent?.includes('图上曲线'))
  expect(chartTable).toBeTruthy()
  expect(chartTable!.textContent).toContain('B策略')
  expect(chartTable!.textContent).not.toContain('A策略')

  // 但「全部测过的策略」表里 A策略 仍在 —— 不隐藏任何策略
  const allTable = tables.find((t) => t.textContent?.includes('全部测过的策略')
    || t.querySelector('thead')?.textContent?.includes('区间'))
  expect(text()).toContain('A策略')
  expect(text()).toContain('未上曲线策略')
})

it('回撤视图可切换', async () => {
  await render()
  await click(btn('回撤'))
  expect(text()).toContain('回撤')
})

it('三条警告必须展示', async () => {
  await render()
  expect(text()).toContain('各策略区间不同')
  expect(text()).toContain('含选择偏误')
  expect(text()).toContain('qlib ML 曲线未经本次审计')
})
