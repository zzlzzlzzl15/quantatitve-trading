// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '@/lib/api'
import { PatternScan } from './Page'

/**
 * mock 数据刻意包含三类:
 *   1) 已验证买入 (三尊底|major)
 *   2) 未验证买入 (杯状带柄|major) —— 默认应被「仅已验证信号」过滤掉
 *   3) 已验证回避 (双顶|minor)
 */
const rows = [
  {
    symbol: '884254.TI', name: '旅游零售', 形态: '三尊底', 级别: 'major',
    方向: '买入候选', 突破日: '2026-12-01', 形成日: '2026-11-30',
    颈线: 4883.565, 突破价: 5100.2, 形态高度: 0.1521, 量比: 1.609, 放量确认: true,
  },
  {
    symbol: '881132.TI', name: '黑色家电', 形态: '杯状带柄', 级别: 'major',
    方向: '买入候选', 突破日: '2026-12-02', 形成日: '2026-12-01',
    颈线: 3869.26, 突破价: 3900.1, 形态高度: 0.3042, 量比: 1.209, 放量确认: true,
  },
  {
    symbol: '881200.TI', name: '光学光电子', 形态: '双顶', 级别: 'minor',
    方向: '回避', 突破日: '2026-11-28', 形成日: '2026-11-27',
    颈线: 3869.26, 突破价: 3700.1, 形态高度: 0.3042, 量比: 2.539, 放量确认: true,
  },
]

let host: HTMLDivElement
let root: Root
let client: QueryClient

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
  vi.spyOn(api, 'extDataRows').mockResolvedValue({
    id: 'ext_pattern_scan', label: '形态扫描', mode: 'snapshot',
    date: '2026-12-01', total: rows.length, limit: 2000, fields: [], rows,
  } as never)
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
        <PatternScan />
      </QueryClientProvider>,
    )
  })
  // 等待查询 resolve
  await act(async () => { await Promise.resolve() })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
}

function text(): string {
  return host.textContent ?? ''
}

it('默认展示买入候选', async () => {
  await render()
  expect(text()).toContain('旅游零售')
  expect(text()).not.toContain('光学光电子')
})

it('切到回避页显示顶部形态', async () => {
  await render()
  const avoidBtn = Array.from(host.querySelectorAll('button')).find((b) => b.textContent?.includes('回避'))
  expect(avoidBtn).toBeTruthy()
  await act(async () => { avoidBtn!.click() })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
  expect(text()).toContain('光学光电子')
  expect(text()).not.toContain('旅游零售')
})

it('级别筛选可过滤结果', async () => {
  await render()
  const select = host.querySelector('select') as HTMLSelectElement
  expect(select).toBeTruthy()
  await act(async () => {
    select.value = 'minor'
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
  // minor 级别只有回避行, 买入页应为空
  expect(text()).not.toContain('旅游零售')
})

it('默认隐藏未验证信号, 取消勾选后显示', async () => {
  await render()
  // 杯状带柄 未验证 —— 默认不展示
  expect(text()).not.toContain('黑色家电')
  const cb = Array.from(host.querySelectorAll('input[type=checkbox]')).find(
    (i) => i.parentElement?.textContent?.includes('仅已验证信号'),
  )
  expect(cb).toBeTruthy()
  await act(async () => {
    cb!.click()
  })
  await act(async () => { await new Promise((r) => setTimeout(r, 0)) })
  expect(text()).toContain('黑色家电')
})
