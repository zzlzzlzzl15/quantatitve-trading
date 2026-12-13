/**
 * 策略对比 —— 所有测过的策略的净值曲线与指标横向比较。
 *
 * 数据源: 两张 ext-data 表 (由 scripts/export_strategy_compare.py 生成)
 *   `ext_strategy_nav`     —— 精选 12 条日频净值曲线 (给图表)
 *   `ext_strategy_metrics` —— 全部 30 个策略的指标 (给表格, 图表放不下的都在这)
 *
 * ⚠️ 三条必须一起读的警告 (页面里也有展示):
 *   1. **各策略区间不同** —— 三层框架 2022-06 起 / qlib ML 2020-01 起 / 轮动 2016 起。
 *      跨区间比净值曲线是误导的 (2020-21 是牛市, 2022-24 是熊市)。
 *      页面提供「各自区间」与「共同区间」两种视图。
 *   2. **「全样本白名单」变体含选择偏误** —— 白名单从含测试期的全样本挖出。
 *      诚实的对照是 walk-forward 变体。
 *   3. **qlib ML 曲线未经本次审计** —— 来自早前会话的 mlruns 产物,
 *      未验证是否含未来数据、股票池口径为何。
 *
 * 指标始终按**当前显示窗口**重新计算, 保证图表与表格口径一致。
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import * as echarts from 'echarts'
import type { EChartsOption } from 'echarts'
import { RefreshCw, LineChart } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'
import { useChartTheme } from '@/lib/theme'

const NAV_TABLE = 'ext_strategy_nav'
const MET_TABLE = 'ext_strategy_metrics'
/** ext-data /rows 单次上限 20,000 行 (后端 le=20000); 本表 ~1.8 万行, 一次取完 */
const NAV_LIMIT = 20000

type Row = Record<string, any>
type PeriodMode = 'own' | 'common'
type ChartMode = 'nav' | 'drawdown'

interface Series {
  name: string
  group: string
  note: string
  dates: string[]
  nav: number[]
}

interface Metric {
  total: number
  ann: number
  vol: number
  sharpe: number
  mdd: number
  n: number
  start: string
  end: string
}

const GROUP_ORDER = ['三层框架', '轮动', 'qlib ML', '基准']
const GROUP_COLOR: Record<string, string> = {
  三层框架: '#3b82f6',
  轮动: '#f59e0b',
  'qlib ML': '#a855f7',
  基准: '#6b7280',
}

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : NaN
}

function pct(v: number, digits = 1): string {
  return Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : '—'
}

/** 由窗口内的净值算指标。`perYear` 是每年观测点数, 低频曲线不能用 252。 */
function computeMetric(dates: string[], nav: number[]): Metric | null {
  const n = nav.length
  if (n < 2 || !(nav[0] > 0)) return null
  const rets: number[] = []
  for (let i = 1; i < n; i++) {
    if (nav[i - 1] > 0) rets.push(nav[i] / nav[i - 1] - 1)
  }
  if (rets.length < 2) return null
  const d0 = Date.parse(dates[0])
  const d1 = Date.parse(dates[n - 1])
  const years = d1 > d0 ? (d1 - d0) / 86_400_000 / 365.25 : n / 252
  // 用观测点密度估计 perYear (低频曲线的相邻点不是一天)
  const perYear = years > 0 ? n / years : 252
  const total = nav[n - 1] / nav[0] - 1
  const ann = years > 0 && nav[n - 1] > 0 ? Math.pow(nav[n - 1] / nav[0], 1 / years) - 1 : NaN
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length
  const variance =
    rets.reduce((a, r) => a + (r - mean) ** 2, 0) / Math.max(1, rets.length - 1)
  const sd = Math.sqrt(variance)
  const vol = sd * Math.sqrt(perYear)
  const sharpe = sd > 0 ? (mean / sd) * Math.sqrt(perYear) : NaN
  let peak = nav[0]
  let mdd = 0
  for (const x of nav) {
    peak = Math.max(peak, x)
    mdd = Math.min(mdd, x / peak - 1)
  }
  return { total, ann, vol, sharpe, mdd, n, start: dates[0], end: dates[n - 1] }
}

function drawdownOf(nav: number[]): number[] {
  let peak = nav.length ? nav[0] : 1
  return nav.map((x) => {
    peak = Math.max(peak, x)
    return x / peak - 1
  })
}

function useEChart(option: EChartsOption | null, deps: unknown[]) {
  const ref = useRef<HTMLDivElement>(null)
  const instRef = useRef<echarts.ECharts | null>(null)
  const appliedRef = useRef<EChartsOption | null>(null)

  useEffect(() => {
    const onResize = () => instRef.current?.resize()
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
      instRef.current?.dispose()
      instRef.current = null
    }
  }, [])

  useEffect(() => {
    if (!ref.current) return
    if (!instRef.current) {
      instRef.current = echarts.init(ref.current, undefined, { renderer: 'canvas' })
      appliedRef.current = null
      if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(() => instRef.current?.resize()).observe(ref.current)
      }
    }
    if (option && appliedRef.current !== option) {
      instRef.current.setOption(option, { notMerge: true })
      appliedRef.current = option
    }
    instRef.current.resize()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [option, ...deps])

  return ref
}

export function StrategyCompare() {
  const [period, setPeriod] = useState<PeriodMode>('common')
  const [chartMode, setChartMode] = useState<ChartMode>('nav')
  const [groupFilter, setGroupFilter] = useState<string>('all')
  const [hidden, setHidden] = useState<Set<string>>(new Set())

  const ct = useChartTheme()

  // 曲线表可能超过单次上限 (ext-data /rows 的 limit 上限 20000)。
  // 分页拉全, 否则靠后的曲线会**整条缺失** (比截断更糟)。
  const navQuery = useQuery({
    queryKey: QK.extDataRows(NAV_TABLE, undefined, NAV_LIMIT, '策略,分类,日期,nav,drawdown,口径'),
    queryFn: async () => {
      const cols = ['策略', '分类', '日期', 'nav', 'drawdown', '口径']
      const first = await api.extDataRows(NAV_TABLE, { limit: NAV_LIMIT, columns: cols })
      const total = first.total ?? (first.rows?.length ?? 0)
      const chunks: Row[] = [...(first.rows ?? [])]
      let offset = chunks.length
      while (offset < total) {
        const page = await api.extDataRows(NAV_TABLE, {
          limit: NAV_LIMIT,
          offset,
          columns: cols,
        })
        const rows = page.rows ?? []
        if (rows.length === 0) break
        chunks.push(...rows)
        offset += rows.length
      }
      return { ...first, rows: chunks, total }
    },
  })
  const metQuery = useQuery({
    queryKey: QK.extDataRows(MET_TABLE, undefined, 200, '策略,分类,上曲线,区间起,区间止,总收益,年化,年化波动,夏普,最大回撤,观测点数,每年观测,口径'),
    queryFn: () =>
      api.extDataRows(MET_TABLE, {
        limit: 200,
        columns: ['策略', '分类', '上曲线', '区间起', '区间止', '总收益', '年化',
          '年化波动', '夏普', '最大回撤', '观测点数', '每年观测', '口径'],
      }),
  })

  const metricRows = useMemo<Row[]>(() => {
    const data = metQuery.data as unknown as { rows?: Row[] } | undefined
    return data?.rows ?? []
  }, [metQuery.data])

  /** 把长表转成每条策略一条序列 */
  const allSeries = useMemo<Series[]>(() => {
    const data = navQuery.data as unknown as { rows?: Row[] } | undefined
    const rows = data?.rows ?? []
    const byName = new Map<string, { group: string; note: string; pts: [string, number][] }>()
    for (const r of rows) {
      const name = String(r['策略'] ?? '')
      const d = String(r['日期'] ?? '')
      const v = num(r['nav'])
      if (!name || !d || !Number.isFinite(v)) continue
      let e = byName.get(name)
      if (!e) {
        e = { group: String(r['分类'] ?? ''), note: String(r['口径'] ?? ''), pts: [] }
        byName.set(name, e)
      }
      e.pts.push([d, v])
    }
    const out: Series[] = []
    for (const [name, e] of byName) {
      e.pts.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
      out.push({
        name,
        group: e.group,
        note: e.note,
        dates: e.pts.map((p) => p[0]),
        nav: e.pts.map((p) => p[1]),
      })
    }
    return out.sort((a, b) => {
      const ga = GROUP_ORDER.indexOf(a.group)
      const gb = GROUP_ORDER.indexOf(b.group)
      if (ga !== gb) return ga - gb
      return a.name.localeCompare(b.name)
    })
  }, [navQuery.data])

  const groups = useMemo(() => {
    const s = new Set(allSeries.map((x) => x.group))
    return GROUP_ORDER.filter((g) => s.has(g))
  }, [allSeries])

  const visible = useMemo(
    () =>
      allSeries.filter(
        (s) =>
          (groupFilter === 'all' || s.group === groupFilter) && !hidden.has(s.name),
      ),
    [allSeries, groupFilter, hidden],
  )

  /**
   * 共同区间: 取所有**当前显示**曲线的 max(start) ~ min(end)。
   * 窗口内重新归一化到 1.0, 这样曲线起点一致才可比。
   */
  const windowed = useMemo(() => {
    if (!visible.length) return { series: [] as Series[], start: '', end: '' }
    if (period === 'own') {
      return { series: visible, start: '', end: '' }
    }
    let start = visible[0].dates[0]
    let end = visible[0].dates[visible[0].dates.length - 1]
    for (const s of visible) {
      start = s.dates[0] > start ? s.dates[0] : start
      const last = s.dates[s.dates.length - 1]
      end = last < end ? last : end
    }
    const series = visible
      .map((s) => {
        const idx: number[] = []
        for (let i = 0; i < s.dates.length; i++) {
          if (s.dates[i] >= start && s.dates[i] <= end) idx.push(i)
        }
        if (idx.length < 2) return null
        const base = s.nav[idx[0]]
        if (!(base > 0)) return null
        return {
          ...s,
          dates: idx.map((i) => s.dates[i]),
          nav: idx.map((i) => s.nav[i] / base),
        } as Series
      })
      .filter((x): x is Series => x !== null)
    return { series, start, end }
  }, [visible, period])

  const shown = windowed.series

  /** 每条曲线在**当前窗口**内的指标 (与图表口径一致) */
  const liveMetrics = useMemo(() => {
    const m = new Map<string, Metric | null>()
    for (const s of shown) m.set(s.name, computeMetric(s.dates, s.nav))
    return m
  }, [shown])

  const option = useMemo<EChartsOption | null>(() => {
    if (!shown.length) return null
    const series: echarts.SeriesOption[] = shown.map((s) => ({
      name: s.name,
      type: 'line',
      showSymbol: false,
      smooth: false,
      lineStyle: { width: s.group === '基准' ? 1.5 : 2, type: s.group === '基准' ? 'dashed' : 'solid' },
      itemStyle: { color: GROUP_COLOR[s.group] ?? '#94a3b8' },
      data: chartMode === 'nav' ? s.nav : drawdownOf(s.nav),
    }))
    return {
      animation: false,
      backgroundColor: 'transparent',
      grid: { left: 56, right: 20, top: 40, bottom: 56 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: ct.tooltipBg,
        borderColor: ct.tooltipBorder,
        textStyle: { color: ct.tooltipText, fontSize: 12 },
        valueFormatter: (v: unknown) => {
          const n = num(v)
          return chartMode === 'nav' ? n.toFixed(3) : pct(n, 2)
        },
      },
      legend: {
        type: 'scroll',
        top: 0,
        textStyle: { color: ct.text, fontSize: 11 },
      },
      xAxis: {
        type: 'category',
        data: shown[0].dates,
        axisLine: { lineStyle: { color: ct.border } },
        axisLabel: { color: ct.text, fontSize: 11, hideOverlap: true },
      },
      yAxis: {
        type: 'value',
        scale: chartMode === 'nav',
        splitLine: { lineStyle: { color: ct.grid } },
        axisLabel: {
          color: ct.text,
          fontSize: 11,
          formatter: chartMode === 'nav' ? '{value}' : '{value}%',
        },
      },
      dataZoom: [{ type: 'inside' }, { type: 'slider', height: 18, bottom: 8 }],
      series,
    }
  }, [shown, chartMode, ct])

  const chartRef = useEChart(option, [shown.length, chartMode, period])

  const toggle = (name: string) => {
    setHidden((prev) => {
      const next = new Set(prev)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  }

  const loading = navQuery.isLoading || metQuery.isLoading
  const truncated = (navQuery.data as unknown as { total?: number } | undefined)?.total ?? 0

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={LineChart}
          title="策略对比"
          hint="所有测过的策略 · 净值曲线与指标横向比较"
        />
        <button
          type="button"
          onClick={() => {
            navQuery.refetch()
            metQuery.refetch()
          }}
          className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary hover:bg-elevated/80 hover:text-foreground"
        >
          <RefreshCw className={cn('h-3.5 w-3.5', navQuery.isFetching && 'animate-spin')} />
          刷新
        </button>
      </div>

      {/* 必须一起读的警告 */}
      <div className="rounded-btn border border-warning/40 bg-warning/5 px-3 py-2 text-xs leading-relaxed text-secondary">
        <p className="font-medium text-foreground">读这张图前必须知道三件事</p>
        <ol className="mt-1 list-decimal space-y-0.5 pl-4">
          <li>
            <span className="text-foreground">各策略区间不同</span>
            （三层框架 2022-06 起 / qlib ML 2020-01 起 / 轮动 2016 起）。
            跨区间比曲线是误导的 —— 2020-21 是牛市, 2022-24 是熊市。
            请用<span className="text-foreground">「共同区间」</span>视图。
          </li>
          <li>
            标 <span className="text-foreground">⚠ 含选择偏误</span> 的变体,
            形态白名单是从含测试期的全样本挖出的, 不能当样本外成绩。
            诚实对照是 walk-forward 变体。
          </li>
          <li>
            <span className="text-foreground">qlib ML 曲线未经本次审计</span>
            （来自早前会话的 mlruns 产物, 未验证是否含未来数据、股票池口径为何）,
            不应与三层框架等同看待。
          </li>
        </ol>
      </div>

      {/* 控件 */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex overflow-hidden rounded-btn border border-border">
          {(['common', 'own'] as PeriodMode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setPeriod(m)}
              className={cn(
                'px-3 py-1.5 text-xs',
                period === m
                  ? 'bg-elevated text-foreground'
                  : 'text-muted hover:text-foreground',
              )}
            >
              {m === 'common' ? '共同区间' : '各自区间'}
            </button>
          ))}
        </div>

        <div className="inline-flex overflow-hidden rounded-btn border border-border">
          {(['nav', 'drawdown'] as ChartMode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setChartMode(m)}
              className={cn(
                'px-3 py-1.5 text-xs',
                chartMode === m
                  ? 'bg-elevated text-foreground'
                  : 'text-muted hover:text-foreground',
              )}
            >
              {m === 'nav' ? '净值' : '回撤'}
            </button>
          ))}
        </div>

        <select
          value={groupFilter}
          onChange={(e) => setGroupFilter(e.target.value)}
          className="h-8 rounded-btn border border-border bg-elevated px-2 text-xs text-foreground"
        >
          <option value="all">全部分类</option>
          {groups.map((g) => (
            <option key={g} value={g}>
              {g}
            </option>
          ))}
        </select>

        <span className="text-xs text-muted">
          {period === 'common' && windowed.start
            ? `共同区间 ${windowed.start} ~ ${windowed.end}`
            : '各自区间 (起点归一为 1)'}
        </span>
      </div>

      {/* 曲线开关 */}
      <div className="flex flex-wrap gap-1.5">
        {allSeries
          .filter((s) => groupFilter === 'all' || s.group === groupFilter)
          .map((s) => {
            const off = hidden.has(s.name)
            return (
              <button
                key={s.name}
                type="button"
                onClick={() => toggle(s.name)}
                title={s.note || undefined}
                className={cn(
                  'rounded-btn border px-2 py-1 text-xs transition',
                  off
                    ? 'border-border/50 text-muted/50 line-through'
                    : 'border-border text-secondary hover:text-foreground',
                )}
              >
                <span
                  className="mr-1.5 inline-block h-2 w-2 rounded-full align-middle"
                  style={{ background: off ? 'transparent' : GROUP_COLOR[s.group] ?? '#94a3b8' }}
                />
                {s.name}
              </button>
            )
          })}
      </div>

      {/* 图表 */}
      <div className="rounded-btn border border-border">
        {loading ? (
          <div className="px-3 py-16 text-center text-sm text-muted">加载中…</div>
        ) : !shown.length ? (
          <div className="px-3 py-16 text-center text-sm text-muted">
            没有可显示的曲线 —— 共同区间可能为空, 试着切到「各自区间」或减少勾选
          </div>
        ) : (
          <div ref={chartRef} style={{ height: 420 }} />
        )}
      </div>

      {/* 图表内曲线指标 (与图表同一窗口) */}
      {shown.length > 0 && (
        <div className="overflow-x-auto rounded-btn border border-border">
          <table className="w-full text-sm">
            <thead className="bg-elevated/60 text-xs text-muted">
              <tr>
                <th className="px-3 py-2 text-left font-medium">图上曲线</th>
                <th className="px-3 py-2 text-left font-medium">分类</th>
                <th className="px-3 py-2 text-right font-medium">总收益</th>
                <th className="px-3 py-2 text-right font-medium">年化</th>
                <th className="px-3 py-2 text-right font-medium">夏普</th>
                <th className="px-3 py-2 text-right font-medium">最大回撤</th>
                <th className="px-3 py-2 text-left font-medium">口径</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((s) => {
                const m = liveMetrics.get(s.name)
                return (
                  <tr key={s.name} className="border-t border-border/50">
                    <td className="px-3 py-1.5 text-foreground">{s.name}</td>
                    <td className="px-3 py-1.5 text-muted">{s.group}</td>
                    <td
                      className={cn(
                        'px-3 py-1.5 text-right tabular-nums',
                        m && m.total > 0 ? 'text-bull' : m && m.total < 0 ? 'text-bear' : 'text-muted',
                      )}
                    >
                      {m ? pct(m.total, 2) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-secondary">
                      {m ? pct(m.ann, 2) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-secondary">
                      {m && Number.isFinite(m.sharpe) ? m.sharpe.toFixed(2) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-bear">
                      {m ? pct(m.mdd, 2) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-xs text-muted">{s.note || '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* 全部策略指标 (含未上曲线的) */}
      <div>
        <h3 className="mb-2 text-sm font-medium text-foreground">
          全部测过的策略 ({metricRows.length} 个, 按各自区间计算)
        </h3>
        <div className="overflow-x-auto rounded-btn border border-border">
          <table className="w-full text-sm">
            <thead className="bg-elevated/60 text-xs text-muted">
              <tr>
                <th className="px-3 py-2 text-left font-medium">策略</th>
                <th className="px-3 py-2 text-left font-medium">分类</th>
                <th className="px-3 py-2 text-left font-medium">图上</th>
                <th className="px-3 py-2 text-left font-medium">区间</th>
                <th className="px-3 py-2 text-right font-medium">总收益</th>
                <th className="px-3 py-2 text-right font-medium">年化</th>
                <th className="px-3 py-2 text-right font-medium">夏普</th>
                <th className="px-3 py-2 text-right font-medium">最大回撤</th>
                <th className="px-3 py-2 text-right font-medium">每年观测</th>
                <th className="px-3 py-2 text-left font-medium">口径</th>
              </tr>
            </thead>
            <tbody>
              {metricRows.map((r, i) => {
                const total = num(r['总收益'])
                return (
                  <tr key={`${String(r['策略'])}-${i}`} className="border-t border-border/50">
                    <td className="px-3 py-1.5 text-foreground">{String(r['策略'])}</td>
                    <td className="px-3 py-1.5 text-muted">{String(r['分类'])}</td>
                    <td className="px-3 py-1.5 text-muted">{String(r['上曲线'])}</td>
                    <td className="px-3 py-1.5 whitespace-nowrap text-xs text-muted">
                      {String(r['区间起'])} ~ {String(r['区间止'])}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-1.5 text-right tabular-nums',
                        total > 0 ? 'text-bull' : total < 0 ? 'text-bear' : 'text-muted',
                      )}
                    >
                      {pct(total, 2)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-secondary">
                      {pct(num(r['年化']), 2)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-secondary">
                      {Number.isFinite(num(r['夏普'])) ? num(r['夏普']).toFixed(2) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-bear">
                      {pct(num(r['最大回撤']), 2)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                      {Number.isFinite(num(r['每年观测'])) ? num(r['每年观测']).toFixed(0) : '—'}
                    </td>
                    <td className="px-3 py-1.5 text-xs text-muted">{String(r['口径'] ?? '')}</td>
                  </tr>
                )
              })}
              {metricRows.length === 0 && !metQuery.isLoading && (
                <tr>
                  <td colSpan={10} className="px-3 py-6 text-center text-muted">
                    暂无数据 —— 请先运行 scripts/export_strategy_compare.py
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <p className="text-xs leading-relaxed text-muted">
        上表指标按<span className="text-foreground">各策略自己的区间</span>计算, 区间不同不可直接比。
        「每年观测」低于 252 说明该曲线只在调仓点有值, 此时夏普已按真实频率年化,
        但<span className="text-foreground">最大回撤只在调仓点度量, 真实回撤更大</span>。
        生成脚本: <code>scripts/export_strategy_compare.py</code>。
        {truncated > NAV_LIMIT && (
          <span className="text-bear">
            {' '}⚠ 曲线表共 {truncated} 行, 超过单次上限 {NAV_LIMIT}, 已被截断。
          </span>
        )}
      </p>
    </div>
  )
}

export default StrategyCompare
