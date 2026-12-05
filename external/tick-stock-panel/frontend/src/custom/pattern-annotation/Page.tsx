/**
 * 板块形态标注 —— 按「选板块 → 选形态 → 看细节」三层递进查看。
 *
 * 数据源 (两张 ext-data 表):
 *   - `ext_pattern_kline`        板块 K 线 (2021-12-06 起, 710 个板块)
 *   - `ext_sector_pattern_history` 形态事件 (含构成点 points / 颈线 / 突破价)
 *
 * ## 核心设计: 图上**只画一个形态**
 *
 * 每个板块在 4 年里有 100+ 个形态事件 (中位 104, max 156), 同一突破日最多
 * 6 个形态同时突破。把它们全画在一张 K 线上 → 几十条颈线叠成一团, 无法阅读。
 * (实测截图见 docs/strategies/sector_pattern_breakout/PATTERN_ANNOTATION_PLAN.md)
 *
 * 所以流程是: 选板块 → 在事件列表里选一个形态 → 图上只画那**一个**。
 *
 * ⚠️ 为什么不用 `/api/kline/daily`:
 *    该端点依赖数据管线的"日K完整性状态", 当某天快照未定版或指数数据源故障时,
 *    会阻塞**所有**标的的 K 线查询。形态标注是纯展示功能, 不该被运维状态阻塞
 *    → 走 ext-data。
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  RefreshCw, AlertTriangle, Layers, Search, ChevronRight,
  TrendingUp, TrendingDown,
} from 'lucide-react'
import { api } from '@/lib/api'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'
import { EChartsCandlestick } from '@/components/EChartsCandlestick'
import type { OHLC, ChartMarker, ChartPriceLine } from '@/lib/chart-types'

const KLINE_ID = 'ext_pattern_kline'
const HISTORY_ID = 'ext_sector_pattern_history'

type Row = Record<string, any>

/** 构成点角色 → 颜色。底部形态用红系, 顶部形态用绿系, 中继形态用蓝系。 */
const ROLE_COLOR: Record<string, string> = {
  底1: '#e74c3c', 底2: '#e74c3c', 底3: '#e74c3c', V型底: '#e74c3c',
  中间反弹高点: '#f39c12', 反弹1: '#f39c12', 反弹2: '#f39c12', 颈线点1: '#f39c12',
  顶1: '#27ae60', 顶2: '#27ae60', 顶3: '#27ae60', 倒V顶: '#27ae60',
  中间回撤低点: '#16a085', 回撤1: '#16a085', 颈线点2: '#16a085',
  左肩: '#8e44ad', 右肩: '#8e44ad', 头: '#c0392b',
  高点: '#2980b9', 低点: '#2980b9',
}

const BULL = '#e74c3c'
const BEAR = '#27ae60'

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

/** 解析 events 表的「构成点」列 (JSON 字符串)。 */
function parsePoints(raw: unknown): { date: string; price: number; role: string }[] {
  if (!raw) return []
  try {
    const arr = typeof raw === 'string' ? JSON.parse(raw) : raw
    if (!Array.isArray(arr)) return []
    return arr
      .map((p) => ({ date: String(p.date ?? ''), price: num(p.price), role: String(p.role ?? '') }))
      .filter((p) => p.date)
  } catch {
    return []
  }
}

/** 事件列表: 按突破日分组 (同一日多个形态折叠成一行)。 */
interface DayGroup {
  date: string
  rows: Row[]
}

function groupByBreakout(rows: Row[]): DayGroup[] {
  const map = new Map<string, Row[]>()
  for (const r of rows) {
    const d = String(r['突破日'] ?? '')
    if (!d) continue
    if (!map.has(d)) map.set(d, [])
    map.get(d)!.push(r)
  }
  return Array.from(map.entries())
    .map(([date, rs]) => ({ date, rows: rs }))
    .sort((a, b) => b.date.localeCompare(a.date))
}

export function PatternAnnotation() {
  // ── ① 选板块 ──
  const [keyword, setKeyword] = useState('')
  const [sector, setSector] = useState('')
  // ── ② 选形态 ──
  // 买点(底部形态突破颈线) / 卖点(顶部形态跌破颈线) 分开选 —— 两者量相当,
  // 但混在一起时用户看不出方向差异, 所以做成一级分段控件。
  const [side, setSide] = useState<'bottom' | 'sell'>('bottom')
  const [patternFilter, setPatternFilter] = useState('')
  const [scaleFilter, setScaleFilter] = useState('')
  const [dirFilter, setDirFilter] = useState('')
  const [yearFilter, setYearFilter] = useState('')
  const [expanded, setExpanded] = useState<string>('')
  // ── ③ 看细节 ──
  const [picked, setPicked] = useState('')
  const [windowBars, setWindowBars] = useState(160)

  // 候选板块: 从事件表聚合 (按事件数排序)
  const candidatesQ = useQuery({
    queryKey: ['pattern-annotation', 'candidates'],
    queryFn: () =>
      api.extDataRows(HISTORY_ID, { limit: 20000 }) as Promise<{ rows?: Row[]; total?: number }>,
  })

  const candidates = useMemo(() => {
    const rows = candidatesQ.data?.rows ?? []
    const cnt = new Map<string, { n: number; name: string; tag: string }>()
    for (const r of rows) {
      const s = String(r['板块代码'] ?? '')
      if (!s) continue
      const cur = cnt.get(s) ?? { n: 0, name: String(r['板块名称'] ?? s), tag: String(r['分类'] ?? '') }
      cur.n += 1
      cnt.set(s, cur)
    }
    let list = Array.from(cnt.entries()).map(([symbol, v]) => ({ symbol, ...v }))
    const kw = keyword.trim()
    if (kw) {
      list = list.filter(
        (c) => c.symbol.includes(kw) || c.name.includes(kw),
      )
    }
    return list.sort((a, b) => b.n - a.n).slice(0, 80)
  }, [candidatesQ.data, keyword])

  const activeSector = sector || candidates[0]?.symbol || ''

  // 该板块的 K 线
  const klineQ = useQuery({
    queryKey: ['pattern-annotation', 'kline', activeSector],
    queryFn: () =>
      api.extDataRows(KLINE_ID, {
        limit: 20000,
        filter: `symbol:${activeSector}`,
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!activeSector,
  })

  // 该板块的形态事件
  //
  // ⚠️ 排序: ext-data 表按 (symbol, 突破日) 物理排序, 但**同一突破日内**的
  //    多个形态顺序不确定; 而且默认取第一行会落在"最早的形态"上。
  //    显式用 sort=突破日:desc 拿最新的, 避免列表看起来像空的。
  const eventsQ = useQuery({
    queryKey: ['pattern-annotation', 'events', activeSector],
    queryFn: () =>
      api.extDataRows(HISTORY_ID, {
        limit: 2000,
        filter: `板块代码:${activeSector}`,
        sort: '突破日:desc',
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!activeSector,
  })

  const allEvents = useMemo(() => eventsQ.data?.rows ?? [], [eventsQ.data])

  // 筛选后的分组
  const groups = useMemo(() => {
    const filtered = allEvents.filter((r) => {
      if (patternFilter && String(r['形态'] ?? '') !== patternFilter) return false
      if (scaleFilter && String(r['级别'] ?? '') !== scaleFilter) return false
      // side 是主筛选: 买点只显示底部形态, 卖点只显示顶部形态
      const isBottom = String(r['方向'] ?? '').startsWith('底部')
      if (side === 'bottom' && !isBottom) return false
      if (side === 'sell' && isBottom) return false
      if (dirFilter && !String(r['方向'] ?? '').startsWith(dirFilter)) return false
      if (yearFilter && !String(r['突破日'] ?? '').startsWith(yearFilter)) return false
      return true
    })
    return groupByBreakout(filtered)
    // ⚠️ side 必须在依赖里 —— 它参与过滤 (买点只显示底部形态)。
    //    漏掉会导致切买点/卖点时 groups 不重算, 界面看起来没反应。
  }, [allEvents, patternFilter, scaleFilter, dirFilter, yearFilter, side])

  // 筛选项 (从实际数据取)
  const filterOptions = useMemo(() => {
    const pats = new Set<string>()
    const scales = new Set<string>()
    const dirs = new Set<string>()
    const years = new Set<string>()
    for (const r of allEvents) {
      pats.add(String(r['形态'] ?? ''))
      scales.add(String(r['级别'] ?? ''))
      dirs.add(String(r['方向'] ?? ''))
      years.add(String(r['突破日'] ?? '').slice(0, 4))
    }
    return {
      pats: Array.from(pats).filter(Boolean).sort(),
      scales: Array.from(scales).filter(Boolean).sort(),
      dirs: Array.from(dirs).filter(Boolean).sort(),
      years: Array.from(years).filter(Boolean).sort().reverse(),
    }
  }, [allEvents])

  // 买点/卖点的数量 (用于分段控件上的计数)
  const sideCounts = useMemo(() => {
    let bottom = 0
    let sell = 0
    for (const r of allEvents) {
      if (String(r['方向'] ?? '').startsWith('底部')) bottom += 1
      else sell += 1
    }
    return { bottom, sell }
  }, [allEvents])

  // 选中的事件 (默认: 当前方向里最新的一个)
  //
  // ⚠️ 关键: 买点(底部形态) 与 卖点(顶部形态) 必须**分开选**。
  //    数据里两者都存在且量相当 (底部 40,078 / 顶部 31,675), 但默认取
  //    "最新日期的第一行" 时, 顶部形态在行情末期更密集 (2026-12-04:
  //    顶部 86 个 vs 底部 12 个), 于是默认几乎总是落在卖点上 —— 而用户
  //    的直觉是"先看买点"。所以默认按当前 side 选。
  const pickedRow = useMemo(() => {
    if (!groups.length) return null
    if (picked) {
      const hit = allEvents.find((r) => eventKey(r) === picked)
      if (hit) return hit
    }
    // groups 已按日期倒序; 在当前方向里找第一个
    for (const g of groups) {
      for (const r of g.rows) {
        if (side === 'bottom' && String(r['方向'] ?? '').startsWith('底部')) return r
        if (side === 'sell' && !String(r['方向'] ?? '').startsWith('底部')) return r
      }
    }
    return groups[0].rows[0]
  }, [groups, picked, allEvents, side])

  // ── K 线 + 单一形态的标注 ──
  const ohlc = useMemo<OHLC[]>(() => {
    const rows = klineQ.data?.rows ?? []
    return rows
      .map((r) => ({
        date: String(r['date'] ?? ''),
        open: num(r['open']),
        high: num(r['high']),
        low: num(r['low']),
        close: num(r['close']),
        volume: num(r['volume']),
      }))
      .filter((d) => d.date)
      .sort((a, b) => a.date.localeCompare(b.date))
  }, [klineQ.data])

  /** 单个形态的标注: 1 条颈线 + N 个构成点 + 1 个突破点。 */
  const { markers, priceLines, visibleOHLC } = useMemo(() => {
    const mk: ChartMarker[] = []
    const pl: ChartPriceLine[] = []
    if (!pickedRow) return { markers: mk, priceLines: pl, visibleOHLC: ohlc }

    const isBottom = String(pickedRow['方向'] ?? '').startsWith('底部')
    const color = isBottom ? BULL : BEAR
    const bdate = String(pickedRow['突破日'] ?? '')
    const fdate = String(pickedRow['形成日'] ?? '')

    // ── 构成点 (只画这一个形态的) ──
    for (const p of parsePoints(pickedRow['构成点'])) {
      mk.push({
        date: p.date,
        kind: 'neutral',
        label: p.role,
        color: ROLE_COLOR[p.role] ?? '#7f8c8d',
        above: true,   // 构成点画在 K 线上方, 不与买/卖点箭头抢位置
      })
    }

    // ── 突破点 (买点/卖点) ──
    // ⚠️ 标签文案必须**一眼可辨**: 「买点」/「卖点」用箭头+文字双通道表达。
    //   - 买点: 向上箭头 (above=true → 图上锚在 K 线下沿, 箭头朝上)
    //   - 卖点: 向下箭头 (above=false → 锚在上沿, 箭头朝下)
    if (bdate) {
      const price = num(pickedRow['突破价'])
      mk.push({
        date: bdate,
        kind: isBottom ? 'buy' : 'sell',
        label: isBottom ? `▲ 买点 ${price.toFixed(1)}` : `▼ 卖点 ${price.toFixed(1)}`,
        color,
        above: isBottom,
      })
    }

    // ── 颈线 (只画这一条) ──
    const neck = num(pickedRow['颈线'])
    const slope = num(pickedRow['颈线斜率'])
    if (neck > 0) {
      if (Math.abs(slope) > 1e-6) {
        // 斜颈线 (中继形态): 从形态末端到突破日画一段
        const idx = ohlc.findIndex((d) => d.date === bdate)
        const startIdx = Math.max(0, idx - 40)
        pl.push({
          value: neck,
          label: `颈线 ${pickedRow['形态'] ?? ''}`,
          color,
          start: ohlc[startIdx]?.date,
          end: bdate,
        })
      } else {
        pl.push({ value: neck, label: `颈线 ${pickedRow['形态'] ?? ''}`, color })
      }
    }

    // ── 量度目标 (颈线 + 形态高度) ──
    const target = num(pickedRow['量度目标'])
    if (target > 0) {
      pl.push({ value: target, label: '量度目标', color: '#7f8c8d' })
    }

    // ── 时间窗: 必须覆盖**所有构成点** ──
    // ⚠️ 形成日 (formed_date) 是**扫描日** —— 形态被检测到的那天, 不是
    //    "最后一个构成点"。实测它比最后一个构成点晚 3~99 天 (中位 20 天),
    //    因为枢轴点要右侧若干根才确认。
    //    所以不能用 [形成日, 突破日] 定窗口 —— 顶部形态的构成点散布在更早,
    //    会被裁掉 (实测 300/300 个顶部形态的构成点超出该区间)。
    //    正确做法: 窗口 = [最早构成点, 突破日] 再两侧留白。
    let vis = ohlc
    const pointDates = parsePoints(pickedRow['构成点']).map((p) => p.date)
    const allDates = [...pointDates, fdate, bdate].filter(Boolean)
    if (allDates.length) {
      const lo = allDates.reduce((a, b) => (a < b ? a : b))
      const hi = allDates.reduce((a, b) => (a > b ? a : b))
      const i0 = ohlc.findIndex((d) => d.date >= lo)
      const i1 = ohlc.findIndex((d) => d.date >= hi)
      if (i0 >= 0 && i1 >= 0) {
        const pad = Math.floor(windowBars / 2)
        const st = Math.max(0, i0 - pad)
        const e = Math.min(ohlc.length, i1 + pad + 1)
        vis = ohlc.slice(st, e)
      }
    }
    return { markers: mk, priceLines: pl, visibleOHLC: vis }
  }, [pickedRow, ohlc, windowBars])

  const detail = pickedRow

  return (
    <div className="flex flex-col gap-3 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={Layers}
          title="板块形态标注"
          hint="选板块 → 选形态 → 看买点/卖点"
        />
        <button
          type="button"
          onClick={() => {
            candidatesQ.refetch()
            klineQ.refetch()
            eventsQ.refetch()
          }}
          className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary hover:bg-elevated/80 hover:text-foreground"
        >
          <RefreshCw
            className={cn(
              'h-3.5 w-3.5',
              (candidatesQ.isFetching || klineQ.isFetching || eventsQ.isFetching) && 'animate-spin',
            )}
          />
          刷新
        </button>
      </div>

      {/* ── ① 选板块 ── */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
          <input
            value={keyword}
            onChange={(e) => setKeyword(e.target.value)}
            placeholder="搜索板块名称/代码"
            className="h-8 w-48 rounded-btn bg-elevated pl-7 pr-2 text-xs text-foreground placeholder:text-muted"
          />
        </div>
        <select
          value={activeSector}
          onChange={(e) => {
            setSector(e.target.value)
            setPicked('')
            setExpanded('')
          }}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          {candidates.map((c) => (
            <option key={c.symbol} value={c.symbol}>
              {c.name} ({c.symbol}) · {c.n} 个形态
            </option>
          ))}
        </select>
        <span className="text-xs text-muted">
          共 {candidatesQ.data?.total ?? 0} 个事件 · {candidates.length} 个板块可选
        </span>
      </div>

      {/* ── 买/卖 分段控件 (一级筛选) ── */}
      <div className="inline-flex overflow-hidden rounded-btn border border-border self-start">
        <button
          type="button"
          onClick={() => {
            setSide('bottom')
            setPicked('')
          }}
          className={cn(
            'inline-flex h-8 items-center gap-1.5 px-4 text-xs',
            side === 'bottom' ? 'bg-elevated text-bull' : 'text-muted hover:text-foreground',
          )}
        >
          <TrendingUp className="h-3.5 w-3.5" />
          买点 (底部形态突破颈线)
          <span className="tabular-nums">{sideCounts.bottom}</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setSide('sell')
            setPicked('')
          }}
          className={cn(
            'inline-flex h-8 items-center gap-1.5 border-l border-border px-4 text-xs',
            side === 'sell' ? 'bg-elevated text-bear' : 'text-muted hover:text-foreground',
          )}
        >
          <TrendingDown className="h-3.5 w-3.5" />
          卖点 (顶部形态跌破颈线)
          <span className="tabular-nums">{sideCounts.sell}</span>
        </button>
      </div>

      <div className="grid gap-3 lg:grid-cols-[300px_1fr]">
        {/* ── ② 选形态 (事件列表) ── */}
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap gap-1.5">
            <select
              value={patternFilter}
              onChange={(e) => setPatternFilter(e.target.value)}
              className="h-7 rounded-btn bg-elevated px-1.5 text-xs text-secondary"
            >
              <option value="">全部形态</option>
              {filterOptions.pats.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
            <select
              value={dirFilter}
              onChange={(e) => setDirFilter(e.target.value)}
              className="h-7 rounded-btn bg-elevated px-1.5 text-xs text-secondary"
            >
              <option value="">全部方向</option>
              {filterOptions.dirs.map((d) => (
                <option key={d} value={d}>
                  {d.startsWith('底部') ? '底部(买点)' : '顶部(卖点)'}
                </option>
              ))}
            </select>
            <select
              value={scaleFilter}
              onChange={(e) => setScaleFilter(e.target.value)}
              className="h-7 rounded-btn bg-elevated px-1.5 text-xs text-secondary"
            >
              <option value="">全部级别</option>
              {filterOptions.scales.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
            <select
              value={yearFilter}
              onChange={(e) => setYearFilter(e.target.value)}
              className="h-7 rounded-btn bg-elevated px-1.5 text-xs text-secondary"
            >
              <option value="">全部年份</option>
              {filterOptions.years.map((y) => (
                <option key={y} value={y}>{y}</option>
              ))}
            </select>
          </div>

          <div className="max-h-[640px] overflow-y-auto rounded-md border border-border">
            {groups.map((g) => {
              const isOpen = expanded === g.date
              const first = g.rows[0]
              const isBottom = String(first['方向'] ?? '').startsWith('底部')
              return (
                <div key={g.date} className="border-b border-border/60 last:border-0">
                  <button
                    type="button"
                    onClick={() => setExpanded(isOpen ? '' : g.date)}
                    className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left hover:bg-elevated/60"
                  >
                    <ChevronRight
                      className={cn('h-3 w-3 shrink-0 text-muted transition-transform', isOpen && 'rotate-90')}
                    />
                    <span className="tabular-nums text-xs text-muted">{g.date}</span>
                    <span
                      className={cn(
                        'rounded px-1 py-0.5 text-[10px]',
                        isBottom ? 'bg-bull/15 text-bull' : 'bg-bear/15 text-bear',
                      )}
                    >
                      {g.rows.length} 个形态
                    </span>
                    <span className="ml-auto truncate text-xs text-muted">
                      {g.rows.map((r) => String(r['形态'])).join('·')}
                    </span>
                  </button>
                  {isOpen && (
                    <div className="pb-1">
                      {g.rows.map((r) => {
                        const key = eventKey(r)
                        const isSel = key === (picked ? picked : detail ? eventKey(detail) : '')
                        const rIsBottom = String(r['方向'] ?? '').startsWith('底部')
                        return (
                          <button
                            key={key}
                            type="button"
                            onClick={() => setPicked(key)}
                            className={cn(
                              'flex w-full items-center gap-2 px-4 py-1.5 text-left text-xs',
                              isSel ? 'bg-elevated text-foreground' : 'text-secondary hover:bg-elevated/40',
                            )}
                          >
                            <span className={cn('w-16 shrink-0', rIsBottom ? 'text-bull' : 'text-bear')}>
                              {String(r['形态'])}
                            </span>
                            <span className="w-11 shrink-0 text-muted">{String(r['级别'])}</span>
                            <span className="tabular-nums text-muted">
                              颈线 {num(r['颈线']).toFixed(1)}
                            </span>
                            <span className="tabular-nums text-muted">
                              分 {num(r['形态分数']).toFixed(2)}
                            </span>
                            <span className="ml-auto tabular-nums">
                              <span
                                className={cn(
                                  num(r['前瞻10日收益%']) >= 0 ? 'text-bull' : 'text-bear',
                                )}
                              >
                                {num(r['前瞻10日收益%']) >= 0 ? '+' : ''}
                                {num(r['前瞻10日收益%']).toFixed(1)}%
                              </span>
                            </span>
                          </button>
                        )
                      })}
                    </div>
                  )}
                </div>
              )
            })}
            {groups.length === 0 && (
              <div className="px-3 py-8 text-center text-xs text-muted">
                {eventsQ.isLoading ? '加载中…' : '该板块暂无形态事件'}
              </div>
            )}
          </div>
        </div>

        {/* ── ③ 单形态详情 ── */}
        <div className="flex flex-col gap-2">
          {detail ? (
            <>
              <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-elevated/40 px-3 py-2">
                <span className="text-sm font-medium">
                  {String(detail['板块名称'] ?? '')}
                </span>
                <span className="text-xs text-muted">{String(detail['板块代码'] ?? '')}</span>
                <span
                  className={cn(
                    'rounded px-1.5 py-0.5 text-xs',
                    String(detail['方向'] ?? '').startsWith('底部')
                      ? 'bg-bull/15 text-bull'
                      : 'bg-bear/15 text-bear',
                  )}
                >
                  {String(detail['形态'])} · {String(detail['级别'])}
                </span>
                <span className="text-xs text-muted">
                  {String(detail['方向'] ?? '').startsWith('底部') ? '买点' : '卖点（回避/做空）'}
                </span>
                <label className="ml-auto inline-flex items-center gap-1.5 text-xs text-muted">
                  <span>时间窗</span>
                  <input
                    type="range"
                    min={60}
                    max={400}
                    step={20}
                    value={windowBars}
                    onChange={(e) => setWindowBars(Number(e.target.value))}
                    className="w-24 accent-accent"
                  />
                  <span className="tabular-nums">{windowBars}</span>
                </label>
              </div>

              <div className="rounded-md border border-border bg-elevated/30 p-1.5">
                {visibleOHLC.length ? (
                  <EChartsCandlestick
                    data={visibleOHLC}
                    assetType="index"
                    markers={markers}
                    priceLines={priceLines}
                    height={460}
                    showMA={false}
                    showInfoBar={false}
                    visibleBars={visibleOHLC.length}
                    symbol={activeSector}
                  />
                ) : (
                  <div className="py-16 text-center text-sm text-muted">
                    {klineQ.isLoading ? '加载 K 线…' : '该板块暂无 K 线数据'}
                  </div>
                )}
              </div>

              {/* 详情字段 */}
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 rounded-md border border-border px-3 py-2 text-xs sm:grid-cols-3">
                <Field label="形成日" value={String(detail['形成日'] ?? '—')} />
                <Field label="突破日" value={String(detail['突破日'] ?? '—')} />
                <Field label="颈线" value={num(detail['颈线']).toFixed(2)} />
                <Field label="突破价" value={num(detail['突破价']).toFixed(2)} />
                <Field label="形态高度占比" value={`${(num(detail['形态高度占比']) * 100).toFixed(2)}%`} />
                <Field label="量度目标" value={num(detail['量度目标']).toFixed(2)} />
                <Field label="量比" value={num(detail['量比']).toFixed(2)} />
                <Field label="放量确认" value={detail['放量确认'] === true ? '是' : '否'} />
                <Field label="形态分数" value={num(detail['形态分数']).toFixed(3)} />
                <Field label="构成点" value={parsePoints(detail['构成点']).map((p) => p.role).join(' → ') || '—'} />
                <Field label="前瞻5日" value={`${num(detail['前瞻5日收益%']).toFixed(2)}%`} />
                <Field label="前瞻10日" value={`${num(detail['前瞻10日收益%']).toFixed(2)}%`} />
                <Field label="前瞻20日" value={`${num(detail['前瞻20日收益%']).toFixed(2)}%`} />
                <Field label="前瞻40日" value={`${num(detail['前瞻40日收益%']).toFixed(2)}%`} />
              </div>

              {/* 该形态类别的历史表现 (一行摘要) */}
              <div className="rounded-md border border-border bg-elevated/30 px-3 py-2 text-xs text-muted">
                <span className="font-medium text-secondary">该形态类别的历史表现: </span>
                <HistSummary pattern={String(detail['形态'] ?? '')} scale={String(detail['级别'] ?? '')} />
              </div>
            </>
          ) : (
            <div className="rounded-md border border-border px-3 py-16 text-center text-sm text-muted">
              请在左侧选择一个形态
            </div>
          )}
        </div>
      </div>

      <div className="flex items-start gap-2 rounded-md border border-border bg-elevated/40 px-3 py-2 text-xs text-muted">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn" />
        <span>
          图上**只画一个形态** —— 每个板块 4 年里有 100+ 个形态事件, 全画出来会叠成一团
          (见 docs/strategies/sector_pattern_breakout/PATTERN_ANNOTATION_PLAN.md)。
          K 线来自 <span className="text-foreground">ext_pattern_kline</span>, 不走
          <span className="text-foreground">/api/kline/daily</span> —— 后者依赖数据管线的
          完整性状态, 指数源故障时会连带阻塞全部标的。
          构成点在<span className="text-foreground">突破日之前</span>即可确定, 不含未来信息;
          前瞻收益是未来数据, 仅供复盘。
        </span>
      </div>
    </div>
  )
}

function eventKey(r: Row): string {
  return `${r['板块代码']}|${r['突破日']}|${r['形态']}|${r['级别']}`
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-2 border-b border-border/40 py-0.5 last:border-0">
      <span className="text-muted">{label}</span>
      <span className="tabular-nums text-secondary">{value}</span>
    </div>
  )
}

/** 该 (形态, 级别) 的历史表现摘要 (从统计表读)。 */
function HistSummary({ pattern, scale }: { pattern: string; scale: string }) {
  const q = useQuery({
    queryKey: ['pattern-annotation', 'stats'],
    queryFn: () =>
      api.extDataRows('ext_sector_pattern_stats', { limit: 100 }) as Promise<{ rows?: Row[] }>,
  })
  const hit = useMemo(() => {
    const rows = q.data?.rows ?? []
    return rows.find((r) => String(r['形态'] ?? '') === pattern && String(r['级别'] ?? '') === scale)
  }, [q.data, pattern, scale])
  if (!hit) return <span>—</span>
  return (
    <span className="tabular-nums">
      {num(hit['事件数'])} 个事件 · 10日胜率 {num(hit['10日胜率%']).toFixed(1)}% · 平均{' '}
      <span className={num(hit['10日平均收益%']) >= 0 ? 'text-bull' : 'text-bear'}>
        {num(hit['10日平均收益%']) >= 0 ? '+' : ''}
        {num(hit['10日平均收益%']).toFixed(3)}%
      </span>{' '}
      · t={num(hit['10日t值']).toFixed(2)} · 逐年 {String(hit['10日逐年为正'] ?? '—')} 为正
    </span>
  )
}

export default PatternAnnotation
