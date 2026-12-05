/**
 * 板块形态标注 v2 —— 全量形态标注, 用于评估标注准确性与查看做多突破机会。
 *
 * 数据源 (两张 ext-data 表):
 *   - `ext_pattern_kline`        板块 K 线 (2021-12-06 起, 710 个板块)
 *   - `ext_sector_pattern_history` 形态事件 (含构成点「构成点」/ 颈线 / 斜率)
 *
 * ## v2 的核心变化 (见 docs/strategies/sector_pattern_breakout/PATTERN_ANNOTATION_PLAN.md)
 *
 * 1. **全量形态标注** —— 图上画该板块**历史上所有**形态的构成点与颈线,
 *    而不是只画一个 (v1)。目的是**评估形态标注准不准**, 需要看到全部。
 * 2. **默认不标买卖点** —— 买卖点标记会干扰"标注准确性"的判断, 降级为可选开关。
 * 3. **K 线不设上限** —— 全量历史一次加载, 缩放/平移自己控制。
 * 4. **触控板手势** —— 双指上下滑=缩放, 双指左右滑=前后翻历史 (在图表组件里实现)。
 *
 * ## 降噪措施 (全量标注很容易变回"太花")
 *
 * - 颈线用细虚线 + 低透明度
 * - 构成点按**形态族**着色, 同族同色
 * - 形态名只在放大后显示 (点多时隐藏, 只留点)
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  RefreshCw, AlertTriangle, Layers, Search, TrendingUp, TrendingDown,
} from 'lucide-react'
import { api } from '@/lib/api'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'
import { EChartsCandlestick } from '@/components/EChartsCandlestick'
import type { OHLC, ChartMarker, ChartPriceLine } from '@/lib/chart-types'

const KLINE_ID = 'ext_pattern_kline'
const HISTORY_ID = 'ext_sector_pattern_history'

type Row = Record<string, any>

/**
 * 形态族 → 颜色。同一族用同色, 全量标注时才不会花。
 * 族: 双底/双顶、双重(头肩)、三尊、杯柄、圆弧、V形、三角形、楔形
 */
const FAMILY_COLOR: Record<string, string> = {
  double_bottom: '#e74c3c', double_top: '#27ae60',
  triple_bottom: '#e67e22', triple_top: '#16a085',
  head_shoulder_bottom: '#c0392b', inverse_head_shoulders: '#229954',
  cup_handle: '#d35400', rounding_bottom: '#e58e26', rounding_top: '#1abc9c',
  latent_bottom: '#f39c12',
  v_reversal: '#e74c3c', inverted_v_reversal: '#27ae60',
  ascending_triangle: '#e74c3c', descending_triangle: '#27ae60',
  rising_wedge: '#e74c3c', falling_wedge: '#27ae60',
}

const PATTERN_CN: Record<string, string> = {
  double_bottom: '双底', double_top: '双顶',
  triple_bottom: '三尊底', triple_top: '三重顶',
  head_shoulder_bottom: '头肩底', inverse_head_shoulders: '倒头肩',
  cup_handle: '杯状带柄', rounding_bottom: '圆弧底', rounding_top: '圆弧顶',
  latent_bottom: '潜伏底', v_reversal: 'V形反转', inverted_v_reversal: '倒V形反转',
  ascending_triangle: '上升三角形', descending_triangle: '下降三角形',
  rising_wedge: '上升楔形', falling_wedge: '下降楔形',
}

const BULL = '#e74c3c'
const BEAR = '#27ae60'

// ── 聚焦窗口参数 ──
// 基准窗口 80 根 (约 4 个月): 能看清构成点的相对位置, 又不至于太挤。
// 但**形态必须完整落在窗口内** —— 中继形态 (三角形/楔形) 构成点跨度可达
// 190 根, 固定 80 根装不下。所以窗口 = max(基准, 形态跨度 + 两侧留白)。
const BASE_WINDOW = 80
const WINDOW_PAD = 12

/** 构成点角色 → 颜色 (细节区分: 头/肩 vs 普通高低点) */
const ROLE_COLOR: Record<string, string> = {
  底1: '#e74c3c', 底2: '#e74c3c', 底3: '#e74c3c', V型底: '#e74c3c',
  中间反弹高点: '#f39c12', 反弹1: '#f39c12', 反弹2: '#f39c12', 颈线点1: '#f39c12',
  顶1: '#27ae60', 顶2: '#27ae60', 顶3: '#27ae60', 倒V顶: '#27ae60',
  中间回撤低点: '#16a085', 回撤1: '#16a085', 颈线点2: '#16a085',
  左肩: '#8e44ad', 右肩: '#8e44ad', 头: '#c0392b',
  高点: '#2980b9', 低点: '#2980b9',
  下跌起点: '#7f8c8d', 反弹末端: '#7f8c8d',
}

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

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

export function PatternAnnotation() {
  // ── 选板块 ──
  const [keyword, setKeyword] = useState('')
  const [sector, setSector] = useState('')
  // ── 显示控制 ──
  const [showAnnotations, setShowAnnotations] = useState(true)
  const [showTradePoints, setShowTradePoints] = useState(false)   // 默认关 (R2)
  const [patternFilter, setPatternFilter] = useState('')
  const [yearFilter, setYearFilter] = useState('')
  const [dirFilter, setDirFilter] = useState('')
  // 初始视图 = **全景** (全部 K 线)。不再截断到固定根数 ——
  // 用户要先看这个板块历史上所有形态怎么分布。
  const [visibleBars, setVisibleBars] = useState<number | 'all'>('all')
  // ── 详情 + 图上定位 ──
  const [picked, setPicked] = useState('')
  // 传给图表的定位请求 (点形态 → 图跳过去)
  const [focusRange, setFocusRange] = useState<{ startDate: string; endDate: string } | null>(null)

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
    if (kw) list = list.filter((c) => c.symbol.includes(kw) || c.name.includes(kw))
    return list.sort((a, b) => b.n - a.n).slice(0, 100)
  }, [candidatesQ.data, keyword])

  const activeSector = sector || candidates[0]?.symbol || ''

  // ── 全量 K 线 (R3: 不设上限) ──
  const klineQ = useQuery({
    queryKey: ['pattern-annotation', 'kline', activeSector],
    queryFn: () =>
      api.extDataRows(KLINE_ID, {
        limit: 20000,
        filter: `symbol:${activeSector}`,
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!activeSector,
  })

  // ── 全量形态事件 ──
  const eventsQ = useQuery({
    queryKey: ['pattern-annotation', 'events', activeSector],
    queryFn: () =>
      api.extDataRows(HISTORY_ID, {
        limit: 2000,
        filter: `板块代码:${activeSector}`,
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!activeSector,
  })

  const allEvents = useMemo(() => eventsQ.data?.rows ?? [], [eventsQ.data])

  const filtered = useMemo(() => {
    return allEvents.filter((r) => {
      if (patternFilter && String(r['形态'] ?? '') !== patternFilter) return false
      if (dirFilter && !String(r['方向'] ?? '').startsWith(dirFilter)) return false
      if (yearFilter && !String(r['突破日'] ?? '').startsWith(yearFilter)) return false
      return true
    })
  }, [allEvents, patternFilter, dirFilter, yearFilter])

  const filterOptions = useMemo(() => {
    const pats = new Set<string>()
    const dirs = new Set<string>()
    const years = new Set<string>()
    for (const r of allEvents) {
      pats.add(String(r['形态'] ?? ''))
      dirs.add(String(r['方向'] ?? ''))
      years.add(String(r['突破日'] ?? '').slice(0, 4))
    }
    return {
      pats: Array.from(pats).filter(Boolean).sort(),
      dirs: Array.from(dirs).filter(Boolean).sort(),
      years: Array.from(years).filter(Boolean).sort().reverse(),
    }
  }, [allEvents])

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

  /**
   * 全量形态标注 (R1)。
   * - 构成点: 该板块**所有**形态的构成点, 按形态族着色
   * - 颈线: 所有形态的颈线, 细虚线 + 低透明度 (降噪)
   * - 买点/卖点: 默认关 (R2), 开启时才画箭头
   */
  // 选中的形态 (详情) —— 必须定义在 markers 之前, 因为标注高亮要用它
  const pickedRow = useMemo(() => {
    if (!picked) return null
    return allEvents.find((r) => eventKey(r) === picked) ?? null
  }, [picked, allEvents])

  const { markers, priceLines } = useMemo(() => {
    const mk: ChartMarker[] = []
    const pl: ChartPriceLine[] = []
    const dateSet = new Set(ohlc.map((d) => d.date))

    const pickedKey = picked ? pickedRow ? eventKey(pickedRow) : '' : ''

    if (showAnnotations) {
      for (const r of filtered) {
        const pattern = String(r['形态'] ?? '')
        const famColor = FAMILY_COLOR[pattern] ?? '#7f8c8d'
        const label = PATTERN_CN[pattern] ?? pattern
        // 标签**只跟"选中"走**, 不跟缩放级别走:
        //   - 选中的形态: 构成点带「角色 + 价格」, 颈线带「形态名 + 价格」
        //   - 其他形态: 只画点/线, **无标签** (否则 100+ 个名字会叠成一团)
        const isPicked = pickedKey !== '' && eventKey(r) === pickedKey

        for (const p of parsePoints(r['构成点'])) {
          if (!dateSet.has(p.date)) continue
          mk.push({
            date: p.date,
            kind: 'neutral',
            // 未选中 → label 为空 → 图表不画标签
            label: isPicked ? `▶ ${p.role} ${p.price.toFixed(1)}` : '',
            color: isPicked ? '#f1c40f' : (ROLE_COLOR[p.role] ?? famColor),
            above: true,
            keepLabel: isPicked,
          })
        }

        // 颈线: 细虚线 + 低透明度 (降噪 —— 全量标注很容易变回"太花")
        const neck = num(r['颈线'])
        const slope = num(r['颈线斜率'])
        if (neck > 0) {
          const bdate = String(r['突破日'] ?? '')
          const lineColor = isPicked ? '#f1c40f' : famColor
          // 未选中 → 颈线无标签 (只剩一条细线)
          const lineLabel = isPicked ? `▶ ${label} 颈线 ${neck.toFixed(1)}` : ''
          if (Math.abs(slope) > 1e-6) {
            const idx = ohlc.findIndex((d) => d.date === bdate)
            const startIdx = Math.max(0, idx - 60)
            pl.push({
              value: neck,
              label: lineLabel,
              color: lineColor,
              start: ohlc[startIdx]?.date,
              end: bdate,
            })
          } else {
            pl.push({ value: neck, label: lineLabel, color: lineColor })
          }
        }
      }
    }

    // 买卖点 (可选, 默认关)
    if (showTradePoints) {
      for (const r of filtered) {
        const isBottom = String(r['方向'] ?? '').startsWith('底部')
        const bdate = String(r['突破日'] ?? '')
        if (!bdate || !dateSet.has(bdate)) continue
        mk.push({
          date: bdate,
          kind: isBottom ? 'buy' : 'sell',
          label: isBottom
            ? `▲ 买点 ${num(r['突破价']).toFixed(1)}`
            : `▼ 卖点 ${num(r['突破价']).toFixed(1)}`,
          color: isBottom ? BULL : BEAR,
          above: isBottom,
        })
      }
    }

    return { markers: mk, priceLines: pl }
  }, [filtered, ohlc, showAnnotations, showTradePoints, picked, pickedRow])

  /**
   * 点某个形态 → 图上定位过去。
   * 区间 = [最早构成点, 突破日] —— 构成点才是形态的几何主体, 只定位到突破日
   * 会看不到形态长什么样。
   */
  const locateTo = useCallback((r: Row | null) => {
    if (!r) {
      setFocusRange(null)
      return
    }
    const pts = parsePoints(r['构成点']).map((p) => p.date)
    const bdate = String(r['突破日'] ?? '')
    const fdate = String(r['形成日'] ?? '')
    const all = [...pts, bdate, fdate].filter(Boolean)
    if (!all.length) return
    const lo = all.reduce((a, b) => (a < b ? a : b))
    const hi = all.reduce((a, b) => (a > b ? a : b))

    // 形态必须完整在窗口内: 窗口 = max(基准, 形态跨度 + 两侧留白)
    const d = ohlc
    if (!d.length) return
    const i0 = d.findIndex((x) => x.date >= lo)
    let i1 = -1
    for (let i = d.length - 1; i >= 0; i--) {
      if (d[i].date <= hi) { i1 = i; break }
    }
    if (i0 < 0) return
    if (i1 < 0 || i1 < i0) i1 = i0
    const span = i1 - i0 + 1
    const need = Math.max(BASE_WINDOW, span + 2 * WINDOW_PAD)
    // 以形态中心对齐, 再夹到数据边界内
    const center = (i0 + i1) / 2
    let st = Math.round(center - need / 2)
    let en = st + need - 1
    if (st < 0) { en -= st; st = 0 }
    if (en > d.length - 1) { st -= en - (d.length - 1); en = d.length - 1 }
    st = Math.max(0, st)
    setFocusRange({ startDate: d[st].date, endDate: d[en].date })
  }, [ohlc])

  // 选中变化时自动定位 (放在 pickedRow 之后)
  useEffect(() => {
    locateTo(pickedRow)
  }, [pickedRow, locateTo])

  const stats = useMemo(() => {
    const bottom = filtered.filter((r) => String(r['方向'] ?? '').startsWith('底部')).length
    return { bottom, sell: filtered.length - bottom }
  }, [filtered])

  return (
    <div className="flex flex-col gap-3 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={Layers}
          title="板块形态标注"
          hint="全量形态标注 · 用于评估标注准确性"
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

      {/* ── 选板块 + 显示控制 ── */}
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
          }}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          {candidates.map((c) => (
            <option key={c.symbol} value={c.symbol}>
              {c.name} ({c.symbol}) · {c.n} 个形态
            </option>
          ))}
        </select>

        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={showAnnotations}
            onChange={(e) => setShowAnnotations(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          显示形态标注
        </label>
        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={showTradePoints}
            onChange={(e) => setShowTradePoints(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          显示买卖点
        </label>

        <select
          value={patternFilter}
          onChange={(e) => setPatternFilter(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          <option value="">全部形态</option>
          {filterOptions.pats.map((p) => (
            <option key={p} value={p}>{PATTERN_CN[p] ?? p}</option>
          ))}
        </select>
        <select
          value={dirFilter}
          onChange={(e) => setDirFilter(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          <option value="">全部方向</option>
          {filterOptions.dirs.map((d) => (
            <option key={d} value={d}>
              {d.startsWith('底部') ? '底部(做多候选)' : '顶部(回避)'}
            </option>
          ))}
        </select>
        <select
          value={yearFilter}
          onChange={(e) => setYearFilter(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          <option value="">全部年份</option>
          {filterOptions.years.map((y) => (
            <option key={y} value={y}>{y}</option>
          ))}
        </select>

        <button
          type="button"
          onClick={() => {
            setPicked('')
            setFocusRange(null)
            setVisibleBars('all')
          }}
          className={cn(
            'h-8 rounded-btn px-2.5 text-xs',
            picked ? 'bg-elevated text-secondary hover:text-foreground' : 'bg-elevated/40 text-muted',
          )}
          title="回到全景: 显示该板块全部 K 线"
        >
          返回全景
        </button>

        <span className="text-xs text-muted">
          {filtered.length} 个形态 · 底部 {stats.bottom} / 顶部 {stats.sell} · K线 {ohlc.length} 根
        </span>
      </div>

      {/* ── 主图 ── */}
      <div className="rounded-md border border-border bg-elevated/30 p-1.5">
        {ohlc.length ? (
          <EChartsCandlestick
            data={ohlc}
            assetType="index"
            markers={markers}
            priceLines={priceLines}
            height={560}
            showMA={false}
            showInfoBar={false}
            visibleBars={visibleBars}
            symbol={activeSector}
            focusRange={focusRange}
          />
        ) : (
          <div className="py-16 text-center text-sm text-muted">
            {klineQ.isLoading ? '加载 K 线…' : '该板块暂无 K 线数据'}
          </div>
        )}
      </div>

      {/* 图例 + 手势说明 */}
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <span className="font-medium text-secondary">图例:</span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#e74c3c]" />底部形态构成点
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#27ae60]" />顶部形态构成点
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0.5 w-5 bg-[#e74c3c] opacity-40" />底部形态颈线
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0.5 w-5 bg-[#27ae60] opacity-40" />顶部形态颈线
        </span>
        <span className="ml-2 inline-flex items-center gap-1">
          <TrendingUp className="h-3 w-3" />触控板双指上下滑=缩放
        </span>
        <span className="inline-flex items-center gap-1">
          <TrendingDown className="h-3 w-3" />左右滑=翻历史
        </span>
      </div>

      {/* ── 形态列表 (点选看详情) ── */}
      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-elevated/60 text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left font-medium">突破日</th>
              <th className="px-3 py-2 text-left font-medium">形态</th>
              <th className="px-3 py-2 text-left font-medium">级别</th>
              <th className="px-3 py-2 text-left font-medium">方向</th>
              <th className="px-3 py-2 text-right font-medium">颈线</th>
              <th className="px-3 py-2 text-right font-medium">突破价</th>
              <th className="px-3 py-2 text-right font-medium">形态分数</th>
              <th className="px-3 py-2 text-left font-medium">构成点</th>
              <th className="px-3 py-2 text-right font-medium">前瞻10日</th>
            </tr>
          </thead>
          <tbody>
            {[...filtered]
              .sort((a, b) => String(b['突破日'] ?? '').localeCompare(String(a['突破日'] ?? '')))
              .slice(0, 200)
              .map((r) => {
                const key = eventKey(r)
                const isBottom = String(r['方向'] ?? '').startsWith('底部')
                return (
                  <tr
                    key={key}
                    onClick={() => {
                      setPicked(key)
                      locateTo(r)
                    }}
                    className={cn(
                      'cursor-pointer border-t border-border/50',
                      picked === key ? 'bg-elevated' : 'hover:bg-elevated/40',
                    )}
                  >
                    <td className="px-3 py-1.5 tabular-nums text-muted">
                      {String(r['突破日'])}
                    </td>
                    <td className="px-3 py-1.5">
                      <span style={{ color: FAMILY_COLOR[String(r['形态'] ?? '')] ?? undefined }}>
                        {PATTERN_CN[String(r['形态'] ?? '')] ?? String(r['形态'])}
                      </span>
                    </td>
                    <td className="px-3 py-1.5 text-muted">{String(r['级别'])}</td>
                    <td className={cn('px-3 py-1.5', isBottom ? 'text-bull' : 'text-bear')}>
                      {isBottom ? '底部' : '顶部'}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums">
                      {num(r['颈线']).toFixed(2)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums">
                      {num(r['突破价']).toFixed(2)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                      {num(r['形态分数']).toFixed(3)}
                    </td>
                    <td className="px-3 py-1.5 text-xs text-muted">
                      {parsePoints(r['构成点']).map((p) => p.role).join(' → ') || '—'}
                    </td>
                    <td
                      className={cn(
                        'px-3 py-1.5 text-right tabular-nums',
                        num(r['前瞻10日收益%']) >= 0 ? 'text-bull' : 'text-bear',
                      )}
                    >
                      {num(r['前瞻10日收益%']) >= 0 ? '+' : ''}
                      {num(r['前瞻10日收益%']).toFixed(1)}%
                    </td>
                  </tr>
                )
              })}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={9} className="px-3 py-6 text-center text-muted">
                  {eventsQ.isLoading ? '加载中…' : '该板块暂无形态事件'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* ── 选中形态的详情 ── */}
      {pickedRow && (
        <div className="rounded-md border border-border bg-elevated/30 px-3 py-2">
          <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
            <span className="font-medium">{String(pickedRow['板块名称'] ?? '')}</span>
            <span className="text-xs text-muted">{String(pickedRow['板块代码'] ?? '')}</span>
            <span
              className="rounded px-1.5 py-0.5 text-xs"
              style={{
                color: FAMILY_COLOR[String(pickedRow['形态'] ?? '')] ?? undefined,
              }}
            >
              {PATTERN_CN[String(pickedRow['形态'] ?? '')] ?? String(pickedRow['形态'])} ·{' '}
              {String(pickedRow['级别'])}
            </span>
            <span className="text-xs text-muted">
              {String(pickedRow['方向'] ?? '').startsWith('底部') ? '做多候选' : '顶部形态'}
            </span>
            <button
              type="button"
              onClick={() => setPicked('')}
              className="ml-auto text-xs text-muted hover:text-foreground"
            >
              关闭
            </button>
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-4">
            <Field label="形成日" value={String(pickedRow['形成日'] ?? '—')} />
            <Field label="突破日" value={String(pickedRow['突破日'] ?? '—')} />
            <Field label="颈线" value={num(pickedRow['颈线']).toFixed(2)} />
            <Field label="突破价" value={num(pickedRow['突破价']).toFixed(2)} />
            <Field label="形态高度占比" value={`${(num(pickedRow['形态高度占比']) * 100).toFixed(2)}%`} />
            <Field label="量度目标" value={num(pickedRow['量度目标']).toFixed(2)} />
            <Field label="量比" value={num(pickedRow['量比']).toFixed(2)} />
            <Field label="形态分数" value={num(pickedRow['形态分数']).toFixed(3)} />
            <Field label="放量确认" value={pickedRow['放量确认'] === true ? '是' : '否'} />
            <Field label="颈线斜率" value={num(pickedRow['颈线斜率']).toFixed(6)} />
            <Field
              label="构成点"
              value={parsePoints(pickedRow['构成点']).map((p) => `${p.role}@${p.price.toFixed(1)}`).join(' → ') || '—'}
            />
            <Field label="前瞻10日" value={`${num(pickedRow['前瞻10日收益%']).toFixed(2)}%`} />
          </div>
        </div>
      )}

      <div className="flex items-start gap-2 rounded-md border border-border bg-elevated/40 px-3 py-2 text-xs text-muted">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn" />
        <span>
          图上标注该板块**历史上所有**形态 —— 用来检查标注准不准。
          「显示买卖点」默认**关闭**, 避免干扰判断; 开启后画 ▲买点 / ▼卖点 箭头。
          触控板: 双指上下滑=缩放, 双指左右滑=前后翻历史 (ECharts 5.6 会丢弃
          deltaX, 所以这里自己接管 wheel 事件)。
          「前瞻10日」是未来数据, 仅供复盘。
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

export default PatternAnnotation
