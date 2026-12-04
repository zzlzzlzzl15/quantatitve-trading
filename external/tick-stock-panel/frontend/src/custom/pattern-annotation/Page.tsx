/**
 * 板块形态标注 —— K 线图上直接看出形态长什么样。
 *
 * 数据源 (两张 ext-data 表):
 *   - `ext_pattern_kline`        板块 K 线 (2021-12-06 起, 710 个板块)
 *   - `ext_sector_pattern_history` 形态事件 (含构成点 points / 颈线 / 突破价)
 *
 * ⚠️ 为什么不用 `/api/kline/daily`:
 *    该端点依赖数据管线的"日K完整性状态", 当某天快照未定版或指数数据源故障时,
 *    会阻塞**所有**标的的 K 线查询 (实测: 三大指数源挂 → 全部 5000+ 股票被连带
 *    阻塞)。形态标注是纯展示功能, 不该被运维状态卡住 —— 所以走 ext-data。
 *
 * 标注内容:
 *   - 颈线: 水平线 (底部/顶部形态) 或斜线段 (中继形态)
 *   - 构成点: 每个极值点标中文角色 (底1 / 中间反弹高点 / 头 / 颈线点1 …)
 *   - 突破点: 突破当日, 标突破价与量比
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, AlertTriangle, Layers } from 'lucide-react'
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

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

/** 解析 events 表的 points 列 (JSON 字符串)。 */
function parsePoints(raw: unknown): { date: string; price: number; role: string }[] {
  if (!raw) return []
  try {
    const arr = typeof raw === 'string' ? JSON.parse(raw) : raw
    if (!Array.isArray(arr)) return []
    return arr
      .map((p) => ({
        date: String(p.date ?? ''),
        price: num(p.price),
        role: String(p.role ?? ''),
      }))
      .filter((p) => p.date)
  } catch {
    return []
  }
}

export function PatternAnnotation() {
  const [selected, setSelected] = useState<string>('')
  const [visibleBars, setVisibleBars] = useState<number>(160)

  // 候选板块: 取事件最多的前 60 个 (按事件数排)
  const candidatesQ = useQuery({
    queryKey: ['pattern-annotation', 'candidates'],
    queryFn: () =>
      api.extDataRows(HISTORY_ID, {
        limit: 20000,
        filter: '形态:双底',
      }) as Promise<{ rows?: Row[]; total?: number }>,
  })

  const candidates = useMemo(() => {
    const rows = candidatesQ.data?.rows ?? []
    const cnt = new Map<string, { n: number; name: string }>()
    for (const r of rows) {
      const s = String(r['板块代码'] ?? '')
      if (!s) continue
      const cur = cnt.get(s) ?? { n: 0, name: String(r['板块名称'] ?? s) }
      cur.n += 1
      cnt.set(s, cur)
    }
    return Array.from(cnt.entries())
      .map(([symbol, v]) => ({ symbol, name: v.name, n: v.n }))
      .sort((a, b) => b.n - a.n)
      .slice(0, 60)
  }, [candidatesQ.data])

  const active = selected || candidates[0]?.symbol || ''

  // 该板块的 K 线
  const klineQ = useQuery({
    queryKey: ['pattern-annotation', 'kline', active],
    queryFn: () =>
      api.extDataRows(KLINE_ID, {
        limit: 20000,
        filter: `symbol:${active}`,
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!active,
  })

  // 该板块的形态事件
  const eventsQ = useQuery({
    queryKey: ['pattern-annotation', 'events', active],
    queryFn: () =>
      api.extDataRows(HISTORY_ID, {
        limit: 2000,
        filter: `板块代码:${active}`,
      }) as Promise<{ rows?: Row[]; total?: number }>,
    enabled: !!active,
  })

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

  const dateSet = useMemo(() => new Set(ohlc.map((d) => d.date)), [ohlc])

  // ── 标注: 构成点 + 突破点 (marker) 与颈线 (priceLine) ──
  const { markers, priceLines } = useMemo(() => {
    const mk: ChartMarker[] = []
    const pl: ChartPriceLine[] = []
    const rows = eventsQ.data?.rows ?? []
    // 只标注落在已加载 K 线区间内的事件
    const visible = rows.filter((r) => dateSet.has(String(r['突破日'] ?? '')))
    // 同一突破日可能有多条 (不同形态), 颈线用第一条代表
    const seenBreakout = new Set<string>()
    for (const r of visible) {
      const bdate = String(r['突破日'] ?? '')
      const isBottom = String(r['方向'] ?? '').startsWith('底部')
      const color = isBottom ? '#e74c3c' : '#27ae60'
      // 突破点
      if (!seenBreakout.has(bdate)) {
        seenBreakout.add(bdate)
        mk.push({
          date: bdate,
          kind: isBottom ? 'buy' : 'sell',
          label: `突破 ${num(r['突破价']).toFixed(1)}`,
          color,
          above: isBottom,
        })
      }
      // 构成点
      for (const p of parsePoints(r['构成点'])) {
        if (!dateSet.has(p.date)) continue
        mk.push({
          date: p.date,
          kind: 'neutral',
          label: p.role,
          color: ROLE_COLOR[p.role] ?? '#7f8c8d',
        })
      }
      // 颈线: 水平形态画横线; 斜颈线画线段
      // ⚠️ ext-data 表用**中文列名** (颈线/颈线斜率), 不是英文 key。
      const slope = num(r['颈线斜率'])
      const neck = num(r['颈线'])
      if (neck > 0) {
        if (Math.abs(slope) > 1e-6) {
          // 斜颈线: 从形态末端到突破日画一段
          const endDate = String(r['突破日'] ?? '')
          const idx = ohlc.findIndex((d) => d.date === endDate)
          const startIdx = Math.max(0, idx - 30)
          pl.push({
            value: neck,
            label: `颈线 ${r['形态'] ?? ''}`,
            color,
            start: ohlc[startIdx]?.date,
            end: endDate,
          })
        } else {
          pl.push({ value: neck, label: `颈线 ${r['形态'] ?? ''}`, color })
        }
      }
    }
    return { markers: mk, priceLines: pl }
  }, [eventsQ.data, dateSet, ohlc])

  const activeEvent = useMemo(() => {
    const rows = eventsQ.data?.rows ?? []
    if (!rows.length) return null
    // 选最近的、有构成点的事件
    const withPts = rows.filter((r) => parsePoints(r['points']).length > 0)
    const pool = withPts.length ? withPts : rows
    return pool.reduce((a, b) =>
      String(b['突破日'] ?? '') > String(a['突破日'] ?? '') ? b : a,
    )
  }, [eventsQ.data])

  const selectedEventIdx = useMemo(() => {
    const rows = eventsQ.data?.rows ?? []
    return Math.max(0, rows.indexOf(activeEvent as Row))
  }, [eventsQ.data, activeEvent])

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={Layers}
          title="板块形态标注"
          hint="K 线上直接看出形态的构成点、颈线与突破点"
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

      {/* 板块选择 */}
      <div className="flex flex-wrap items-center gap-2">
        <select
          value={active}
          onChange={(e) => setSelected(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          {candidates.map((c) => (
            <option key={c.symbol} value={c.symbol}>
              {c.name} ({c.symbol}) · {c.n} 个形态
            </option>
          ))}
        </select>
        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <span>可见K线</span>
          <input
            type="range"
            min={60}
            max={400}
            step={20}
            value={visibleBars}
            onChange={(e) => setVisibleBars(Number(e.target.value))}
            className="w-24 accent-accent"
          />
          <span className="tabular-nums">{visibleBars}</span>
        </label>
        <span className="text-xs text-muted">
          K线 {ohlc.length} 根 · 形态事件 {eventsQ.data?.total ?? 0} 个 · 标注 {markers.length} 点
        </span>
      </div>

      {/* K 线图 */}
      <div className="rounded-md border border-border bg-elevated/30 p-2">
        {ohlc.length ? (
          <EChartsCandlestick
            data={ohlc}
            assetType="index"
            markers={markers}
            priceLines={priceLines}
            height={520}
            showMA={false}
            showInfoBar={false}
            visibleBars={visibleBars}
            symbol={active}
          />
        ) : (
          <div className="py-16 text-center text-sm text-muted">
            {klineQ.isLoading ? '加载 K 线…' : '该板块暂无 K 线数据'}
          </div>
        )}
      </div>

      {/* 图例 */}
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <span className="font-medium text-secondary">图例:</span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0.5 w-5 bg-[#e74c3c]" />底部形态颈线
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0.5 w-5 bg-[#27ae60]" />顶部形态颈线
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#f39c12]" />反弹高点
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#c0392b]" />头部
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#8e44ad]" />肩部
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-[#2980b9]" />中继形态高低点
        </span>
      </div>

      {/* 事件列表 */}
      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-elevated/60 text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left font-medium">形态</th>
              <th className="px-3 py-2 text-left font-medium">级别</th>
              <th className="px-3 py-2 text-left font-medium">突破日</th>
              <th className="px-3 py-2 text-right font-medium">颈线</th>
              <th className="px-3 py-2 text-right font-medium">突破价</th>
              <th className="px-3 py-2 text-right font-medium">量比</th>
              <th className="px-3 py-2 text-right font-medium">形态分数</th>
              <th className="px-3 py-2 text-left font-medium">构成点</th>
            </tr>
          </thead>
          <tbody>
            {(eventsQ.data?.rows ?? []).slice(0, 100).map((r, i) => {
              const pts = parsePoints(r['points'])
              const isBottom = String(r['方向'] ?? '').startsWith('底部')
              return (
                <tr
                  key={`${r['板块代码']}-${r['突破日']}-${r['形态']}-${i}`}
                  className={cn(
                    'border-t border-border/50',
                    i === selectedEventIdx && 'bg-elevated/60',
                  )}
                >
                  <td className="px-3 py-1.5">
                    <span className={cn(isBottom ? 'text-bull' : 'text-bear')}>
                      {String(r['形态'])}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-muted">{String(r['级别'])}</td>
                  <td className="px-3 py-1.5 text-muted">{String(r['突破日'])}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {num(r['颈线']).toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {num(r['突破价']).toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {num(r['量比']).toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {num(r['形态分数']).toFixed(3)}
                  </td>
                  <td className="px-3 py-1.5 text-xs text-muted">
                    {pts.length ? pts.map((p) => p.role).join(' → ') : '—'}
                  </td>
                </tr>
              )
            })}
            {(eventsQ.data?.rows ?? []).length === 0 && (
              <tr>
                <td colSpan={8} className="px-3 py-6 text-center text-muted">
                  {eventsQ.isLoading ? '加载中…' : '该板块暂无形态事件'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="flex items-start gap-2 rounded-md border border-border bg-elevated/40 px-3 py-2 text-xs text-muted">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn" />
        <span>
          K 线来自 <span className="text-foreground">ext_pattern_kline</span> (板块指数,
          2021-12-06 起), 不走 <span className="text-foreground">/api/kline/daily</span> ——
          后者依赖数据管线的完整性状态, 指数源故障时会连带阻塞全部标的。
          构成点由检测器输出, 在<span className="text-foreground">突破日之前</span>即可确定
          (形态形成日可知), 不含未来信息。
        </span>
      </div>
    </div>
  )
}

export default PatternAnnotation
