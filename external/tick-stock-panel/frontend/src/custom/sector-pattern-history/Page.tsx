/**
 * 板块形态突破 · 历史事件与形态统计
 *
 * 数据源: 两张 ext-data 表 (由 scripts/patterns/export_sector_pattern_history.py 生成)
 *   - `ext_sector_pattern_history` 历史事件明细 (2021-12-06 ~ 2026-12-03)
 *   - `ext_sector_pattern_stats`   按 (形态, 级别) 聚合的统计
 *
 * 与「形态扫描」页的区别:
 *   形态扫描 = 最新一次扫描的**快照** (当前哪些板块在突破)
 *   本页     = **历史全量**事件, 可按形态/级别/日期筛选, 看每种形态历史上表现如何
 *
 * ⚠️ 前瞻收益是**未来数据** —— 它回答"这个形态历史上表现如何",
 *    不是"明天会怎样"。表格里明确标注。
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { BarChart3, History, RefreshCw, AlertTriangle } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'

const HISTORY_ID = 'ext_sector_pattern_history'
const STATS_ID = 'ext_sector_pattern_stats'

type Row = Record<string, any>

const HORIZONS = [5, 10, 20, 40] as const
type Horizon = (typeof HORIZONS)[number]

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

/** 收益单元格: 正绿负红, 保留 2 位。 */
function RetCell({ v }: { v: unknown }) {
  const n = num(v)
  if (v === null || v === undefined || v === '') {
    return <span className="text-muted">—</span>
  }
  return (
    <span className={cn('tabular-nums', n > 0 ? 'text-bull' : n < 0 ? 'text-bear' : 'text-muted')}>
      {n > 0 ? '+' : ''}
      {n.toFixed(2)}%
    </span>
  )
}

export function SectorPatternHistory() {
  const [tab, setTab] = useState<'stats' | 'events'>('stats')
  const [patternFilter, setPatternFilter] = useState<string>('all')
  const [scaleFilter, setScaleFilter] = useState<string>('all')
  const [dirFilter, setDirFilter] = useState<string>('all')
  const [horizon, setHorizon] = useState<Horizon>(10)
  const [yearFilter, setYearFilter] = useState<string>('all')
  const [sortBy, setSortBy] = useState<'date' | 'ret' | 'quality'>('date')

  const statsQ = useQuery({
    queryKey: QK.extDataRows(STATS_ID, undefined, 500),
    queryFn: () => api.extDataRows(STATS_ID, { limit: 500 }),
  })
  const histQ = useQuery({
    queryKey: QK.extDataRows(HISTORY_ID, undefined, 20000),
    queryFn: () => api.extDataRows(HISTORY_ID, { limit: 20000 }),
    // 历史表有 2 万+ 行, 只在切到事件页时才拉
    enabled: tab === 'events',
  })

  const stats = useMemo<Row[]>(
    () => (statsQ.data as unknown as { rows?: Row[] } | undefined)?.rows ?? [],
    [statsQ.data],
  )
  const events = useMemo<Row[]>(
    () => (histQ.data as unknown as { rows?: Row[] } | undefined)?.rows ?? [],
    [histQ.data],
  )

  // 筛选项 (从数据里取, 不硬编码 —— 形态种类会随检测器增加)
  const patternOptions = useMemo(
    () => Array.from(new Set(events.map((r) => String(r['形态'] ?? '')))).filter(Boolean).sort(),
    [events],
  )
  const yearOptions = useMemo(
    () =>
      Array.from(new Set(events.map((r) => String(r['突破日'] ?? '').slice(0, 4))))
        .filter(Boolean)
        .sort(),
    [events],
  )

  const filtered = useMemo(() => {
    const out = events.filter((r) => {
      if (patternFilter !== 'all' && String(r['形态'] ?? '') !== patternFilter) return false
      if (scaleFilter !== 'all' && String(r['级别'] ?? '') !== scaleFilter) return false
      if (dirFilter !== 'all' && !String(r['方向'] ?? '').startsWith(dirFilter)) return false
      if (yearFilter !== 'all' && !String(r['突破日'] ?? '').startsWith(yearFilter)) return false
      return true
    })
    const key = sortBy === 'date' ? '突破日' : sortBy === 'ret' ? `前瞻${horizon}日收益%` : '形态分数'
    return [...out].sort((a, b) => {
      if (sortBy === 'date') return String(b[key] ?? '').localeCompare(String(a[key] ?? ''))
      return num(b[key]) - num(a[key])
    })
  }, [events, patternFilter, scaleFilter, dirFilter, yearFilter, sortBy, horizon])

  // 当前筛选下的汇总 (事件页顶部)
  const summary = useMemo(() => {
    const col = `前瞻${horizon}日收益%`
    // 只统计有前瞻收益的行 —— 区间末尾的事件还没有完整的 H 日未来数据
    const vals = filtered.map((r) => r[col]).filter((v) => v !== null && v !== undefined).map(num)
    if (!vals.length) return null
    const win = vals.filter((v) => v > 0).length
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length
    return { n: vals.length, winRate: (win / vals.length) * 100, mean }
  }, [filtered, horizon])

  const statsSorted = useMemo(
    () => [...stats].sort((a, b) => num(b['事件数']) - num(a['事件数'])),
    [stats],
  )

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={History}
          title="板块形态突破 · 历史"
          hint="2021-12-06 起 · 710 个板块 · 16 种形态"
        />
        <button
          type="button"
          onClick={() => {
            statsQ.refetch()
            if (tab === 'events') histQ.refetch()
          }}
          className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary hover:bg-elevated/80 hover:text-foreground"
        >
          <RefreshCw
            className={cn('h-3.5 w-3.5', (statsQ.isFetching || histQ.isFetching) && 'animate-spin')}
          />
          刷新
        </button>
      </div>

      {/* 数据范围说明 —— 板块指数只有 2021-12 起的真实数据 */}
      <div className="flex items-start gap-2 rounded-md border border-border bg-elevated/40 px-3 py-2 text-xs text-muted">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn" />
        <span>
          板块指数官方数据从 <span className="text-foreground">2021-12-06</span> 开始,
          所以这里只能看 5 年历史。个股数据有 2010 年起的, 但板块成分表
          <span className="text-foreground">没有日期维度</span> —— 用今天的成分回溯 2010
          会漏掉当时存在、后来退市的股票 (覆盖率仅 26%), 属于幸存者偏差, 所以不做。
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex overflow-hidden rounded-btn border border-border">
          <button
            type="button"
            onClick={() => setTab('stats')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 px-3 text-xs',
              tab === 'stats' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            形态统计
            <span className="tabular-nums">{stats.length}</span>
          </button>
          <button
            type="button"
            onClick={() => setTab('events')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 border-l border-border px-3 text-xs',
              tab === 'events' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <History className="h-3.5 w-3.5" />
            事件明细
            <span className="tabular-nums">{histQ.data ? events.length : '…'}</span>
          </button>
        </div>

        <select
          value={horizon}
          onChange={(e) => setHorizon(Number(e.target.value) as Horizon)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
          title="前瞻收益的持有期"
        >
          {HORIZONS.map((h) => (
            <option key={h} value={h}>
              前瞻 {h} 日
            </option>
          ))}
        </select>
      </div>

      {tab === 'stats' ? (
        <div className="overflow-x-auto rounded-md border border-border">
          <table className="w-full text-sm">
            <thead className="bg-elevated/60 text-xs text-muted">
              <tr>
                <th className="px-3 py-2 text-left font-medium">形态</th>
                <th className="px-3 py-2 text-left font-medium">级别</th>
                <th className="px-3 py-2 text-left font-medium">方向</th>
                <th className="px-3 py-2 text-right font-medium">事件数</th>
                <th className="px-3 py-2 text-right font-medium">{horizon}日胜率</th>
                <th className="px-3 py-2 text-right font-medium">{horizon}日平均收益</th>
                <th className="px-3 py-2 text-right font-medium">{horizon}日 t 值</th>
                <th className="px-3 py-2 text-right font-medium">逐年为正</th>
                <th className="px-3 py-2 text-right font-medium">放量比例</th>
                <th className="px-3 py-2 text-right font-medium">平均分数</th>
              </tr>
            </thead>
            <tbody>
              {statsSorted.map((r, i) => (
                <tr key={`${r['形态']}-${r['级别']}-${i}`} className="border-t border-border/50">
                  <td className="px-3 py-1.5 font-medium">{String(r['形态'])}</td>
                  <td className="px-3 py-1.5 text-muted">{String(r['级别'])}</td>
                  <td className="px-3 py-1.5">
                    <span
                      className={cn(
                        String(r['方向'] ?? '').startsWith('底部') ? 'text-bull' : 'text-bear',
                      )}
                    >
                      {String(r['方向'])}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">{num(r['事件数'])}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {r[`${horizon}日胜率%`] === null ? '—' : `${num(r[`${horizon}日胜率%`]).toFixed(1)}%`}
                  </td>
                  <td className="px-3 py-1.5 text-right">
                    <RetCell v={r[`${horizon}日平均收益%`]} />
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    <span
                      className={cn(
                        Math.abs(num(r[`${horizon}日t值`])) >= 2
                          ? num(r[`${horizon}日t值`]) > 0
                            ? 'text-bull'
                            : 'text-bear'
                          : 'text-muted',
                      )}
                      title="|t| ≥ 2 才算统计显著"
                    >
                      {r[`${horizon}日t值`] === null ? '—' : num(r[`${horizon}日t值`]).toFixed(2)}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {String(r['10日逐年为正'] ?? '—')}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {num(r['放量确认比例%']).toFixed(0)}%
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {num(r['平均形态分数']).toFixed(3)}
                  </td>
                </tr>
              ))}
              {stats.length === 0 && (
                <tr>
                  <td colSpan={10} className="px-3 py-6 text-center text-muted">
                    {statsQ.isLoading ? '加载中…' : '暂无数据 —— 先跑 export_sector_pattern_history.py'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={patternFilter}
              onChange={(e) => setPatternFilter(e.target.value)}
              className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
            >
              <option value="all">全部形态</option>
              {patternOptions.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
            <select
              value={scaleFilter}
              onChange={(e) => setScaleFilter(e.target.value)}
              className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
            >
              <option value="all">全部级别</option>
              <option value="小形态">小形态</option>
              <option value="中形态">中形态</option>
              <option value="大形态">大形态</option>
            </select>
            <select
              value={dirFilter}
              onChange={(e) => setDirFilter(e.target.value)}
              className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
            >
              <option value="all">全部方向</option>
              <option value="底部">底部 (做多候选)</option>
              <option value="顶部">顶部 (回避/做空)</option>
            </select>
            <select
              value={yearFilter}
              onChange={(e) => setYearFilter(e.target.value)}
              className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
            >
              <option value="all">全部年份</option>
              {yearOptions.map((y) => (
                <option key={y} value={y}>
                  {y}
                </option>
              ))}
            </select>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as 'date' | 'ret' | 'quality')}
              className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
            >
              <option value="date">按突破日</option>
              <option value="ret">按前瞻收益</option>
              <option value="quality">按形态分数</option>
            </select>
            {summary && (
              <span className="text-xs text-muted">
                筛选后 {summary.n} 个事件 · {horizon}日胜率{' '}
                <span className="text-foreground">{summary.winRate.toFixed(1)}%</span> · 平均{' '}
                <span className={cn(summary.mean > 0 ? 'text-bull' : 'text-bear')}>
                  {summary.mean > 0 ? '+' : ''}
                  {summary.mean.toFixed(2)}%
                </span>
              </span>
            )}
          </div>

          <div className="overflow-x-auto rounded-md border border-border">
            <table className="w-full text-sm">
              <thead className="bg-elevated/60 text-xs text-muted">
                <tr>
                  <th className="px-3 py-2 text-left font-medium">板块</th>
                  <th className="px-3 py-2 text-left font-medium">形态</th>
                  <th className="px-3 py-2 text-left font-medium">级别</th>
                  <th className="px-3 py-2 text-left font-medium">突破日</th>
                  <th className="px-3 py-2 text-right font-medium">颈线</th>
                  <th className="px-3 py-2 text-right font-medium">突破价</th>
                  <th className="px-3 py-2 text-right font-medium">量比</th>
                  <th className="px-3 py-2 text-right font-medium">形态分数</th>
                  <th className="px-3 py-2 text-right font-medium">前瞻{horizon}日</th>
                </tr>
              </thead>
              <tbody>
                {filtered.slice(0, 500).map((r, i) => (
                  <tr
                    key={`${r['板块代码']}-${r['突破日']}-${r['形态']}-${i}`}
                    className="border-t border-border/50"
                  >
                    <td className="px-3 py-1.5">
                      <span className="font-medium">{String(r['板块名称'] ?? '')}</span>
                      <span className="ml-2 text-xs text-muted">{String(r['板块代码'] ?? '')}</span>
                    </td>
                    <td className="px-3 py-1.5 text-secondary">{String(r['形态'])}</td>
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
                    <td className="px-3 py-1.5 text-right">
                      <RetCell v={r[`前瞻${horizon}日收益%`]} />
                    </td>
                  </tr>
                ))}
                {filtered.length === 0 && (
                  <tr>
                    <td colSpan={9} className="px-3 py-6 text-center text-muted">
                      {histQ.isLoading ? '加载中…' : '暂无符合条件的事件'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          {filtered.length > 500 && (
            <p className="text-xs text-muted">
              只显示前 500 条 (共 {filtered.length} 条) —— 请用上方筛选器缩小范围。
            </p>
          )}
        </>
      )}

      <p className="text-xs text-muted">
        <span className="text-foreground">前瞻收益是未来数据</span> ——
        它回答「这个形态历史上表现如何」, 不是「明天会怎样」。
        口径: T+1 开盘买入、T+H+1 收盘卖出, 扣双边成本 0.31%。
        「形态分数」在<span className="text-foreground">突破日之前</span>就已确定
        (由形态几何算出), 不含未来信息; 它稳定预测后续波动率但不预测方向,
        因此用于等风险仓位 (分数高 → 仓位小)。
        <span className="text-foreground">|t| ≥ 2</span> 才算统计显著;
        「逐年为正」比 t 值更能说明稳定性 —— 组合级 t 值逐年会翻号。
      </p>
    </div>
  )
}

export default SectorPatternHistory
