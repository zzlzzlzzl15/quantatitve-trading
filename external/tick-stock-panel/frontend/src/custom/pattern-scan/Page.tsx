/**
 * 形态扫描 —— 日本蜡烛图经典形态的颈线放量突破。
 *
 * 数据源: ext-data 表 `ext_pattern_scan`
 *   (由 scripts/patterns/export_to_tsp_extdata.py 从突破事件生成)
 * 判据与检验: docs/PATTERN_V2_BREAKOUT_VALIDATION.md
 *
 * 两类信号:
 *   买入候选 — 底部形态 (双底/头肩底/三尊底/杯状带柄) 放量突破颈线, 短线 5-10 日
 *   回避     — 顶部形态 (双顶/倒头肩/三重顶) 放量跌破颈线
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, TrendingDown, TrendingUp } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { cn } from '@/lib/cn'
import { fmtStockPct, SectionTitle } from '@/components/dashboard/shared'

const TABLE_ID = 'ext_pattern_scan'

type Row = Record<string, any>

const SCALE_CN: Record<string, string> = {
  minor: '小形态',
  major: '中形态',
  grand: '大形态',
}

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

export function PatternScan() {
  const [tab, setTab] = useState<'buy' | 'avoid'>('buy')
  const [onlyVolume, setOnlyVolume] = useState(true)
  const [scaleFilter, setScaleFilter] = useState<string>('all')

  const query = useQuery({
    queryKey: QK.extDataRows(TABLE_ID, undefined, 2000),
    queryFn: () => api.extDataRows(TABLE_ID, { limit: 2000 }),
  })

  const rows = useMemo<Row[]>(() => {
    const data = query.data as unknown as { rows?: Row[] } | undefined
    return data?.rows ?? []
  }, [query.data])

  const filtered = useMemo(() => {
    return rows.filter((r) => {
      const dir = String(r['方向'] ?? '')
      if (tab === 'buy' && dir !== '买入候选') return false
      if (tab === 'avoid' && dir !== '回避') return false
      if (onlyVolume && r['放量确认'] !== true) return false
      if (scaleFilter !== 'all' && String(r['级别'] ?? '') !== scaleFilter) return false
      return true
    })
  }, [rows, tab, onlyVolume, scaleFilter])

  const buyCount = rows.filter((r) => r['方向'] === '买入候选').length
  const avoidCount = rows.filter((r) => r['方向'] === '回避').length

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={TrendingUp}
          title="形态扫描"
          hint="日本蜡烛图经典形态 · 颈线放量突破"
        />
        <button
          type="button"
          onClick={() => query.refetch()}
          className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary hover:bg-elevated/80 hover:text-foreground"
        >
          <RefreshCw className={cn('h-3.5 w-3.5', query.isFetching && 'animate-spin')} />
          刷新
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex overflow-hidden rounded-btn border border-border">
          <button
            type="button"
            onClick={() => setTab('buy')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 px-3 text-xs',
              tab === 'buy' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <TrendingUp className="h-3.5 w-3.5 text-bull" />
            买入候选
            <span className="tabular-nums">{buyCount}</span>
          </button>
          <button
            type="button"
            onClick={() => setTab('avoid')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 border-l border-border px-3 text-xs',
              tab === 'avoid' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <TrendingDown className="h-3.5 w-3.5 text-bear" />
            回避
            <span className="tabular-nums">{avoidCount}</span>
          </button>
        </div>

        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={onlyVolume}
            onChange={(e) => setOnlyVolume(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          仅放量确认
        </label>

        <select
          value={scaleFilter}
          onChange={(e) => setScaleFilter(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          <option value="all">全部级别</option>
          <option value="minor">小形态 (10-30根)</option>
          <option value="major">中形态 (30-90根)</option>
          <option value="grand">大形态 (90-250根)</option>
        </select>

        <span className="text-xs text-muted">
          共 {filtered.length} 条 · 检验: 放量突破 5日超额 +0.11% (t=+3.74)
        </span>
      </div>

      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-elevated/60 text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left font-medium">名称</th>
              <th className="px-3 py-2 text-left font-medium">形态</th>
              <th className="px-3 py-2 text-left font-medium">级别</th>
              <th className="px-3 py-2 text-left font-medium">突破日</th>
              <th className="px-3 py-2 text-right font-medium">颈线</th>
              <th className="px-3 py-2 text-right font-medium">突破价</th>
              <th className="px-3 py-2 text-right font-medium">形态高度</th>
              <th className="px-3 py-2 text-right font-medium">量比</th>
              <th className="px-3 py-2 text-left font-medium">放量</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r, i) => (
              <tr key={`${r['symbol']}-${r['形态']}-${i}`} className="border-t border-border/50">
                <td className="px-3 py-1.5">
                  <span className="font-medium">{String(r['name'] ?? r['symbol'])}</span>
                  <span className="ml-2 text-xs text-muted">{String(r['symbol'])}</span>
                </td>
                <td className="px-3 py-1.5 text-secondary">{String(r['形态'])}</td>
                <td className="px-3 py-1.5 text-muted">
                  {SCALE_CN[String(r['级别'])] ?? String(r['级别'])}
                </td>
                <td className="px-3 py-1.5 text-muted">{String(r['突破日'])}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['颈线']).toFixed(2)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['突破价']).toFixed(2)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{fmtStockPct(num(r['形态高度']))}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['量比']).toFixed(2)}</td>
                <td className="px-3 py-1.5">
                  {r['放量确认'] === true ? (
                    <span className="text-bull">是</span>
                  ) : (
                    <span className="text-muted">否</span>
                  )}
                </td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={9} className="px-3 py-6 text-center text-muted">
                  {query.isLoading ? '加载中…' : '暂无符合条件的形态突破'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <p className="text-xs text-muted">
        买点为颈线放量突破日 (T) 的 T+1 开盘, 持有 5~10 日。
        形态只作为状态标记, 真正触发信号是「放量突破颈线」这一资金行为。
        检验与口径见 docs/PATTERN_V2_BREAKOUT_VALIDATION.md。
      </p>
    </div>
  )
}

export default PatternScan
