/**
 * 形态扫描 —— 日本蜡烛图经典形态的颈线放量突破。
 *
 * 数据源: ext-data 表 `ext_pattern_scan`
 *   (由 scripts/patterns/export_to_tsp_extdata.py 从突破事件生成)
 * 判据与检验: docs/PATTERN_V2_BREAKOUT_VALIDATION.md
 *
 * 两类信号:
 *   买入候选 — 底部形态放量突破颈线, 短线 5-10 日
 *   回避     — 顶部形态放量跌破颈线
 *
 * ⚠️ 有效性**强烈依赖 (形态 × 级别) 组合** —— 经 22,987 个事件实证:
 *   已验证正向: (三尊底,major) t=+4.12 / (双底,minor) t=+3.13 / (双底,major) t=+2.24
 *   已验证回避: (三重顶,minor) t=-6.75 / (双顶,grand) t=-6.50 / (双顶,major|minor) t=-4.61|-3.61
 *   未验证   : 杯状带柄(全部级别) 等 —— 标注为"未验证", 不应单独作为决策依据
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

/**
 * 已验证的 (形态, 级别) 组合白名单 —— 与 scripts/patterns/signal_scorecard.py 保持一致。
 * 键为 `${形态}|${级别}`。
 */
const VERIFIED_BUY = new Set(['三尊底|major', '双底|minor', '双底|major'])
const VERIFIED_AVOID = new Set([
  '三重顶|minor', '双顶|grand', '双顶|major', '双顶|minor', '三重顶|grand',
])

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

export function PatternScan() {
  const [tab, setTab] = useState<'buy' | 'avoid'>('buy')
  const [onlyVolume, setOnlyVolume] = useState(true)
  const [scaleFilter, setScaleFilter] = useState<string>('all')
  const [onlyVerified, setOnlyVerified] = useState(true)

  const query = useQuery({
    queryKey: QK.extDataRows(TABLE_ID, undefined, 2000),
    queryFn: () => api.extDataRows(TABLE_ID, { limit: 2000 }),
  })

  const rows = useMemo<Row[]>(() => {
    const data = query.data as unknown as { rows?: Row[] } | undefined
    return data?.rows ?? []
  }, [query.data])

  const isVerified = (r: Row): boolean => {
    const key = `${String(r['形态'] ?? '')}|${String(r['级别'] ?? '')}`
    return tab === 'buy' ? VERIFIED_BUY.has(key) : VERIFIED_AVOID.has(key)
  }

  const filtered = useMemo(() => {
    return rows.filter((r) => {
      const dir = String(r['方向'] ?? '')
      if (tab === 'buy' && dir !== '买入候选') return false
      if (tab === 'avoid' && dir !== '回避') return false
      if (onlyVolume && r['放量确认'] !== true) return false
      if (scaleFilter !== 'all' && String(r['级别'] ?? '') !== scaleFilter) return false
      if (onlyVerified && !isVerified(r)) return false
      return true
    })
  }, [rows, tab, onlyVolume, scaleFilter, onlyVerified])

  const verifiedCount = rows.filter(
    (r) => (tab === 'buy' ? r['方向'] === '买入候选' : r['方向'] === '回避') && isVerified(r),
  ).length
  const totalCount = rows.filter(
    (r) => (tab === 'buy' ? r['方向'] === '买入候选' : r['方向'] === '回避'),
  ).length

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
            <span className="tabular-nums">{verifiedCount}</span>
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
            <span className="tabular-nums">{verifiedCount}</span>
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

        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={onlyVerified}
            onChange={(e) => setOnlyVerified(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          仅已验证信号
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
          已验证 {verifiedCount} / 共 {totalCount} 条 · 检验: (三尊底,major) t=+4.12 / (三重顶,minor) t=-6.75
        </span>
      </div>

      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-elevated/60 text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left font-medium">名称</th>
              <th className="px-3 py-2 text-left font-medium">形态</th>
              <th className="px-3 py-2 text-left font-medium">级别</th>
              <th className="px-3 py-2 text-left font-medium">验证</th>
              <th className="px-3 py-2 text-left font-medium">突破日</th>
              <th className="px-3 py-2 text-right font-medium">颈线</th>
              <th className="px-3 py-2 text-right font-medium">突破价</th>
              <th className="px-3 py-2 text-right font-medium">形态高度</th>
              <th className="px-3 py-2 text-right font-medium">量比</th>
              <th className="px-3 py-2 text-right font-medium">形态分数</th>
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
                <td className="px-3 py-1.5">
                  {isVerified(r) ? (
                    <span className={tab === 'buy' ? 'text-bull' : 'text-bear'}>已验证</span>
                  ) : (
                    <span className="text-muted">未验证</span>
                  )}
                </td>
                <td className="px-3 py-1.5 text-muted">{String(r['突破日'])}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['颈线']).toFixed(2)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['突破价']).toFixed(2)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{fmtStockPct(num(r['形态高度']))}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{num(r['量比']).toFixed(2)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">
                  <span title="形态几何质量综合分 (0~100)。分数高 → 后续波动大 → 仓位应小。">
                    {num(r['形态分数']).toFixed(1)}
                  </span>
                </td>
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
                <td colSpan={11} className="px-3 py-6 text-center text-muted">
                  {query.isLoading ? '加载中…' : '暂无符合条件的形态突破'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <p className="text-xs text-muted">
        买点为颈线放量突破日 (T) 的 T+1 开盘, 持有 5~10 日。
        <span className="text-foreground">形态分数</span>是形态几何质量的连续分 (0~100),
        它稳定预测后续波动率但不预测方向, 因此用于**等风险仓位** (分数高 → 仓位小)。
        「已验证」标记表示该 (形态 × 级别) 组合通过过统计检验, 但组合级 t 值逐年会翻号,
        不能单独作为决策依据。
        检验口径见 docs/PATTERN_V2_BREAKOUT_VALIDATION.md,
        分数与仓位口径见 docs/SHAPE_SCORE_POSITION_SIZING.md。
      </p>
    </div>
  )
}

export default PatternScan
