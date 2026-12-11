/**
 * 板块价格行为 —— 逐根 K 线的突破关系标示。
 *
 * 数据源: ext-data 表 `ext_sector_price_action`
 *   (由 脚本/形态与突破/导出板块标示到TSP.py 生成)
 *
 * 判据 (Al Brooks 价格行为框架, 方法论来源
 *   external/refs/Price-action-analysis, MPL-2.0, 只读研读):
 *   突破成功 = 收盘实体越过**已确认的 swing 关键位**, 且前一根还在其下 (真穿越)
 *   突破失败 = 触及关键位但收盘收回 (长影线 —— 框架视其为失败突破的痕迹)
 *   脉络状态 = 强趋势 / 通道 / 交易区间 / 反转尝试
 *             (由 60 日效率比 + 20 日回撤深度 + 偏离 60 日均线 判定,
 *              **刻意不使用突破相关信息**, 避免与信号同义反复)
 *
 * ⚠️ 这**不是自动交易信号** —— 本仓已 13 次证伪形态类信号的自动 alpha
 *    (超额全部 ≈ 0)。本页用于**辅助选股**: 快速定位 + 结构化证据链。
 *
 * 与「形态扫描」页 (ext_pattern_scan) 的区别:
 *   形态扫描 = **个股**的颈线放量突破 (几何形态)
 *   本页     = **板块指数**的突破关系 (价格行为), 覆盖 705 个板块, 状态可比
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, TrendingDown, TrendingUp } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'

const TABLE_ID = 'ext_sector_price_action'

type Row = Record<string, any>

/** 脉络状态配色: 强趋势/通道偏多, 交易区间/反转尝试中性偏谨慎 */
const CONTEXT_CLASS: Record<string, string> = {
  强趋势: 'text-bull',
  通道: 'text-bull/80',
  交易区间: 'text-muted',
  反转尝试: 'text-bear/80',
}

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

function pct(v: unknown): string {
  const n = num(v)
  if (!Number.isFinite(n)) return '—'
  return `${(n * 100).toFixed(2)}%`
}

export function SectorPriceAction() {
  const [kind, setKind] = useState<'成功' | '失败'>('成功')
  const [dim, setDim] = useState<string>('all')
  const [onlyFollow, setOnlyFollow] = useState(false)
  const [minQuality, setMinQuality] = useState(0)

  const query = useQuery({
    queryKey: QK.extDataRows(TABLE_ID, undefined, 5000),
    queryFn: () => api.extDataRows(TABLE_ID, { limit: 5000 }),
  })

  const rows = useMemo<Row[]>(() => {
    const data = query.data as unknown as { rows?: Row[] } | undefined
    return data?.rows ?? []
  }, [query.data])

  // 只保留最新信号日 —— 这是"今日快照"语义
  const latestDay = useMemo(() => {
    if (!rows.length) return ''
    return String(rows[0]['信号日'] ?? '')
  }, [rows])

  const dayRows = useMemo(
    () => rows.filter((r) => String(r['信号日'] ?? '') === latestDay),
    [rows, latestDay],
  )

  const filtered = useMemo(() => {
    return dayRows
      .filter((r) => {
        if (kind === '成功' && r['信号类型'] !== '突破成功') return false
        if (kind === '失败' && r['信号类型'] !== '突破失败') return false
        if (dim !== 'all' && String(r['维度'] ?? '') !== dim) return false
        if (onlyFollow && r['跟进确认'] !== true) return false
        if (num(r['信号K质量']) < minQuality) return false
        return true
      })
      .sort((a, b) => {
        // 跟进确认优先, 再按信号K质量
        const fa = a['跟进确认'] === true ? 1 : 0
        const fb = b['跟进确认'] === true ? 1 : 0
        if (fa !== fb) return fb - fa
        return num(b['信号K质量']) - num(a['信号K质量'])
      })
  }, [dayRows, kind, dim, onlyFollow, minQuality])

  const okCount = dayRows.filter((r) => r['信号类型'] === '突破成功').length
  const failCount = dayRows.filter((r) => r['信号类型'] === '突破失败').length
  const okRatio = okCount / Math.max(okCount + failCount, 1)

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle
          icon={TrendingUp}
          title="板块价格行为"
          hint="逐根K线突破关系 · 辅助选股"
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
            onClick={() => setKind('成功')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 px-3 text-xs',
              kind === '成功' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <TrendingUp className="h-3.5 w-3.5 text-bull" />
            突破成功
            <span className="tabular-nums">{okCount}</span>
          </button>
          <button
            type="button"
            onClick={() => setKind('失败')}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 border-l border-border px-3 text-xs',
              kind === '失败' ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
            )}
          >
            <TrendingDown className="h-3.5 w-3.5 text-bear" />
            突破失败
            <span className="tabular-nums">{failCount}</span>
          </button>
        </div>

        <select
          value={dim}
          onChange={(e) => setDim(e.target.value)}
          className="h-8 rounded-btn bg-elevated px-2 text-xs text-secondary"
        >
          <option value="all">全部维度</option>
          <option value="industry">行业</option>
          <option value="cn_concept">概念</option>
        </select>

        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={onlyFollow}
            onChange={(e) => setOnlyFollow(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          仅跟进确认
        </label>

        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          质量 ≥
          <input
            type="number"
            value={minQuality}
            min={0}
            max={1}
            step={0.05}
            onChange={(e) => setMinQuality(Number(e.target.value) || 0)}
            className="w-12 bg-transparent text-right tabular-nums outline-none"
          />
        </label>

        <span className="text-xs text-muted">
          信号日 {latestDay || '—'} · 显示 {filtered.length} 条
        </span>
      </div>

      {/* 今日图景提示: 成功占比 vs 历史常态 (43%) */}
      <div
        className={cn(
          'rounded-md border px-3 py-2 text-xs',
          okRatio < 0.2
            ? 'border-bear/40 bg-bear/5 text-bear'
            : okRatio > 0.7
              ? 'border-bull/40 bg-bull/5 text-bull'
              : 'border-border bg-elevated/40 text-muted',
        )}
      >
        今日突破成功占比 {(okRatio * 100).toFixed(0)}%
        {okRatio < 0.2
          ? ' —— 远低于历史常态 (43%), 今日是突破集体失败的日子'
          : okRatio > 0.7
            ? ' —— 远高于历史常态 (43%), 今日是突破集体成功的日子'
            : ' —— 与历史常态 (43%) 接近, 无异常'}
      </div>

      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-elevated/60 text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left font-medium">板块</th>
              <th className="px-3 py-2 text-left font-medium">维度</th>
              <th className="px-3 py-2 text-left font-medium">方向</th>
              <th className="px-3 py-2 text-left font-medium">脉络</th>
              <th className="px-3 py-2 text-right font-medium">收盘</th>
              <th className="px-3 py-2 text-right font-medium">关键位</th>
              <th className="px-3 py-2 text-right font-medium">距关键位</th>
              <th className="px-3 py-2 text-right font-medium">质量</th>
              <th className="px-3 py-2 text-left font-medium">跟进</th>
              <th className="px-3 py-2 text-right font-medium">成分股</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r, i) => {
              const isLong = String(r['方向'] ?? '').includes('多头')
              const ctx = String(r['脉络状态'] ?? '')
              return (
                <tr key={`${r['symbol']}-${r['信号日']}-${i}`} className="border-t border-border">
                  <td className="px-3 py-1.5 font-medium">{String(r['name'] ?? r['symbol'])}</td>
                  <td className="px-3 py-1.5 text-xs text-muted">
                    {r['维度'] === 'industry' ? '行业' : '概念'}
                  </td>
                  <td className={cn('px-3 py-1.5 text-xs', isLong ? 'text-bull' : 'text-bear')}>
                    {String(r['方向'] ?? '')}
                  </td>
                  <td className={cn('px-3 py-1.5 text-xs', CONTEXT_CLASS[ctx] ?? 'text-muted')}>
                    {ctx}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {num(r['收盘']).toLocaleString('zh-CN', { maximumFractionDigits: 1 })}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {r['关键位'] == null
                      ? '—'
                      : num(r['关键位']).toLocaleString('zh-CN', { maximumFractionDigits: 1 })}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-1.5 text-right tabular-nums',
                      num(r['距关键位']) >= 0 ? 'text-bull' : 'text-bear',
                    )}
                  >
                    {pct(r['距关键位'])}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {num(r['信号K质量']).toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-xs">
                    {r['跟进确认'] === true ? (
                      <span className="text-bull">已确认</span>
                    ) : (
                      <span className="text-muted">—</span>
                    )}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-muted">
                    {num(r['成分股数'])}
                  </td>
                </tr>
              )
            })}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={10} className="px-3 py-6 text-center text-xs text-muted">
                  {query.isLoading ? '加载中…' : '当前筛选条件下无信号'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <p className="text-xs leading-relaxed text-muted">
        ⚠️ 本页是**辅助工具**, 不是自动交易信号。本仓已 13 次证伪形态类信号的自动 alpha
        (相对等权全市场基准的超额全部 ≈ 0), 因此这里**不给买卖建议**, 只提供:
        哪个板块在突破 / 突破失败、处于什么市场脉络、关键位在哪、证据是否完整。
        脉络状态刻意只用与突破无关的数据判定, 避免与信号同义反复。
        方法论: Al Brooks 价格行为框架 (MPL-2.0, 只读研读)。
      </p>
    </div>
  )
}
