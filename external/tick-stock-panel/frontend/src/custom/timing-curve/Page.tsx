/**
 * 大盘择时曲线 —— 交互版。
 *
 * 数据源: ext-data 表 `ext_timing_curve`
 *   (由 脚本/形态与突破/画择时曲线.py 生成)
 *
 * 四层结构 (对应交易员看择时的顺序):
 *   ① 沪深300 + 250日均线 + 市场周期背景 (趋势市/震荡市/过渡期)
 *   ② 择时信号 (均线 / ML / 最终仓位)
 *   ③ 净值对比 (纯股票腿 / S38定稿 / 等权全市场基准)
 *   ④ 回撤 (含 -10% 约束线)
 *
 * ⚠️ 信号均为 **T+1 生效**。S38定稿: 年化 +9.18% / 回撤 -14.10% / 夏普 1.00。
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import * as echarts from 'echarts'
import type { EChartsOption } from 'echarts'
import { RefreshCw } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { cn } from '@/lib/cn'
import { SectionTitle } from '@/components/dashboard/shared'

const TABLE_ID = 'ext_timing_curve'
const LIMIT = 3000

type Row = Record<string, any>

const REGIME_COLOR: Record<string, string> = {
  趋势市: '#2E7D32',
  震荡市: '#F9A825',
  过渡期: '#BDBDBD',
}

function num(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : 0
}

export function TimingCurve() {
  const [range, setRange] = useState<'all' | '3y' | '1y'>('all')
  const [showBench, setShowBench] = useState(true)

  const query = useQuery({
    queryKey: QK.extDataRows(TABLE_ID, undefined, LIMIT),
    queryFn: () =>
      api.extDataRows(TABLE_ID, {
        limit: LIMIT,
        columns: ['日期', '沪深300', '250日均线', '市场周期', '均线信号', 'ML信号',
          '最终仓位', '净值_纯股票腿', '净值_S38定稿', '净值_等权基准',
          '回撤_纯股票腿', '回撤_S38定稿'],
      }),
  })

  const rows = useMemo<Row[]>(() => {
    const data = query.data as unknown as { rows?: Row[] } | undefined
    return (data?.rows ?? []).slice().sort(
      (a, b) => String(a['日期']).localeCompare(String(b['日期'])),
    )
  }, [query.data])

  const sliced = useMemo(() => {
    if (range === 'all' || rows.length === 0) return rows
    const n = range === '3y' ? 750 : 250
    return rows.slice(-n)
  }, [rows, range])

  const stats = useMemo(() => {
    if (sliced.length === 0) return null
    const last = sliced[sliced.length - 1]
    const navS = num(last['净值_S38定稿'])
    const navB = num(last['净值_纯股票腿'])
    const navM = num(last['净值_等权基准'])
    const posDays = sliced.filter((r) => num(r['最终仓位']) > 0).length
    return {
      navS, navB, navM,
      posRatio: posDays / sliced.length,
      from: String(sliced[0]['日期']),
      to: String(last['日期']),
    }
  }, [sliced])

  const option = useMemo(() => {
    const dates = sliced.map((r) => String(r['日期']))
    const idx = sliced.map((r) => num(r['沪深300']))
    const ma = sliced.map((r) => num(r['250日均线']))
    const regimes = sliced.map((r) => String(r['市场周期']))
    const pos = sliced.map((r) => num(r['最终仓位']))
    const navS = sliced.map((r) => num(r['净值_S38定稿']))
    const navB = sliced.map((r) => num(r['净值_纯股票腿']))
    const navM = sliced.map((r) => num(r['净值_等权基准']))
    const ddS = sliced.map((r) => num(r['回撤_S38定稿']))
    const ddB = sliced.map((r) => num(r['回撤_纯股票腿']))

    // 周期背景 (用 markArea 逐段标注)
    const markAreas: any[] = []
    let start = 0
    for (let i = 1; i <= regimes.length; i++) {
      if (i === regimes.length || regimes[i] !== regimes[start]) {
        markAreas.push([
          { xAxis: dates[start] },
          { xAxis: dates[Math.min(i, regimes.length - 1)] },
        ])
        start = i
      }
    }

    const grid = [
      { left: 58, right: 20, top: 34, height: 132 },
      { left: 58, right: 20, top: 186, height: 58 },
      { left: 58, right: 20, top: 268, height: 118 },
      { left: 58, right: 20, top: 410, height: 66 },
    ]

    return {
      backgroundColor: 'transparent',
      animation: false,
      axisPointer: { link: [{ xAxisIndex: 'all' }] },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#1A1F2A',
        borderColor: '#2A3140',
        textStyle: { color: '#CFD8DC', fontSize: 11 },
        formatter: (params: any) => {
          const arr = Array.isArray(params) ? params : [params]
          if (arr.length === 0) return ''
          const i = arr[0].dataIndex
          const r = sliced[i]
          if (!r) return ''
          const reg = String(r['市场周期'])
          const regCol = REGIME_COLOR[reg] ?? '#999'
          return [
            `<b>${r['日期']}</b>`,
            `<span style="color:${regCol}">●</span> 周期: <b>${reg}</b>`,
            `沪深300: ${num(r['沪深300']).toFixed(1)}`,
            `均线信号: ${num(r['均线信号']) ? '持股' : '空仓'}`,
            `ML信号: ${num(r['ML信号']) ? '持股' : '空仓'}`,
            `最终仓位: <b>${num(r['最终仓位']) ? '100%' : '0%'}</b>`,
            `净值 S38: ${num(r['净值_S38定稿']).toFixed(3)}`,
            `净值 纯腿: ${num(r['净值_纯股票腿']).toFixed(3)}`,
          ].join('<br/>')
        },
      },
      legend: {
        top: 4, left: 58, textStyle: { color: '#9AA4B2', fontSize: 11 },
        itemWidth: 14, itemHeight: 8,
      },
      grid,
      xAxis: [
        { type: 'category', data: dates, gridIndex: 0, axisLabel: { show: false },
          axisLine: { lineStyle: { color: '#2A3140' } } },
        { type: 'category', data: dates, gridIndex: 1, axisLabel: { show: false },
          axisLine: { lineStyle: { color: '#2A3140' } } },
        { type: 'category', data: dates, gridIndex: 2, axisLabel: { show: false },
          axisLine: { lineStyle: { color: '#2A3140' } } },
        { type: 'category', data: dates, gridIndex: 3,
          axisLabel: { color: '#9AA4B2', fontSize: 10 },
          axisLine: { lineStyle: { color: '#2A3140' } } },
      ],
      yAxis: [
        { type: 'value', gridIndex: 0, scale: true, axisLabel: { color: '#9AA4B2', fontSize: 10 },
          splitLine: { lineStyle: { color: '#2A3140', opacity: 0.5 } },
          axisLine: { show: false } },
        { type: 'value', gridIndex: 1, min: 0, max: 1, show: false,
          splitLine: { show: false }, axisLine: { show: false } },
        { type: 'value', gridIndex: 2, scale: true, log: true,
          axisLabel: { color: '#9AA4B2', fontSize: 10 },
          splitLine: { lineStyle: { color: '#2A3140', opacity: 0.5 } },
          axisLine: { show: false } },
        { type: 'value', gridIndex: 3, max: 0, axisLabel: { color: '#9AA4B2', fontSize: 10 },
          splitLine: { lineStyle: { color: '#2A3140', opacity: 0.5 } },
          axisLine: { show: false } },
      ],
      series: [
        // ① 大盘 + 均线
        {
          name: '沪深300', type: 'line', data: idx, xAxisIndex: 0, yAxisIndex: 0,
          lineStyle: { color: '#4FC3F7', width: 1.4 }, showSymbol: false,
          markArea: {
            silent: true,
            data: markAreas.map((area) => ({
              itemStyle: { color: REGIME_COLOR[regimes[0]] ?? '#888', opacity: 0.1 },
              ...area,
            })),
          },
        },
        {
          name: '250日均线', type: 'line', data: ma, xAxisIndex: 0, yAxisIndex: 0,
          lineStyle: { color: '#FFB74D', width: 1, type: 'dashed' }, showSymbol: false,
        },
        // ② 仓位 (用阶梯线 + 面积)
        {
          name: '最终仓位', type: 'line', data: pos, xAxisIndex: 1, yAxisIndex: 1,
          step: 'middle', lineStyle: { color: '#66BB6A', width: 1.4 },
          areaStyle: { color: '#66BB6A', opacity: 0.28 }, showSymbol: false,
        },
        // ③ 净值
        {
          name: 'S38定稿', type: 'line', data: navS, xAxisIndex: 2, yAxisIndex: 2,
          lineStyle: { color: '#66BB6A', width: 1.8 }, showSymbol: false,
        },
        {
          name: '纯股票腿(不择时)', type: 'line', data: navB, xAxisIndex: 2, yAxisIndex: 2,
          lineStyle: { color: '#78909C', width: 1.2 }, showSymbol: false,
        },
        ...(showBench ? [{
          name: '等权全市场基准', type: 'line', data: navM, xAxisIndex: 2, yAxisIndex: 2,
          lineStyle: { color: '#EF5350', width: 1, type: 'dashed' }, showSymbol: false,
        }] : []),
        // ④ 回撤
        {
          name: '回撤(S38)', type: 'line', data: ddS, xAxisIndex: 3, yAxisIndex: 3,
          lineStyle: { color: '#66BB6A', width: 1.2 },
          areaStyle: { color: '#66BB6A', opacity: 0.25 }, showSymbol: false,
          markLine: {
            silent: true, symbol: 'none',
            data: [{ yAxis: -0.1, label: { formatter: '约束 -10%', color: '#EF5350', fontSize: 10 },
              lineStyle: { color: '#EF5350', type: 'dotted', width: 1 } }],
          },
        },
        {
          name: '回撤(纯股票腿)', type: 'line', data: ddB, xAxisIndex: 3, yAxisIndex: 3,
          lineStyle: { color: '#78909C', width: 1 }, showSymbol: false,
        },
      ],
    } as EChartsOption
  }, [sliced, showBench])

  // ECharts 生命周期
  const [chartEl, setChartEl] = useState<HTMLDivElement | null>(null)
  useMemo(() => {
    if (!chartEl) return
    const inst = echarts.getInstanceByDom(chartEl) ?? echarts.init(chartEl, undefined, {
      renderer: 'canvas',
    })
    inst.setOption(option, true)
    const onResize = () => inst.resize()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [chartEl, option])

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between gap-3">
        <SectionTitle icon={RefreshCw} title="大盘择时曲线" hint="S38 定稿 · 择时信号与净值回撤" />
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
          {([['all', '全部'], ['3y', '近3年'], ['1y', '近1年']] as const).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => setRange(k)}
              className={cn(
                'inline-flex h-8 items-center px-3 text-xs',
                range === k ? 'bg-elevated text-foreground' : 'text-muted hover:text-foreground',
              )}
            >
              {lbl}
            </button>
          ))}
        </div>
        <label className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-elevated px-2.5 text-xs text-secondary">
          <input
            type="checkbox"
            checked={showBench}
            onChange={(e) => setShowBench(e.target.checked)}
            className="h-3.5 w-3.5 accent-accent"
          />
          显示等权基准
        </label>
        {stats && (
          <span className="text-xs text-muted">
            {stats.from} ~ {stats.to} · 持股 { (stats.posRatio * 100).toFixed(0) }% 的交易日 ·
            净值 S38 <span className="text-bull">{stats.navS.toFixed(2)}</span> ·
            纯腿 {stats.navB.toFixed(2)} ·
            基准 {stats.navM.toFixed(2)}
          </span>
        )}
      </div>

      {/* 周期图例 */}
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        {Object.entries(REGIME_COLOR).map(([k, v]) => (
          <span key={k} className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: v }} />
            {k}
          </span>
        ))}
        <span className="text-muted/70">市场周期（效率比 + 回调深度 + 方向一致性判定，最小持仓期20日平滑）</span>
      </div>

      <div ref={setChartEl} className="h-[500px] w-full" />

      <p className="text-xs leading-relaxed text-muted">
        信号均为 <span className="text-foreground">T+1 生效</span>。
        仓位规则: 趋势市 → 均线 ∪ ML；震荡市 → 均线；过渡期 → 空仓。
        S38定稿 年化 <span className="text-foreground">+9.18%</span> / 回撤{' '}
        <span className="text-foreground">-14.10%</span> / 夏普{' '}
        <span className="text-foreground">1.00</span>，
        纯股票腿（不择时）为 +6.56% / -37.86% / 0.44。
        选股层为 低波0.75 + 动量0.50（月调仓前20只等权，T+1开盘，涨跌停约束），
        择时层为 沪深300 周期分类 + 250日均线 + 4指数 LightGBM OR投票。
      </p>
    </div>
  )
}

export default TimingCurve
