import { useState } from 'react'
import { number, useApi } from './api'

type Summary = {
  months: number
  compounded_pct: number
  annualized_pct: number
  month_end_drawdown_pct: number
}
type Month = { month: string; return_pct: number; trend_weight: number; invested_share: number }
type Allocation = {
  full: Summary
  years: Record<string, Summary>
  monthly: Month[]
  synthetic_bear?: { median_pct: number; worst_pct: number; negative_years: number }
}
type DirectionMetrics = { trend: { count: number; models: { asset: { accuracy: number }; asset_and_flow: { accuracy: number } } } }
type FlowDiagnostic = {
  mode: string; status: 'shadow' | 'unavailable'; archive_holdout?: DirectionMetrics;
  virtual_group_1?: DirectionMetrics; virtual_group_2?: DirectionMetrics;
}
export type CoordinatorReport = {
  primary_allocation: { mode: 'coordinator_auxiliary_breakout' | 'coordinator_context_range_trend' | 'coordinator_similar_trades_context_trend' | 'coordinator_similar_trades_context' | 'coordinator_similar_trades_both' | 'coordinator_similar_trades' | 'coordinator_range_filter' | 'coordinator_adaptive_short' | 'coordinator_filtered_trend';
    comparison: 'coordinator_context_range_trend' | 'coordinator_similar_trades_context_trend' | 'coordinator_similar_trades_context' | 'coordinator_similar_trades_both' | 'coordinator_similar_trades' | 'coordinator_range_filter' | 'coordinator_adaptive_short' | 'coordinator_filtered_trend' | 'coordinator_filtered_90h'; selected_share: number; label?: string;
    reserve_share: number; reserve_after_negative_months: number; pairs: string[] }
  coordinator_filtered_trend: Allocation
  coordinator_adaptive_short: Allocation
  coordinator_similar_trades: Allocation
  coordinator_similar_trades_both: Allocation
  coordinator_similar_trades_context: Allocation
  coordinator_similar_trades_context_trend: Allocation
  coordinator_context_range_trend: Allocation
  coordinator_auxiliary_breakout: Allocation
  coordinator_range_filter: Allocation
  coordinator_filtered_90h: Allocation
  coordinator_defensive: Allocation
  coordinator_hybrid: Allocation
  forecast_diagnostics?: { trend_hourly_flow?: FlowDiagnostic }
}

const change = (value: number) => `${value > 0 ? '+' : ''}${number.format(value)}%`
const share = (value: number) => `${number.format(value * 100)}%`

export function CoordinatorResults({ report }: { report: CoordinatorReport }) {
  const { primary_allocation: settings } = report
  const primary = report[settings.mode]
  const control = report[settings.comparison]
  const comparisonLabel = settings.comparison === 'coordinator_context_range_trend' ? 'Прежний основной режим' : settings.comparison === 'coordinator_similar_trades_context_trend' ? 'Прежний контекстный тренд' : settings.comparison === 'coordinator_similar_trades' ? 'Аналоги тренда' : settings.comparison === 'coordinator_range_filter' ? 'С фильтром боковика' : settings.comparison === 'coordinator_adaptive_short' ? 'Прежний 72/144' : 'Режим сравнения'
  const [selectedYear, setSelectedYear] = useState('')
  const years = Object.keys(primary.years)
  const visibleYear = years.includes(selectedYear) ? selectedYear : (years.at(-1) ?? '')
  const controlMonths = new Map(control.monthly.map(row => [row.month, row]))
  const flow = report.forecast_diagnostics?.trend_hourly_flow
  const accuracyRows = [
    { label: 'История 2025–2026', sample: flow?.archive_holdout },
    { label: 'Виртуальная группа 1', sample: flow?.virtual_group_1 },
    { label: 'Виртуальная группа 2', sample: flow?.virtual_group_2 },
  ]
  return <>
    <p className="day-data-note">
      {settings.pairs.join(' · ')} · При сигнале координатора выбранный агент получает {share(settings.selected_share)}.
      После {settings.reserve_after_negative_months} убыточных месяцев подряд в режиме 60/40 резерв на следующий месяц
      составляет {share(settings.reserve_share)} бюджета.
      После резких движений фильтр пропускает отдельные входы. Новые сделки на пробой ставятся на паузу
      при просадке расчётного портфеля от 3% за семь дней.
      Трендовый лонг пропускается при 12-часовом развороте BTC и слабом недельном тренде.
      {settings.mode === 'coordinator_range_filter' && ' Прогноз боковика блокирует новые входы, направленные против него.'}
      {settings.mode === 'coordinator_similar_trades' && ' Оценка завершённых аналогов используется для трендового агента.'}
      {settings.mode === 'coordinator_similar_trades_both' && ' Оценка 20 завершённых аналогов применяется к обоим агентам с отдельной проверкой доверия к прогнозам.'}
      {settings.mode === 'coordinator_context_range_trend' && ' Трендовые виртуальные входы проходят совместную проверку контекстным и диапазонным прогнозами.'}
      {settings.mode === 'coordinator_auxiliary_breakout' && ' Пробойные виртуальные сигналы дополнительно оцениваются вспомогательной моделью движения отдельных монет.'}
    </p>
    {flow?.status === 'shadow' && <div className="table-scroll"><table>
      <caption>Дополнительный прогноз трендового агента (параллельная оценка)</caption>
      <thead><tr><th>Выборка</th><th>Наблюдения</th><th>Базовый прогноз</th><th>С потоком сделок</th></tr></thead>
      <tbody>{accuracyRows.map(({ label, sample }) => sample && <tr key={label}>
        <th scope="row">{label}</th><td>{sample.trend.count}</td>
        <td>{share(sample.trend.models.asset.accuracy)}</td>
        <td>{share(sample.trend.models.asset_and_flow.accuracy)}</td>
      </tr>)}</tbody>
    </table><p className="day-data-note muted">Оценка направления через час. Виртуальные исполнения основного портфеля используют прежние правила.</p></div>}
    <div className="table-scroll"><table>
      <caption>Исторические результаты при повышенных издержках</caption>
      <thead><tr><th>Год</th><th>Месяцы</th><th>Основной</th><th>{comparisonLabel}</th></tr></thead>
      <tbody>{years.map(year => {
        const row = primary.years[year]
        return <tr key={year}><th scope="row">{year}{row.months < 12 && ' · неполный'}</th><td>{row.months}</td>
          <td>{change(row.compounded_pct)}</td><td>{change(control.years[year].compounded_pct)}</td></tr>
      })}
      <tr><th scope="row">За весь период</th><td>{primary.full.months}</td>
        <td>{change(primary.full.compounded_pct)}</td><td>{change(control.full.compounded_pct)}</td></tr>
      <tr><th scope="row">Годовой эквивалент</th><td>—</td>
        <td>{change(primary.full.annualized_pct)}</td><td>{change(control.full.annualized_pct)}</td></tr>
      <tr><th scope="row">Просадка по итогам месяцев</th><td>—</td>
        <td>{number.format(primary.full.month_end_drawdown_pct)}%</td><td>{number.format(control.full.month_end_drawdown_pct)}%</td></tr>
      </tbody>
    </table></div>
    <label className="agent-field">Год помесячного отчёта
      <select value={visibleYear} onChange={event => setSelectedYear(event.target.value)}>
        {years.map(year => <option key={year} value={year}>{year}</option>)}
      </select>
    </label>
    <div className="table-scroll"><table>
      <thead><tr><th>Месяц UTC</th><th>Основной</th><th>{comparisonLabel}</th><th>Доля тренда</th><th>Бюджет в работе</th></tr></thead>
      <tbody>{primary.monthly.filter(row => row.month.startsWith(visibleYear)).map(row => {
        const previous = controlMonths.get(row.month)
        return <tr key={row.month}><th scope="row">{row.month}</th><td>{change(row.return_pct)}</td>
          <td>{previous ? change(previous.return_pct) : '—'}</td>
          <td>{share(row.trend_weight)}</td><td>{share(row.invested_share)}</td></tr>
      })}</tbody>
    </table></div>
    {primary.synthetic_bear && <p className="day-data-note muted">Искусственный медвежий стресс-тест · {primary.synthetic_bear.negative_years} из 12
      {' '}годов в минусе · медиана {change(primary.synthetic_bear.median_pct)} · худший год {change(primary.synthetic_bear.worst_pct)}.</p>}
  </>
}

export function CoordinatorPortfolio({ embedded = false }: { embedded?: boolean }) {
  const { data, error, retry } = useApi<{ report: CoordinatorReport | null }>('/research/portfolio-strategies?strategy=coordinator')
  const report = data?.report
  const Container = embedded ? 'div' : 'section'
  return <Container className={embedded ? undefined : 'panel portfolio'}>
    <div className="panel-heading">
      {!embedded && <div><h2>{report?.primary_allocation.label ?? 'Основная стратегия координатора'}</h2>
        <p>Портфельный прогон виртуальной стратегии</p></div>}
      <button className="button" onClick={retry}>Обновить отчёт</button></div>
    {report?.primary_allocation ? <CoordinatorResults report={report} /> :
      <p className="notice">{error ?? (data ? 'Портфельный отчёт ещё не сформирован.' : 'Загрузка отчёта…')}</p>}
  </Container>
}
