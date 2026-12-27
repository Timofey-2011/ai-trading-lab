import { useState } from 'react'
import { number } from './api'

const labels = {
  strategy: 'Месячное правило', baseline: 'Прежняя связка',
  signal_only: 'Новый сигнал без выхода по цели', goal_only: 'Прежний сигнал с выходом по цели',
  stress: 'Месячное · повышенные издержки', baseline_stress: 'Прежняя · повышенные издержки',
  passive: 'Пассивная корзина',
}
type SeriesKey = keyof typeof labels
type Mode = 'monthly_start' | 'continuous'
type Summary = {
  months: number; positive: number; flat: number; mean_pct: number
  median_pct: number; worst_pct: number; at_least_two_pct: number
}
type Month = { month: string; return_pct: number; net_cents: number }
type Comparison = { summary: Record<SeriesKey, Summary>; series: Record<SeriesKey, Month[]> }
export type MonthlyReport = {
  monthly_variant: { momentum_days: number; review_days: number; monthly_goal_pct: number | null }
  primary: Record<Mode, Comparison>; transfer: Record<Mode, Comparison>; pairs: string[]; transfer_pairs: string[]
}

const pct = (value: number) => number.format(value) + '%'

export function MonthlyRotation({ report }: { report: MonthlyReport }) {
  const [universe, setUniverse] = useState<'primary' | 'transfer'>('primary')
  const [mode, setMode] = useState<Mode>('monthly_start')
  const { summary, series } = report[universe][mode]
  const rule = report.monthly_variant
  return <>
    <div className="day-saved">
      <label className="agent-field">Набор пар
        <select value={universe} onChange={e => setUniverse(e.target.value === 'primary' ? 'primary' : 'transfer')}>
          <option value="primary">{report.pairs.join(', ')}</option>
          <option value="transfer">{report.transfer_pairs.join(', ')} · перенос</option>
        </select>
      </label>
      <label className="agent-field">Бюджет
        <select value={mode} onChange={e => setMode(e.target.value === 'continuous' ? 'continuous' : 'monthly_start')}>
          <option value="monthly_start">Новый старт с 2 500 ₽ каждый месяц</option>
          <option value="continuous">Единый портфель с переносом позиции</option>
        </select>
      </label>
    </div>
    <p className="day-data-note muted">Импульс за {rule.momentum_days} дн. · пересмотр раз в {rule.review_days} дн.
      {rule.monthly_goal_pct !== null && <> · выход на следующем открытии после достижения +{pct(rule.monthly_goal_pct)} за месяц</>}</p>
    <div className="table-scroll"><table>
      <caption>Полные месяцы UTC · прибыль после издержек</caption>
      <thead><tr><th>Правило</th><th>Месяцы в плюсе</th><th>Нулевые</th><th>От +2%</th>
        <th>Среднее</th><th>Медиана</th><th>Худший</th></tr></thead>
      <tbody>{(Object.keys(labels) as SeriesKey[]).map(key => {
        const row = summary[key]
        return <tr key={key}><th scope="row">{labels[key]}</th><td>{row.positive} из {row.months}</td><td>{row.flat}</td>
          <td>{row.at_least_two_pct}</td><td>{pct(row.mean_pct)}</td><td>{pct(row.median_pct)}</td><td>{pct(row.worst_pct)}</td></tr>
      })}</tbody>
    </table></div>
    <details><summary>Посмотреть каждый месяц</summary><div className="table-scroll"><table>
      <thead><tr><th>Месяц UTC</th><th>Месячное правило</th><th>Прежняя связка</th><th>Месячный итог, ₽</th></tr></thead>
      <tbody>{series.strategy.map((row, i) => <tr key={row.month}><th scope="row">{row.month}</th>
        <td>{pct(row.return_pct)}</td><td>{pct(series.baseline[i].return_pct)}</td><td>{number.format(row.net_cents / 100)}</td></tr>)}</tbody>
    </table></div></details>
  </>
}
