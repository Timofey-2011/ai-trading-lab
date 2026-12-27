import { number } from './api'

type Summary = {
  months: number; mean_pct: number; geometric_pct: number; median_pct: number; worst_pct: number
  positive: number; at_target: number
}
type Result = { summary: Summary; series: { month: string; return_pct: number; net_cents: number }[] }
const labels = {
  selected: 'Выбранный портфель', previous: 'Прежний спот', hedge: 'Хедж спот и фьючерс',
  directional: 'Общее направление', relative: 'Разница между монетами', mixed: 'Смешанный портфель',
}
type Key = keyof typeof labels
export type FivePercentData = {
  target_mean_pct: number; budget_cents: number; test_period_utc: string[]; mean_target_met: boolean
  comparison: Record<Key, string>; selection: unknown[]; mean_ci95_pct: number[]
  test: Record<'normal' | 'stress', { portfolios: Record<Key, Result> }>
}
const pct = (n: number) => number.format(n) + '%'

export function FivePercentReport({ report }: { report: FivePercentData }) {
  const normal = report.test.normal.portfolios
  const stress = report.test.stress.portfolios
  const rows = (Object.keys(labels) as Key[]).filter(key => key === 'selected' || report.comparison[key] !== report.comparison.selected)
  const match = (Object.keys(labels) as Key[]).find(key => key !== 'selected' && report.comparison[key] === report.comparison.selected)
  return <>
    <p className="day-data-note muted">{report.mean_target_met ? 'Цель достигнута в симуляции' : 'Среднее ниже цели'} ·
      {' '}{report.selection.length} портфельных вариантов · {number.format(report.budget_cents / 100)} виртуальных ₽ в начале месяца</p>
    <div className="table-scroll"><table>
      <caption>Полные месяцы UTC · {report.test_period_utc.join(' — ')}</caption>
      <thead><tr><th>Портфель</th><th>Среднее</th><th>Среднее при стрессе</th><th>Медиана</th>
        <th>Месяцы от +{pct(report.target_mean_pct)}</th><th>В плюсе</th><th>Худший месяц</th></tr></thead>
      <tbody>{rows.map(key => {
        const s = normal[key].summary
        return <tr key={key}><th scope="row">{labels[key]}{key === 'selected' && match ? ' · ' + labels[match] : ''}</th>
          <td>{pct(s.mean_pct)}</td><td>{pct(stress[key].summary.mean_pct)}</td><td>{pct(s.median_pct)}</td>
          <td>{s.at_target} из {s.months}</td><td>{s.positive} из {s.months}</td><td>{pct(s.worst_pct)}</td></tr>
      })}</tbody>
    </table></div>
    <details><summary>Месяцы выбранного портфеля</summary><div className="table-scroll"><table>
      <thead><tr><th>Месяц UTC</th><th>Чистый итог</th><th>Доходность</th><th>Повышенные издержки</th></tr></thead>
      <tbody>{normal.selected.series.map((r, i) => <tr key={r.month}><th scope="row">{r.month}</th>
        <td>{number.format(r.net_cents / 100)} ₽</td><td>{pct(r.return_pct)}</td><td>{pct(stress.selected.series[i].return_pct)}</td></tr>)}</tbody>
    </table></div></details>
  </>
}
