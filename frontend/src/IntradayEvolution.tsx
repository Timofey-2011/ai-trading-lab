import { useState } from 'react'
import { number } from './api'

type Summary = { months: number; mean_pct: number; worst_pct: number; at_target: number }
type Replay = { summary: Summary; trades: number; mean_cost_pct: number }
type Study = Record<string, { normal: Replay; stress: Replay }>
type Universe = 'primary' | 'transfer' | 'confirmation_test'
export type EvolutionData = {
  evolution_policy: { review: number }; random_policy: { review: number }; pairs: string[]
  transfer_pairs: string[]; extra_pairs: string[]; population: number; generations: number
  primary: Study; transfer: Study; confirmation_test: Study
  weekly_reference: Record<'normal' | 'stress', { summary: Summary }>
  test: [string, string]
}
const labels: Record<string, string> = {
  evolution: 'Эволюционный поиск', random: 'Случайный поиск', equal: 'Равные веса',
  confirmed: 'Два подтверждения', without_trend_weight: 'Без медленного тренда',
  without_fast_weight: 'Без быстрого тренда', without_pullback_weight: 'Без отката',
  without_volume_weight: 'Без сигнала объёма', without_breadth: 'Без согласия рынка',
}
const pct = (value: number) => number.format(value) + '%'

export function IntradayEvolution({ data }: { data: EvolutionData }) {
  const [universe, setUniverse] = useState<Universe>('primary')
  const study = data[universe]
  return <>
    <label className="agent-field">Набор пар
      <select value={universe} onChange={event => setUniverse(event.target.value as Universe)}>
        <option value="primary">{data.pairs.join(', ')}</option>
        <option value="transfer">{data.transfer_pairs.join(', ')} · перенос</option>
        <option value="confirmation_test">{data.extra_pairs.join(', ')} · проверка подтверждения</option>
      </select>
    </label>
    <p className="day-data-note muted">{data.population * data.generations} конфигурации на каждый способ поиска ·
      {' '}проверка {data.test.join(' — ')} UTC · новый бюджет 2 500 виртуальных ₽ в начале месяца</p>
    <div className="table-scroll"><table>
      <caption>Доходность всего портфеля после издержек</caption>
      <thead><tr><th>Правило</th><th>Среднее за месяц</th><th>При стрессе</th><th>Худший месяц</th>
        <th>Месяцы от +5%</th><th>Закрытия</th><th>Издержки в среднем за месяц</th></tr></thead>
      <tbody>{Object.entries(study).map(([key, { normal, stress }]) => <tr key={key}>
        <th scope="row">{labels[key] ?? ('Та же связка · пересмотр раз в ' + key.slice(7, -1) + ' ч')}</th>
        <td>{pct(normal.summary.mean_pct)}</td><td>{pct(stress.summary.mean_pct)}</td>
        <td>{pct(normal.summary.worst_pct)}</td><td>{normal.summary.at_target} из {normal.summary.months}</td>
        <td>{normal.trades}</td><td>{pct(normal.mean_cost_pct)}</td>
      </tr>)}</tbody>
    </table></div>
    {universe === 'primary' && <p className="day-data-note muted">Прежнее недельное правило за те же месяцы ·
      {' '}{pct(data.weekly_reference.normal.summary.mean_pct)} в среднем · худший месяц {pct(data.weekly_reference.normal.summary.worst_pct)}</p>}
  </>
}
