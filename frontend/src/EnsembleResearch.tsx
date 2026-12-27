import { useState } from 'react'
import { number, useApi } from './api'

type Summary = {
  trades: number
  wins: number
  win_rate: number | null
  net_cents: number
  gross_cents: number
}
type RandomControl = { runs: number; net_median_cents: number }
type ModelSummary = { top_5: Summary; top_10: Summary; top_20: Summary; edge: Summary }
type Window = {
  phase: 'walk_forward' | 'holdout'
  candidate: string
  validation_passed: boolean
  test_passed: boolean
  test_dates: string[]
  observed_book_spread_bps?: number[] | null
  test: { legacy: Summary; legacy_random: RandomControl; candidate_random: RandomControl;
    top_10_random: RandomControl; candidate_stress: Summary }
    & Record<string, Summary | RandomControl | ModelSummary>
}
type Report = {
  status: 'running' | 'completed'
  approved: boolean
  edge_bps: number
  windows: Window[]
  snapshots: Record<string, { book_covered: number; possible: number }>
}

const models: Record<string, string> = {
  votes: 'Голоса и ADX',
  context: 'Контекст рынка',
  votes_context: 'Голоса и контекст',
  votes_context_flow: 'Голоса, контекст и поток сделок',
  without_patterns: 'Контекст и поток без паттернов',
  merged_votes: 'Объединённые коррелирующие голоса',
  lightgbm: 'LightGBM',
  book: 'Голоса, контекст, поток и стакан',
}
const rubles = (value: number) => `${number.format(value / 100)} ₽`
const results = (metrics: Summary) => metrics.win_rate === null ? 'Нет сделок' :
  `${metrics.wins}/${metrics.trades} · ${number.format(metrics.win_rate * 100)}%`

export function EnsembleResearch() {
  const [dataset, setDataset] = useState('candles')
  const [windowIndex, setWindowIndex] = useState<number>()
  const { data, error, retry } = useApi<{ report: Report | null }>(`/research/ensemble?dataset=${dataset}`)
  const report = data?.report
  const selected = report?.windows[windowIndex ?? report.windows.length - 1]
  const model = selected?.test[selected.candidate]
  const candidate = model && 'top_10' in model ? model : undefined
  const modelRows = Object.entries(selected?.test ?? {}).flatMap(([name, value]) =>
    'top_10' in value ? [{ name, metrics: value }] : [])
  const coverage = selected?.test_dates.reduce((total, date) => {
    const snapshot = report?.snapshots[date]
    return snapshot ? [total[0] + snapshot.book_covered, total[1] + snapshot.possible] : total
  }, [0, 0])
  const rows = selected && candidate ? [
    { title: 'Обычное голосование', metrics: selected.test.legacy, random: selected.test.legacy_random },
    { title: 'Верхние 10% по порогу обучения', metrics: candidate.top_10,
      random: selected.test.top_10_random },
    { title: `Порог +${report?.edge_bps} б.п. после издержек`, metrics: candidate.edge,
      random: selected.test.candidate_random },
    { title: 'Тот же порог при повышенных издержках', metrics: selected.test.candidate_stress },
  ] : []
  return <section className="panel portfolio">
    <div className="panel-heading"><div><h2>Проверка входов ансамбля</h2>
      {report && <p>{report.status === 'running' ? 'Показаны завершённые окна' :
        report.approved ? 'Критерии допуска пройдены' : 'Критерии допуска не пройдены'}</p>}</div></div>
    <div className="day-saved">
      <label className="agent-field">Данные проверки<select value={dataset} onChange={event => {
        setDataset(event.target.value)
        setWindowIndex(undefined)
      }}><option value="candles">Свечи и поток сделок</option><option value="book">Исторический стакан</option></select></label>
      {!!report?.windows.length && <label className="agent-field">Период оценки
        <select value={windowIndex ?? report.windows.length - 1} onChange={event => setWindowIndex(Number(event.target.value))}>
          {report.windows.map((window, index) => <option key={window.test_dates[0]} value={index}>
            {window.test_dates[0]} — {window.test_dates.at(-1)} · {window.phase === 'holdout' ? 'финальная проверка' : 'walk-forward'}
          </option>)}
        </select></label>}
      <button className="button" onClick={retry}>Обновить проверку</button>
    </div>
    {!report && <p className="notice">{error ?? (data ? 'Проверка для этих данных ещё не сохранена.' : 'Загрузка проверки…')}</p>}
    {selected && <>
      <p className="day-data-note muted">{selected.test_dates.length} торговых дней · {models[selected.candidate]} ·
        {selected.validation_passed ? ' порог прошёл валидацию' : ' диагностический вариант'} ·
        {selected.test_passed ? ' критерии окна пройдены' : ' критерии окна не пройдены'}</p>
      {dataset === 'book' && coverage && <p className="day-data-note muted">
        Доступный стакан на момент решения · {number.format(coverage[0])} из {number.format(coverage[1])} наблюдений
        {selected.observed_book_spread_bps &&
          ` · медиана спреда ${number.format(selected.observed_book_spread_bps[0])} б.п., 90-й перцентиль ${number.format(selected.observed_book_spread_bps[1])} б.п.`}
      </p>}
      <div className="table-scroll"><table>
        <thead><tr><th>Правило входа</th><th>Прибыльные сделки</th><th>До издержек</th>
          <th>После издержек</th><th>Случайный контроль</th></tr></thead>
        <tbody>{rows.map(({ title, metrics, random }) => <tr key={title}>
          <th scope="row">{title}</th>
          <td>{results(metrics)}</td>
          <td>{rubles(metrics.gross_cents)}</td><td>{rubles(metrics.net_cents)}</td>
          <td>{random ? rubles(random.net_median_cents) : '—'}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="table-scroll"><table>
        <caption>Сравнение моделей после издержек</caption>
        <thead><tr><th>Признаки</th><th>Верхние 5%</th><th>Верхние 10%</th><th>Верхние 20%</th>
          <th>Прогноз от +{report?.edge_bps} б.п.</th></tr></thead>
        <tbody>{modelRows.map(({ name, metrics }) => <tr key={name}>
          <th scope="row">{models[name]}</th>
          {(['top_5', 'top_10', 'top_20', 'edge'] as const).map(key =>
            <td key={key}>{rubles(metrics[key].net_cents)} · {results(metrics[key])}</td>)}
        </tr>)}</tbody>
      </table></div>
    </>}
  </section>
}
