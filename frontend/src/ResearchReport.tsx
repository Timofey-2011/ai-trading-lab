import { useState } from 'react'
import { number, useApi } from './api'
import { EnsembleResearch } from './EnsembleResearch'
import { PortfolioStrategyResearch } from './PortfolioStrategyResearch'

type Portfolio = { net_cents: number; trades: number; fees_cents: number; friction_cents: number; drawdown_pct: number }
type Day = { day: string; meta: Portfolio; legacy: Portfolio; random: { median_net_cents: number }
  legacy_random?: { median_net_cents: number }
  agents: Record<string, { alone: Portfolio; without: Portfolio }> }
type Calibration = { low: number; high: number; count: number; predicted: number; observed: number; observed_ci95: [number, number] | null }
type Window = { phase: 'walk_forward' | 'holdout'; train: string[]; validation: string[]; test: string[];
  days: Day[]; entry_test: { count: number; brier: number }; entry_test_constant_brier: number;
  paired_exits: { entries: number; mean_difference_bps: number | null }; brier_change: number;
  entry_validation: { calibration: Calibration[] }; feature_shift_in_validation_sd: Record<string, number> }
type Report = { status: string; pairs: string[]; windows: Window[];
  snapshots: Record<string, { correlation_last_48_returns: (number | null)[][] }> }
const rubles = (cents: number) => `${number.format(cents / 100)} ₽`
const decimals = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 4 })
const roles: Record<string, string> = { chart: 'Графические паттерны', candles: 'Свечной анализ',
  trend: 'Тренд', momentum: 'Импульс', volume: 'Объём' }

export function ResearchReport() {
  const [model, setModel] = useState('logistic')
  const [windowIndex, setWindowIndex] = useState<number>()
  const { data, error, retry } = useApi<{ report: Report | null }>(`/research/walk-forward?model=${model}`)
  const report = data?.report
  const test = report?.windows[windowIndex ?? report.windows.length - 1]
  const date = test?.test.at(-1)
  const matrix = date && report?.snapshots[date]?.correlation_last_48_returns
  const total = (portfolio: 'meta' | 'legacy', metric: 'net_cents' | 'trades') =>
    test?.days.reduce((sum, day) => sum + day[portfolio][metric], 0) ?? 0
  return <><PortfolioStrategyResearch /><EnsembleResearch /><section className="panel portfolio">
    <div className="panel-heading"><div><h2>Walk-forward</h2><p>Исторические прогоны виртуального портфеля</p></div></div>
    <div className="day-saved">
      <label className="agent-field">Модель<select name="research_model" value={model} onChange={event => {
        setModel(event.target.value)
        setWindowIndex(undefined)
      }}><option value="logistic">Логистическая регрессия</option><option value="lightgbm">LightGBM</option></select></label>
      {report?.windows.length ? <label className="agent-field">Окно проверки<select name="research_window"
        value={windowIndex ?? report.windows.length - 1} onChange={event => setWindowIndex(Number(event.target.value))}>
        {report.windows.map((item, index) => <option value={index} key={item.test[0]}>
          {item.test.join(', ')} · {item.phase === 'holdout' ? 'независимый тест' : 'walk-forward'}
        </option>)}
      </select></label> : null}
      <button className="button" onClick={retry}>Обновить отчёт</button>
    </div>
    {!report && <p className="notice">{error ?? (data ? 'Сначала запустите evaluate_walk_forward из корня проекта.' : 'Загрузка отчёта…')}</p>}
    {report && report.status === 'running' && <p className="notice">Исследование завершило часть окон.</p>}
    {test && <>
      <p className="day-data-note muted">Обучение · {test.train[0]} — {test.train.at(-1)}.
        Валидация · {test.validation.join(', ')}.</p>
      <div className="day-stats">
        <div className="day-stat"><span>Meta-Agent после издержек</span><strong>{rubles(total('meta', 'net_cents'))}</strong><small>{total('meta', 'trades')} закрытий</small></div>
        <div className="day-stat"><span>Исходные сигналы после издержек</span><strong>{rubles(total('legacy', 'net_cents'))}</strong><small>{total('legacy', 'trades')} закрытий</small></div>
        <div className="day-stat"><span>Brier оценки входа</span><strong>{decimals.format(test.entry_test.brier)}</strong>
          <small>{test.entry_test.count} оценок · константа {decimals.format(test.entry_test_constant_brier)}</small>
          <small>Изменение с валидации · {decimals.format(test.brier_change)}</small></div>
        <div className="day-stat"><span>Адаптивный выход на тех же входах</span><strong>{test.paired_exits.mean_difference_bps === null ? '—' :
          `${decimals.format(test.paired_exits.mean_difference_bps)} б.п.`}</strong><small>{test.paired_exits.entries} входов</small></div>
      </div>
      <div className="table-scroll"><table>
        <thead><tr><th>Дата · МСК</th><th>Meta-Agent</th><th>Случайный контроль Meta-Agent</th>
          <th>Исходные сигналы</th><th>Их случайный контроль</th><th>Просадка Meta-Agent</th></tr></thead>
        <tbody>{test.days.map(day => <tr key={day.day}><td>{day.day}</td><td>{rubles(day.meta.net_cents)}</td>
          <td>{rubles(day.random.median_net_cents)}</td><td>{rubles(day.legacy.net_cents)}</td>
          <td>{day.legacy_random ? rubles(day.legacy_random.median_net_cents) : '—'}</td>
          <td>{decimals.format(day.meta.drawdown_pct)}%</td></tr>)}</tbody>
      </table></div>
      <div className="table-scroll"><table>
        <caption>Вероятности на валидации</caption>
        <thead><tr><th>Диапазон</th><th>Оценок</th><th>Средний прогноз</th><th>Наблюдаемая доля</th><th>Интервал 95%</th></tr></thead>
        <tbody>{test.entry_validation.calibration.map(row => <tr key={row.low}><td>{number.format(row.low * 100)}–{number.format(row.high * 100)}%</td>
          <td>{row.count}</td><td>{number.format(row.predicted * 100)}%</td><td>{number.format(row.observed * 100)}%</td>
          <td>{row.observed_ci95 ? `${row.observed_ci95.map(value => number.format(value * 100)).join('–')}%` : '—'}</td>
        </tr>)}</tbody>
      </table></div>
      <p className="day-data-note muted">Наибольший сдвиг средних признаков к тесту · {Object.entries(test.feature_shift_in_validation_sd)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3)
        .map(([name, value]) => `${name} ${number.format(value)} σ`).join(', ')}</p>
      <div className="table-scroll"><table>
        <thead><tr><th>Агент</th><th>Только его сигналы</th><th>Meta-Agent без его сигнала</th></tr></thead>
        <tbody>{Object.entries(roles).map(([key, title]) => <tr key={key}><td>{title}</td>
          {(['alone', 'without'] as const).map(run => <td key={run}>
            {rubles(test.days.reduce((sum, day) => sum + day.agents[key][run].net_cents, 0))}
          </td>)}</tr>)}</tbody>
      </table></div>
      {matrix && report && <div className="table-scroll"><table>
        <caption>Последние 48 доходностей · {date}</caption>
        <thead><tr><th>Пара</th>{report.pairs.map(pair => <th key={pair}>{pair}</th>)}</tr></thead>
        <tbody>{matrix.map((row, i) => <tr key={report.pairs[i]}><th>{report.pairs[i]}</th>{row.map((value, j) =>
          <td key={report.pairs[j]}>{value === null ? '—' : number.format(value)}</td>)}</tr>)}</tbody>
      </table></div>}
    </>}
  </section></>
}
