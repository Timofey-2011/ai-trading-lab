import { useState } from 'react'
import { number, useApi } from './api'
import { MonthlyRotation, type MonthlyReport } from './MonthlyRotation'
import { FivePercentReport, type FivePercentData } from './FivePercentReport'
import { IntradayEvolution, type EvolutionData } from './IntradayEvolution'
import { CoordinatorResults, type CoordinatorReport } from './CoordinatorPortfolio'

type Performance = {
  net_cents: number
  trades: number
  wins: number
  drawdown_pct: number
  fees_cents: number
  friction_cents: number
  spot_net_cents?: number
  short_net_cents?: number
  basis_cents?: number
  funding_cents?: number
  forced_closes?: number
}
type Period = {
  period_utc: [string, string]
  candidate: Performance
  stress: Performance
  ensemble?: Performance
  passive_60pct?: Performance
  passive_hedge?: Performance
  random?: { median_cents: number }
  passed: boolean
}
type Trend = { signal: 'trend' | 'pullback'; lookback: number; horizon: number }
type Carry = { lookback_days: number; hold_days: number }
type Report = {
  status: 'running' | 'completed'
  approved: boolean
  validation_passed: boolean
  candidate: Trend | Carry | null
  holdout: Period[]
  continuous_benchmark?: Pick<Period, 'period_utc' | 'candidate' | 'stress'>[]
  pairs: string[]
}
type Delivery = {
  status: 'completed'
  positive_all_test_quarters: boolean
  exit_hours_before_expiry: number
  pairs: string[]
  holdout: { expiry: string; trades: number; wins: number; forced: number; net_cents: number; stress_cents: number }[]
}
type VenueSummary = {
  net_cents: number; trades: number; days: number; active_days: number; positive_days: number
  flat_days: number; small_loss_days: number; acceptable_day_rate: number
}
type VenueComparison = {
  status: 'running' | 'completed'
  horizons_minutes: number[]
  pairs: string[]
  small_loss_cents: number
  passed_horizons_minutes?: number[]
  combined?: Record<string, { standard: Record<string, VenueSummary>; stress: Record<string, VenueSummary> }>
  windows: { dates_moscow: string[] }[]
}
type CarryCombinations = {
  weights: Record<string, Record<string, number>>
  static: Record<string, { test: { normal: Performance[]; stress: Performance[] } }>
  rotation_test: { normal: Performance; stress: Performance }
  periods_utc: { test: [string, string][] }
}
const specialistNames = {
  persistence: 'Устойчивость роста', breadth: 'Подтверждение другими парами',
  sizing: 'Размер позиции', early_exit: 'Досрочный выход',
}
type Specialist = keyof typeof specialistNames
type RotationPeriod = {
  start_utc: number; end_exclusive_utc: number; days: number
  strategy: Performance; stress: Performance; baseline: Performance; passive_net_cents: number
  without_agent: Partial<Record<Specialist, Performance>>
}
type RotationReport = {
  agents: Record<Specialist, boolean>; pairs: string[]; transfer_pairs: string[]
  primary: RotationPeriod[]; transfer: RotationPeriod[]
  primary_continuous: RotationPeriod; transfer_continuous: RotationPeriod
}

const venueLabels: Record<string, string> = {
  spot: 'Спотовый ансамбль',
  futures: 'Фьючерсный ансамбль',
  short_signals: 'Шорт при любом сигнале',
  short_timer: 'Ежечасный шорт',
}

const money = (value: number) => `${number.format(value / 100)} ₽`

export function PortfolioStrategyResearch() {
  const [strategy, setStrategy] = useState('coordinator')
  const [horizon, setHorizon] = useState(30)
  const [universe, setUniverse] = useState<'primary' | 'transfer'>('primary')
  const { data, error, retry } = useApi<{ report: Report | Delivery | VenueComparison | CarryCombinations | RotationReport | MonthlyReport | FivePercentData | EvolutionData | CoordinatorReport | null }>(
    `/research/portfolio-strategies?strategy=${strategy}`)
  const delivery = data?.report && 'positive_all_test_quarters' in data.report ? data.report : null
  const report = data?.report && 'candidate' in data.report ? data.report : null
  const venue = data?.report && 'horizons_minutes' in data.report ? data.report : null
  const combinations = data?.report && 'rotation_test' in data.report ? data.report : null
  const rotation = data?.report && 'primary_continuous' in data.report ? data.report : null
  const monthly = data?.report && 'monthly_variant' in data.report ? data.report : null
  const fivePercent = data?.report && 'target_mean_pct' in data.report ? data.report : null
  const evolution = data?.report && 'evolution_policy' in data.report ? data.report : null
  const coordinator = data?.report && 'primary_allocation' in data.report ? data.report : null
  const continuous = rotation?.[universe === 'primary' ? 'primary_continuous' : 'transfer_continuous']
  const comparison = venue?.combined?.[horizon]
  const candidate = report?.candidate
  const isCarry = strategy.startsWith('carry')
  const label = candidate && 'signal' in candidate
    ? `${candidate.signal === 'trend' ? 'Пробой по тренду' : 'Восстановление после отката'} · тренд ${candidate.lookback / 24} дн. · удержание ${candidate.horizon / 24} дн.`
    : candidate && 'hold_days' in candidate
      ? `Хедж с отбором по фандингу · оценка за ${candidate.lookback_days} дн. · удержание ${candidate.hold_days} дн.`
      : 'Постоянный спот–фьючерсный хедж'
  return <section className="panel portfolio">
    <div className="panel-heading"><div><h2>Портфель после издержек</h2>
      {report && <p>{report.status === 'running' ? 'Проверка продолжается' :
        report.approved ? 'Пройден критерий проверки на истории' : 'Критерий устойчивой прибыли не пройден'}</p>}</div></div>
    <div className="day-saved">
      <label className="agent-field">Стратегия портфеля
        <select value={strategy} onChange={event => setStrategy(event.target.value)}>
          <option value="coordinator">Основная · 90 часов с подтверждением тренда BTC</option>
          <option value="trend">Часовые трендовые сигналы</option>
          <option value="rotation-agents">Дневная ротация с агентами</option>
          <option value="monthly-rotation">Прибыль по месяцам</option>
          <option value="five-percent">Цель +5% в месяц</option>
          <option value="intraday-evolution">Внутридневные агенты и эволюция</option>
          <option value="carry">Спот и фьючерс с хеджем</option>
          <option value="carry-extended">Фандинг · более долгое удержание</option>
          <option value="delivery">Хедж срочным фьючерсом</option>
          <option value="spot-futures">Спот и фьючерсы на одинаковых днях</option>
          <option value="carry-combinations">Комбинации спот–фьючерсных хеджей</option>
        </select>
      </label>
      <button className="button" onClick={retry}>Обновить портфельный отчёт</button>
    </div>
    {!report && !delivery && !venue && !combinations && !rotation && !monthly && !fivePercent && !evolution && !coordinator &&
      <p className="notice">{error ?? (data ? 'Портфельная проверка ещё не сохранена.' : 'Загрузка проверки…')}</p>}
    {coordinator && <CoordinatorResults report={coordinator} />}
    {monthly && <MonthlyRotation report={monthly} />}
    {fivePercent && <FivePercentReport report={fivePercent} />}
    {evolution && <IntradayEvolution data={evolution} />}
    {rotation && continuous && <>
      <label className="agent-field">Набор пар
        <select value={universe} onChange={event => setUniverse(event.target.value === 'primary' ? 'primary' : 'transfer')}>
          <option value="primary">{rotation.pairs.join(', ')}</option>
          <option value="transfer">{rotation.transfer_pairs.join(', ')} · перенос</option>
        </select>
      </label>
      <p className="day-data-note muted">Связка по результатам 2021–2024 годов · {(Object.keys(specialistNames) as Specialist[])
        .filter(key => rotation.agents[key]).map(key => specialistNames[key]).join(' + ') || 'исходная ротация'}</p>
      <div className="table-scroll"><table>
        <caption>Виртуальный бюджет 2 500 ₽ на прогон · чистый результат</caption>
        <thead><tr><th>Период UTC</th><th>Связка</th><th>Исходная ротация</th><th>Пассивная корзина</th>
          <th>Связка при повышенных издержках</th><th>Закрытия</th><th>Просадка связки</th></tr></thead>
        <tbody>{[...rotation[universe], continuous].map(row => <tr key={row.days}>
          <th scope="row">{row === continuous ? 'Непрерывно · ' : ''}{new Date(row.start_utc * 1000).toISOString().slice(0, 10)}
            {' — '}{new Date((row.end_exclusive_utc - 1) * 1000).toISOString().slice(0, 10)}</th>
          <td>{money(row.strategy.net_cents)}</td><td>{money(row.baseline.net_cents)}</td>
          <td>{money(row.passive_net_cents)}</td><td>{money(row.stress.net_cents)}</td>
          <td>{row.strategy.trades}</td><td>{number.format(row.strategy.drawdown_pct)}%</td>
        </tr>)}</tbody>
      </table></div>
      {Object.entries(continuous.without_agent).map(([name, row]) =>
        <p className="day-data-note muted" key={name}>Непрерывный итог при отключении «{specialistNames[name as Specialist]}» · {money(row.net_cents)}</p>)}
    </>}
    {combinations && <div className="table-scroll"><table>
      <caption>Веса по истории 2025 года · проверка {combinations.periods_utc.test[0].join(' — ')} UTC</caption>
      <thead><tr><th>Комбинация</th><th>Итог</th><th>Стресс-тест</th><th>Январь–май отдельно</th></tr></thead>
      <tbody>{Object.entries(combinations.static).map(([name, row]) => <tr key={name}>
        <th scope="row">{Object.entries(combinations.weights[name]).filter(([, weight]) => weight > 0)
          .map(([pair, weight]) => `${pair} ${number.format(weight * 100)}%`).join(' · ')}</th>
        <td>{money(row.test.normal[0].net_cents)}</td><td>{money(row.test.stress[0].net_cents)}</td>
        <td>{money(row.test.normal[1].net_cents)}</td>
      </tr>)}
      <tr><th scope="row">Квартальный пересмотр по фандингу</th>
        <td>{money(combinations.rotation_test.normal.net_cents)}</td>
        <td>{money(combinations.rotation_test.stress.net_cents)}</td><td>—</td></tr>
      </tbody>
    </table></div>}
    {venue && <>
      <div className="day-saved">
        <label className="agent-field">Удержание позиции
          <select value={horizon} onChange={event => setHorizon(Number(event.target.value))}>
            {venue.horizons_minutes.map(minutes => <option value={minutes} key={minutes}>{minutes} мин</option>)}
          </select>
        </label>
      </div>
      <p className="day-data-note muted">{venue.pairs.join(', ')} · {venue.windows.flatMap(window => window.dates_moscow).length} дней ·
        небольшой минус до {money(venue.small_loss_cents)} за день</p>
      {comparison ? <>
        <p className="day-data-note muted">{venue.passed_horizons_minutes?.includes(horizon)
          ? 'Фьючерсный ансамбль прошёл критерий в обоих окнах' : 'Критерий для фьючерсного ансамбля не пройден'}</p>
        <div className="table-scroll"><table>
          <thead><tr><th>Правило входа</th><th>Чистый итог</th><th>Плюс или малый минус</th><th>Только прибыльные дни</th>
            <th>Дней со сделками</th><th>Итог при повышенных издержках</th></tr></thead>
          <tbody>{Object.entries(comparison.standard).map(([name, row]) => <tr key={name}>
            <th scope="row">{venueLabels[name]}</th><td>{money(row.net_cents)}</td>
            <td>{row.positive_days + row.flat_days + row.small_loss_days}/{row.days} ·
              {number.format(row.acceptable_day_rate * 100)}%</td>
            <td>{row.positive_days}/{row.days}</td><td>{row.active_days}/{row.days}</td>
            <td>{money(comparison.stress[name].net_cents)}</td>
          </tr>)}</tbody>
        </table></div>
      </> : <p className="notice">Проверка продолжается.</p>}
    </>}
    {delivery && <>
      <p className="day-data-note muted">{delivery.pairs.join(', ')} · выход за {delivery.exit_hours_before_expiry} ч до экспирации ·
        {delivery.positive_all_test_quarters ? ' плюс во всех кварталах проверки' : ' результат различается между кварталами'}</p>
      <div className="table-scroll"><table>
        <thead><tr><th>Дата экспирации · UTC</th><th>Чистый итог</th><th>Повышенные издержки</th><th>Прибыльные хеджи</th>
          <th>Принудительные закрытия</th></tr></thead>
        <tbody>{delivery.holdout.map(row => <tr key={row.expiry}>
          <th scope="row">20{row.expiry.slice(0, 2)}-{row.expiry.slice(2, 4)}-{row.expiry.slice(4, 6)}</th>
          <td>{money(row.net_cents)}</td><td>{money(row.stress_cents)}</td>
          <td>{row.trades ? `${row.wins} из ${row.trades}` : 'Нет сделок'}</td><td>{row.forced}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
    {report && <>
      <p className="day-data-note muted">{label} · {report.pairs.join(', ')} ·
        {report.validation_passed ? ' порог пройден на валидации' : ' диагностический вариант'}</p>
      {!!report.holdout.length && <div className="table-scroll"><table>
        <thead><tr><th>Отдельный период · UTC</th><th>Чистый итог</th><th>Повышенные издержки</th><th>Закрытые сделки</th>
          <th>Макс. просадка</th><th>{isCarry ? 'Пассивный хедж' : 'Голосование / случайный контроль'}</th></tr></thead>
        <tbody>{report.holdout.map(row => <tr key={row.period_utc[0]}>
          <th scope="row">{row.period_utc[0]} — {row.period_utc[1]}</th>
          <td>{money(row.candidate.net_cents)}</td><td>{money(row.stress.net_cents)}</td>
          <td>{row.candidate.trades ? `${row.candidate.wins} из ${row.candidate.trades} прибыльных` : 'Нет сделок'}</td>
          <td>{number.format(row.candidate.drawdown_pct)}%</td>
          <td>{row.passive_hedge ? money(row.passive_hedge.net_cents) :
            `${money(row.ensemble?.net_cents ?? 0)} / ${money(row.random?.median_cents ?? 0)}`}</td>
        </tr>)}</tbody>
      </table></div>}
      {isCarry && !!report.continuous_benchmark?.length && <div className="table-scroll"><table>
        <caption>Пассивный хедж без перезапуска портфеля</caption>
        <thead><tr><th>Период · UTC</th><th>Только спот</th><th>Только фьючерсный шорт</th>
          <th>Обе позиции</th><th>Стресс-тест хеджа</th><th>Выплаты фандинга</th>
          <th>Закрытые хеджи</th><th>Макс. просадка хеджа</th></tr></thead>
        <tbody>{report.continuous_benchmark.map(row => <tr key={row.period_utc[0]}>
          <th scope="row">{row.period_utc[0]} — {row.period_utc[1]}</th>
          <td>{row.candidate.spot_net_cents === undefined ? '—' : money(row.candidate.spot_net_cents)}</td>
          <td>{row.candidate.short_net_cents === undefined ? '—' : money(row.candidate.short_net_cents)}</td>
          <td>{money(row.candidate.net_cents)}</td>
          <td>{money(row.stress.net_cents)}</td><td>{money(row.candidate.funding_cents ?? 0)}</td>
          <td>{row.candidate.trades}</td><td>{number.format(row.candidate.drawdown_pct)}%</td>
        </tr>)}</tbody>
      </table></div>}
      {isCarry && !!report.holdout.length && <div className="table-scroll"><table>
        <caption>Состав результата хеджа</caption>
        <thead><tr><th>Начало периода · UTC</th><th>Фандинг</th><th>Изменение разницы цен</th>
          <th>Комиссии и исполнение</th><th>Принудительные закрытия</th></tr></thead>
        <tbody>{report.holdout.map(({ candidate: row, period_utc: period }) => <tr key={period[0]}>
          <th scope="row">{period[0]}</th><td>{money(row.funding_cents ?? 0)}</td>
          <td>{money(row.basis_cents ?? 0)}</td><td>{money(row.fees_cents + row.friction_cents)}</td>
          <td>{row.forced_closes ?? 0}</td>
        </tr>)}</tbody>
      </table></div>}
    </>}
  </section>
}
