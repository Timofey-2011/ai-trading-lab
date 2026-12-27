import { Activity, CirclePause, Play, SkipForward } from 'lucide-react'
import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react'
import { api, ApiError, number, priceNumber, timestamp, useApi, type Candle } from './api'
import { AgentsPage } from './Agents'
import { Chart } from './Chart'

const ResearchReport = lazy(() => import('./ResearchReport').then(module => ({ default: module.ResearchReport })))

type PatternVote = { id: string; name: string; direction: 'up' | 'down'; category: 'chart' | 'candle';
  age: number; weight: number; examples: number }
type Vote = { up: number; down: number; vote: string; withheld?: string; taker_sell_share?: number | null;
  specialists: { name: string; vote: string; note: string }[];
  patterns?: PatternVote[] }
type Order = { pair: string; side: 'buy' | 'sell'; limit?: number; decision_at: number; reason: string }
type Fill = Order & { at: number; amount: number; fee: number; price: number; result: number | null
  reference_price?: number; friction?: number }
type RLAction = 'ensemble' | 'timer' | 'exit_only' | 'wait'
type DayEvent = { cursor: number; at: number; votes: Record<string, Vote>; fills: Fill[]; orders: Order[]; equity: number
  rl?: { action: RLAction | null; explored: boolean; reward_bps: number | null } }
type EntryPolicy = 'entry_rebound' | 'entry_continuation' | 'entry_breakout'
type ExitPolicy = 'adaptive' | 'ensemble' | 'ensemble_strict' | 'timer' | 'cautious' | 'frozen' | 'patterns_equal' | 'patterns_weighted'
  | 'exit_timer_12' | 'exit_profit_or_cut' | 'rl' | 'rl_frozen' | 'rl_flow' | 'rl_flow_frozen' | EntryPolicy
type Setup = { day: string; budget: number; interval: '5m' | '15m'; count: number; pairs: string[]; excluded: Record<string, string>; cached: string[]; source: string
  exit_policy?: ExitPolicy; rl_source_id?: number; rl_pass?: number; rl_previous_net?: number;
  spread_bps?: number; slippage_bps?: number }
type View = {
  id: number; cursor: number; setup: Setup; pair: string; bars: Candle[]; events: DayEvent[]
  state: { cash: number; equity: number; fees: number; friction?: number; max_drawdown_pct?: number;
    positions: Record<string, { cost: number; value: number }>; orders: Order[]; fills?: Fill[];
    exit_stats?: { correct: number; wrong: number; ties: number; updates: number; overrides: number;
      override_correct: number; override_wrong: number }
    rl_stats?: { version: number; states: number; updates: number; day_updates: number } }
}
type Saved = Setup & { id: number; cursor: number }
type Depth = { source: string; observed_ms: number; spread_bps: number; age_ms: number;
  bid_depth_10bps_usdt: number; ask_depth_10bps_usdt: number;
  bids: [number, number][]; asks: [number, number][] }
const initialPairs = 'BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT ADAUSDT'
const labels: Record<string, string> = { up: 'Вверх', down: 'Вниз', skip: 'Пропуск', buy: 'Купить', sell: 'Продать' }
const exitLabels: Record<ExitPolicy, string> = {
  ensemble: 'Ансамбль и таймер', ensemble_strict: 'Ансамбль с порогом в 3 голоса',
  timer: 'Только таймер', adaptive: 'Обучаемый агент',
  cautious: 'Обучаемый агент с порогом', frozen: 'Агент без обучения',
  patterns_equal: 'Паттерны с равными весами', patterns_weighted: 'Паттерны с обучаемыми весами',
  entry_rebound: 'Отскок после снижения', entry_continuation: 'Продолжение после паузы',
  entry_breakout: 'Выход из бокового диапазона',
  exit_timer_12: 'Ансамбль с выходом через 12 свечей',
  exit_profit_or_cut: 'Ансамбль с фиксацией прибыли и ограничением убытка',
  rl: 'RL · обучение с подкреплением',
  rl_frozen: 'RL · проверка сохранённой политики',
  rl_flow: 'RL · таймер 60 мин и поток продаж',
  rl_flow_frozen: 'RL · проверка политики с потоком продаж',
}
const flowPolicies = ['rl_flow', 'rl_flow_frozen']
const trainingPolicies = ['rl', 'rl_flow']
const frozenPolicies = ['rl_frozen', 'rl_flow_frozen']
const actionLabels: Record<RLAction, string> = {
  ensemble: 'Входы и выходы ансамбля',
  timer: 'Входы ансамбля, выход по таймеру',
  exit_only: 'Только выходы ансамбля',
  wait: 'Ожидание',
}
const msTime = new Intl.DateTimeFormat('ru-RU', { timeZone: 'Europe/Moscow', hour: '2-digit', minute: '2-digit' })
const money = (value: number) => `${number.format(value / 100)} ₽`
const post = (body: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
const errorText = (error: unknown) => error instanceof ApiError ? error.message : 'Не удалось связаться с лабораторией.'

export function AgentWorkspace() {
  const [mode, setMode] = useState<'day' | 'single' | 'research'>('day')
  return <>
    <div className="source-toolbar" role="group" aria-label="Режим эксперимента">
      <button className="button" aria-pressed={mode === 'day'} onClick={() => setMode('day')}>Торговый день</button>
      <button className="button" aria-pressed={mode === 'single'} onClick={() => setMode('single')}>Одна пара</button>
      <button className="button" aria-pressed={mode === 'research'} onClick={() => setMode('research')}>Исследования</button>
    </div>
    {mode === 'day' ? <DayTerminal /> : mode === 'single' ? <AgentsPage /> :
      <Suspense fallback={<p className="notice">Загрузка исследований…</p>}><ResearchReport /></Suspense>}
  </>
}

function DayTerminal() {
  const saved = useApi<Saved[]>('/market-days')
  const [view, setView] = useState<View>()
  const [speed, setSpeed] = useState(300)
  const [playing, setPlaying] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [strategy, setStrategy] = useState<ExitPolicy>('ensemble')
  const retryKey = useRef<{ key: string; id: string } | null>(null)
  const busyRef = useRef(false)
  const [yesterday] = useState(() => new Date(Date.now() - 21 * 3600000).toISOString().slice(0, 10))
  const [date, setDate] = useState(yesterday)
  const [interval, setInterval] = useState<Setup['interval']>('5m')
  const done = !!view && view.cursor === view.setup.count
  const withFlow = flowPolicies.includes(strategy)
  const frozen = frozenPolicies.includes(strategy)
  const rlSources = saved.data?.filter(item => item.exit_policy === (withFlow ? 'rl_flow' : 'rl') && item.cursor === item.count
    && item.day < date && item.interval === interval) ?? []

  async function load(url: string, init?: RequestInit) {
    if (busyRef.current) return
    busyRef.current = true
    setBusy(true)
    setError('')
    try {
      const state = await api<View>(url, init)
      setView(state)
      if (state.cursor === state.setup.count) {
        setPlaying(false)
        if (trainingPolicies.includes(state.setup.exit_policy ?? '') && url.endsWith('/step')) saved.retry()
      }
      return state
    } catch (error) {
      setError(errorText(error))
      setPlaying(false)
      if (error instanceof ApiError && error.status === 409 && view && url.endsWith('/step')) {
        try { setView(await api<View>(`/market-days/${view.id}?pair=${encodeURIComponent(view.pair)}`)) } catch { /* Keep current view. */ }
      }
    } finally {
      busyRef.current = false
      setBusy(false)
    }
  }

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const amount = String(form.get('budget')).trim().replace(',', '.')
    if (!/^\d{1,9}(\.\d{1,2})?$/.test(amount) || +amount < 1 || +amount > 100_000_000) {
      setError('Введите бюджет от 1 ₽ до 100 000 000 ₽ с точностью до копейки.')
      return
    }
    const pairs = String(form.get('pairs')).trim().toUpperCase().split(/[\s,]+/).filter(Boolean)
    if (pairs.length < 2 || pairs.length > 8 || new Set(pairs).size !== pairs.length) {
      setError('Укажите от двух до восьми разных пар.')
      return
    }
    const rlSource = Number(form.get('rl_source_id'))
    const spread = Number(form.get('spread_bps'))
    const slippage = Number(form.get('slippage_bps'))
    const body = { day: date, interval, budget: Math.round(+amount * 100),
      exit_policy: strategy, pairs, ...(rlSource ? { rl_source_id: rlSource } : {}),
      ...(spread ? { spread_bps: spread } : {}), ...(slippage ? { slippage_bps: slippage } : {}) }
    await startExperiment('/market-days', body)
  }

  async function startExperiment(route: string, body: object) {
    if (busyRef.current) return
    const key = JSON.stringify([route, body])
    if (retryKey.current?.key !== key) retryKey.current = { key, id: crypto.randomUUID() }
    setPlaying(false)
    const state = await load(route, post({ ...body, request_id: retryKey.current.id }))
    if (state) {
      retryKey.current = null
      saved.retry()
      setPlaying(true)
    }
  }

  function step() {
    if (view && !done) void load(`/market-days/${view.id}/step`, post({ cursor: view.cursor, pair: view.pair }))
  }

  useEffect(() => {
    if (!playing || !view || busy || done) return
    const seconds = view.setup.interval === '5m' ? 300 : 900
    const timer = setTimeout(step, Math.max(100, seconds * 1000 / speed))
    return () => clearTimeout(timer)
  }, [playing, view, busy, done, speed])

  useEffect(() => {
    if (!view && saved.data?.length) void load(`/market-days/${saved.data[0].id}`)
  }, [saved.data])

  const latest = view?.events[0]
  const focusVotes = view && latest?.votes[view.pair]
  const exits = view?.state.exit_stats
  const rl = view?.state.rl_stats
  const scored = exits ? exits.correct + exits.wrong : 0
  const resolved = scored + (exits?.ties ?? 0)
  const scoredOverrides = exits ? exits.override_correct + exits.override_wrong : 0
  const learning = view?.setup.exit_policy && ['adaptive', 'cautious', 'patterns_equal', 'patterns_weighted'].includes(view.setup.exit_policy)
  const fills = view?.state.fills ? [...view.state.fills].reverse() : view?.events.flatMap(event => [...event.fills].reverse()) ?? []
  const entryOnly = view?.setup.exit_policy?.startsWith('entry_')
  const portfolioExperiment = view?.setup.exit_policy?.startsWith('exit_')
  const closed = entryOnly || portfolioExperiment || rl ? fills.filter(fill => fill.side === 'sell') : []
  const profitable = closed.filter(fill => (fill.result ?? 0) > 0).length
  const tradePrecision = closed.length ? `${number.format(100 * profitable / closed.length)}% · ${profitable}/${closed.length}` :
    'Пока нет закрытых сделок'
  return <div className="day-terminal">
    <section className="panel day-config">
      <div className="panel-heading"><div><h2>Запустить торговый день</h2><p>Исторические свечи Binance Spot · отдельный виртуальный бюджет</p></div></div>
      <form className="day-form" onSubmit={start}>
        <label className="agent-field">Дата · МСК<input name="day" type="date" value={date} onChange={event => setDate(event.target.value)} max={yesterday} required /></label>
        <label className="agent-field">Бюджет, виртуальные ₽<input name="budget" defaultValue="1000" inputMode="decimal" required /></label>
        <label className="agent-field">Свечи<select name="interval" value={interval} onChange={event => setInterval(event.target.value as Setup['interval'])}><option value="5m">5 минут</option><option value="15m" disabled={withFlow}>15 минут</option></select></label>
        <label className="agent-field">Спред, б.п.<input name="spread_bps" type="number" defaultValue="0" min="0" max="100" step="1" required /></label>
        <label className="agent-field">Проскальзывание на сторону, б.п.<input name="slippage_bps" type="number" defaultValue="0" min="0" max="100" step="1" required /></label>
        <label className="agent-field">Стратегия эксперимента<select name="exit_policy" value={strategy} onChange={event => setStrategy(event.target.value as ExitPolicy)}>
          {Object.entries(exitLabels).map(([key, label]) => <option value={key} key={key}
            disabled={interval !== '5m' && flowPolicies.includes(key)}>{label}</option>)}
        </select></label>
        {(trainingPolicies.includes(strategy) || frozen) && <label className="agent-field">День обучения
          <select key={`${strategy}:${date}:${interval}`} name="rl_source_id" required={frozen} defaultValue="">
            <option value="" disabled={frozen}>{!frozen ? 'Начать с нуля' :
              rlSources.length ? 'Выберите день обучения' : 'Нет подходящих завершённых дней'}</option>
            {rlSources.map(item => <option value={item.id} key={item.id}>{item.day} · №{item.id} · {item.pairs.join(', ')}</option>)}
          </select>
        </label>}
        <label className="agent-field day-pairs">Пары для отбора<input name="pairs" defaultValue={initialPairs} maxLength={240} required /></label>
        <button className="button primary" disabled={busy}>{busy && !view ? 'Загрузка рынка…' : 'Запустить эксперимент'}</button>
      </form>
      <div className="day-saved">
        <label className="agent-field">Сохранённые дни<select value={view?.id ?? ''} disabled={busy} onChange={event => {
          setPlaying(false)
          if (event.target.value) void load(`/market-days/${event.target.value}`)
        }}>
          <option value="" disabled>Выберите день</option>
          {view && !saved.data?.some(item => item.id === view.id) && <option value={view.id}>№{view.id} · {view.setup.day}</option>}
          {saved.data?.map(item => <option key={item.id} value={item.id}>№{item.id} · {item.day} · {view?.id === item.id ? view.cursor : item.cursor}/{item.count}
            {item.rl_pass ? ` · проход ${item.rl_pass}` : ''}</option>)}
        </select></label>
        {(error || saved.error) && <span className="feed-warning" role="alert">{error || saved.error}</span>}
      </div>
    </section>
    {view && <>
      <div className="day-stats">
        <Stat label="Капитал" value={money(view.state.equity)} />
        <Stat label="Свободно" value={money(view.state.cash)} />
        <Stat label="Результат дня" value={money(view.state.equity - view.setup.budget)} />
        <Stat label="Комиссии" value={money(view.state.fees)} />
        {!!(view.setup.spread_bps || view.setup.slippage_bps) &&
          <Stat label="Спред и проскальзывание" value={money(view.state.friction ?? 0)} />}
        {view.state.max_drawdown_pct !== undefined &&
          <Stat label="Макс. просадка" value={`${number.format(view.state.max_drawdown_pct)}%`} />}
      </div>
      {rl && view.setup.exit_policy && <section className="panel day-specialists">
        <div className="panel-heading"><div><h2>{exitLabels[view.setup.exit_policy]}</h2>
          <p>Q-learning · {view.setup.rl_pass ? `повторное обучение, проход ${view.setup.rl_pass}` : 'награда по изменению капитала'}
            {view.setup.rl_source_id && ` · источник таблицы №${view.setup.rl_source_id}`}</p></div>
          {done && trainingPolicies.includes(view.setup.exit_policy) && <button className="button" disabled={busy}
            onClick={() => void startExperiment(`/market-days/${view.id}/repeat`, {})}>Повторить обучение</button>}
        </div>
        <div className="day-stats">
          <Stat label="Последнее действие" value={latest?.rl?.action ? actionLabels[latest.rl.action] :
            done ? 'День завершён' : 'Ожидание свечи'} />
          <Stat label="Награда за предыдущий шаг" value={latest?.rl?.reward_bps == null ? '—' :
            `${number.format(latest.rl.reward_bps)} б.п.`} />
          <Stat label="Обновления за день" value={number.format(rl.day_updates)} />
          <Stat label="Изученные состояния" value={number.format(rl.states)} />
          <Stat label="Прибыльные сделки" value={tradePrecision} />
          {view.setup.rl_previous_net !== undefined &&
            <Stat label="Итог предыдущего прохода" value={money(view.setup.rl_previous_net)} />}
          {done && view.setup.rl_previous_net !== undefined &&
            <Stat label="Разница с предыдущим" value={money(view.state.equity - view.setup.budget - view.setup.rl_previous_net)} />}
        </div>
        {latest?.rl?.explored && <p className="day-data-note muted">Действие выбрано для исследования.</p>}
      </section>}
      {exits && view.setup.exit_policy && <section className="panel day-specialists">
        <div className="panel-heading"><div><h2>{exitLabels[view.setup.exit_policy]}</h2>
          <p>Оценка решений о выходе · ближайшее открытие или ожидание ещё трёх свечей</p></div></div>
        <div className="day-stats">
          <Stat label="Правильные решения" value={scored ? `${number.format(100 * exits.correct / scored)}% · ${exits.correct}/${scored}` : 'Ожидание исходов'} />
          <Stat label="Равные исходы" value={number.format(exits.ties)} />
          {learning && <Stat label="Обновления по ошибкам" value={number.format(exits.updates)} />}
          {learning && resolved > 0 && <Stat label="Изменены решения ансамбля" value={`${number.format(100 * exits.overrides / resolved)}% · ${exits.overrides}/${resolved}`} />}
          {learning && scoredOverrides > 0 && <Stat label="Правильные изменения" value={`${number.format(100 * exits.override_correct / scoredOverrides)}% · ${exits.override_correct}/${scoredOverrides}`} />}
        </div>
      </section>}
      {(entryOnly || portfolioExperiment) && view.setup.exit_policy && <section className="panel day-specialists">
        <div className="panel-heading"><div><h2>{exitLabels[view.setup.exit_policy]}</h2>
          <p>{view.setup.exit_policy === 'exit_profit_or_cut'
            ? 'Выход при прибыли после комиссий, при убытке от 0,5% после шести свечей или по таймеру на 12 свечей.'
            : 'Позиция закрывается через 12 свечей. Результат сделки учитывает обе комиссии.'}</p></div></div>
        <div className="day-stats">
          <Stat label="Прибыльные сделки" value={tradePrecision} />
        </div>
      </section>}
      <div className="day-grid">
        <section className="panel day-watch">
          <div className="panel-heading"><div><h2>Рынок</h2><p>{view.setup.pairs.length} пар · сравнение сигналов</p></div></div>
          {view.setup.pairs.map(pair => {
            const signal = latest?.votes[pair]
            return <button key={pair} className="day-ticker" disabled={busy} aria-pressed={view.pair === pair}
              onClick={() => void load(`/market-days/${view.id}?pair=${encodeURIComponent(pair)}`)}>
              <strong>{pair.replace(/USDT$/, '/USDT')}</strong>
              <small className={signal?.vote === 'up' ? 'gain' : signal?.vote === 'down' ? 'loss' : 'muted'}>
                {signal ? entryOnly ? signal.vote === 'up' ? 'Кандидат на вход' : 'Пропуск' :
                  `${labels[signal.vote]} · ${signal.up}:${signal.down}${signal.withheld ? ' · малый перевес' : ''}` : 'Ожидание'}
              </small>
            </button>
          })}
          {Object.entries(view.setup.excluded).map(([pair, reason]) => <p className="day-data-note feed-warning" key={pair}>{pair} · {reason}</p>)}
          {!!view.setup.cached.length && <p className="day-data-note muted">Из кеша · {view.setup.cached.join(', ')}</p>}
        </section>
        <section className="panel day-chart">
          <div className="panel-heading"><div><h2>{view.pair.replace(/USDT$/, '/USDT')}</h2><p>{view.setup.day} · {view.setup.interval === '5m' ? '5' : '15'} мин · Binance Spot</p></div>
            <span className="pill live-feed">{done ? 'Завершён' : playing ? 'Воспроизведение' : 'Пауза'}</span></div>
          <div className="day-controls">
            <button className="button primary" disabled={done} onClick={() => setPlaying(value => !value)}>
              {playing ? <CirclePause size={15} /> : <Play size={15} />}{done ? 'День завершён' : playing ? 'Пауза' : 'Продолжить'}
            </button>
            <button className="button" disabled={busy || playing || done} onClick={step}><SkipForward size={15} /> Свеча</button>
            <label className="agent-field">Темп<select value={speed} onChange={event => setSpeed(Number(event.target.value))}>
              {[1, 60, 300, 1500].map(rate => <option value={rate} key={rate}>{rate}×</option>)}
            </select></label>
            <span className="muted text-xs" role="status">{view.cursor}/{view.setup.count}{latest && ` · ${msTime.format(latest.at * 1000)} МСК`}</span>
          </div>
          {view.bars.length ? <Chart key={`${view.id}:${view.pair}`} bars={view.bars} symbol={view.pair} /> :
            <div className="replay-placeholder muted"><Activity size={26} /><span>График откроется после первой свечи.</span></div>}
          <div className="chart-footer"><span>Время графика UTC</span><a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">График от TradingView</a></div>
        </section>
        <section className="panel day-orders">
          <div className="panel-heading"><div><h2>{entryOnly || rl ? 'Решения стратегии' : 'Решения ансамбля'}</h2><p>Исполнение на следующем открытии</p></div></div>
          {view.state.orders.length ? <ul>{view.state.orders.map(order => <li key={order.pair}>
            <strong className={order.side === 'buy' ? 'gain' : 'loss'}>{labels[order.side]} {order.pair}</strong>
            <small>{order.limit !== undefined ? `${money(order.limit)} · ` : ''}{order.reason}</small>
          </li>)}</ul> : <p className="day-data-note muted">Заявок на следующее открытие нет.</p>}
          <h3>Открытые позиции</h3>
          {Object.entries(view.state.positions).length ? <ul>{Object.entries(view.state.positions).map(([pair, position]) => <li key={pair}>
            <strong>{pair} · {money(position.value)}</strong><small>Потрачено при входе · {money(position.cost)}</small>
          </li>)}</ul> : <p className="day-data-note muted">Пока пусто.</p>}
        </section>
      </div>
      {focusVotes && <section className="panel day-specialists"><div className="panel-heading"><div><h2>Сигналы по {view.pair}</h2><p>На последней закрытой свече</p></div></div>
        {focusVotes.taker_sell_share !== undefined && <p className="day-data-note muted">
          Доля продаж по инициативе продавцов за три свечи · {focusVotes.taker_sell_share === null ? '—' :
            `${number.format(100 * focusVotes.taker_sell_share)}%`} · порог досрочного выхода 57,5%
        </p>}
        <div className="day-stats">{focusVotes.specialists.map(item => <div className="day-stat" key={item.name}>
          <span>{item.name}</span><strong>{labels[item.vote]}</strong><small>{item.note}</small>
        </div>)}</div>
      </section>}
      {focusVotes?.patterns && <section className="panel portfolio">
        <div className="panel-heading"><div><h2>Голоса отдельных паттернов</h2><p>Подтверждения за последние три свечи</p></div></div>
        {focusVotes.patterns.length ? <div className="table-scroll"><table>
          <thead><tr><th>Паттерн</th><th>Голос</th><th>Свечей назад</th><th>Вес</th>
            {view.setup.exit_policy === 'patterns_weighted' && <th>Оценённых сигналов</th>}</tr></thead>
          <tbody>{focusVotes.patterns.map(hit => <tr key={hit.id}>
            <td>{hit.name} · {hit.category === 'chart' ? 'График' : 'Свечи'}</td>
            <td>{labels[hit.direction]}</td><td>{hit.age}</td><td>{number.format(hit.weight)}</td>
            {view.setup.exit_policy === 'patterns_weighted' && <td>{hit.examples}</td>}
          </tr>)}</tbody>
        </table></div> : <p className="notice">Свежих направленных паттернов нет.</p>}
      </section>}
      {latest && <HistoricalDepth pair={view.pair} at={latest.at} />}
      <section className="panel portfolio">
        <div className="panel-heading"><div><h2>Журнал виртуальных исполнений</h2><p>{fills.length} исполнений · МСК</p></div></div>
        {fills.length ? <div className="table-scroll"><table><thead><tr><th>Время</th><th>Пара</th><th>Сторона</th><th>Цена USDT</th>
          <th>Сумма</th><th>Комиссия</th><th>Результат</th><th>Основание</th></tr></thead><tbody>
          {fills.map(fill => <tr key={`${fill.at}:${fill.pair}:${fill.side}`}><td>{msTime.format(fill.at * 1000)}</td><td>{fill.pair}</td>
            <td>{labels[fill.side]}</td><td title={fill.reference_price === undefined ? undefined :
              `Открытие ${priceNumber.format(fill.reference_price)} USDT · модель издержек ${money(fill.friction ?? 0)}`}>
              {priceNumber.format(fill.price)}</td><td>{money(fill.amount)}</td><td>{money(fill.fee)}</td>
            <td>{fill.result === null ? '—' : money(fill.result)}</td><td>{fill.reason}</td></tr>)}
        </tbody></table></div> : <p className="notice">Исполнений пока нет.</p>}
      </section>
    </>}
  </div>
}

function Stat({ label, value }: { label: string; value: string }) {
  return <div className="day-stat"><span>{label}</span><strong>{value}</strong></div>
}

function HistoricalDepth({ pair, at }: { pair: string; at: number }) {
  const [open, setOpen] = useState(false)
  const { data, error } = useApi<{ snapshot: Depth | null }>(open
    ? `/research/depth/${encodeURIComponent(pair)}?at_ms=${at * 1000}` : null)
  const depth = data?.snapshot
  return <details className="panel portfolio" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary className="day-data-note">Исторический стакан · {pair}</summary>
    {open && (depth ? <>
      <p className="day-data-note muted">{depth.source} · {timestamp.format(depth.observed_ms)} UTC ·
        { ` до закрытия ${number.format(depth.age_ms / 1000)} с`}</p>
      <div className="day-stats">
        <Stat label="Спред" value={`${number.format(depth.spread_bps)} б.п.`} />
        <Stat label="Bid в пределах 10 б.п." value={`${number.format(depth.bid_depth_10bps_usdt)} USDT`} />
        <Stat label="Ask в пределах 10 б.п." value={`${number.format(depth.ask_depth_10bps_usdt)} USDT`} />
      </div>
      <div className="table-scroll"><table><thead><tr><th>Bid USDT</th><th>Объём</th><th>Ask USDT</th><th>Объём</th></tr></thead>
        <tbody>{Array.from({ length: Math.min(5, Math.max(depth.bids.length, depth.asks.length)) }, (_, index) =>
          <tr key={index}>{[depth.bids[index], depth.asks[index]].map((level, side) =>
            <Level key={side} level={level} />)}</tr>)}</tbody>
      </table></div>
    </> : <p className="day-data-note muted">{error ?? (data ? 'В архиве нет снимка за последнюю минуту.' : 'Загрузка снимка…')}</p>)}
  </details>
}

function Level({ level }: { level?: [number, number] }) {
  return <><td>{level ? priceNumber.format(level[0]) : '—'}</td><td>{level ? priceNumber.format(level[1]) : '—'}</td></>
}
