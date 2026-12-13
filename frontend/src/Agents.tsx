import { useEffect, useRef, useState, type FormEvent } from 'react'
import { api, ApiError, number, priceNumber, timestamp, useApi } from './api'

type Fill = { side: string; fee: number; at: number; asset: string; price: number; units: string; reason: string; source: string }
type Wallet = { balance: number; entries: { id: number; kind: string; amount: number; balance: number; recorded_at: string; detail: Partial<Fill> }[] }
type Vote = { agent: string; name: string; vote: string; note: string; score: number | null }
type Decision = { cursor: number; at: number; vote: string; up: number; down: number; reason: string; order: string | null; fill: Fill | null; agents: Vote[] }
type Session = {
  id: number; active: number; replay_id: number; model_id: number | null; asset: string; interval: string; cursor: number; count: number;
  state: { position?: { units: string; basis: number } | null; pending?: { side: string } | null }; decisions: Decision[]
}
type Replay = { id: number; asset: string; interval: string; start: number }
type Model = { id: number; status: string; config: { asset: string; interval: string; end: number } }
const rubles = (cents: number) => `${number.format(cents / 100)} ₽`
const utc = (seconds: number) => `${timestamp.format(seconds * 1000)} UTC`
const labels: Record<string, string> = { buy: 'Покупка', sell: 'Продажа', credit: 'Ручное начисление', up: 'Вверх', down: 'Вниз', skip: 'Воздержался', check: 'Пройдена' }
const explain = (error: unknown) => error instanceof ApiError ? error.message : 'Не удалось связаться с лабораторией.'
const post = (body: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export function AgentWallet() {
  const saved = useApi<Wallet>('/agents/wallet')
  const [next, setNext] = useState<Wallet>()
  const [amount, setAmount] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const pending = useRef<{ amount: number; request_id: string } | null>(null)
  const wallet = next ?? saved.data

  async function credit(event: FormEvent) {
    event.preventDefault()
    const raw = amount.trim().replace(',', '.')
    if (!/^\d{1,9}(\.\d{1,2})?$/.test(raw) || +raw < .01 || +raw > 100_000_000) {
      setMessage('Введите сумму от 0,01 до 100 000 000 ₽ с точностью до копейки.')
      return
    }
    const cents = Math.round(+raw * 100)
    if (!pending.current || pending.current.amount !== cents) pending.current = { amount: cents, request_id: crypto.randomUUID() }
    setBusy(true)
    setMessage('')
    try {
      setNext(await api<Wallet>('/agents/wallet/credit', post(pending.current)))
      pending.current = null
      setAmount('')
      setMessage('Виртуальные средства начислены.')
    } catch (error) {
      setMessage(explain(error))
    } finally { setBusy(false) }
  }

  return <section className="panel portfolio">
    <div className="panel-heading"><div><h2>Виртуальный счёт агентов</h2><p>{wallet ? `Доступно · ${rubles(wallet.balance)}` : saved.error ?? 'Загрузка остатка…'}</p></div>
      <a className="button" href="#agents">Открыть ансамбль</a></div>
    <form className="replay-picker" onSubmit={credit}>
      <label className="agent-field">Сумма, ₽ <input value={amount} onChange={event => setAmount(event.target.value)} inputMode="decimal" required /></label>
      <button className="button primary" disabled={busy}>Начислить виртуальные ₽</button>
      {message && <span role="status">{message}</span>}
    </form>
    {wallet && (wallet.entries.length ? <div className="table-scroll"><table>
      <thead><tr><th>Запись</th><th>Сумма</th><th>Остаток</th><th>Комиссия</th><th>Время UTC</th><th>Основание</th></tr></thead>
      <tbody>{wallet.entries.map(entry => <tr key={entry.id}>
        <th scope="row">{labels[entry.kind]} {entry.detail.asset ?? ''}</th><td>{rubles(entry.amount)}</td><td>{rubles(entry.balance)}</td>
        <td>{entry.detail.fee === undefined ? '—' : rubles(entry.detail.fee)}</td>
        <td>{entry.detail.at === undefined ? timestamp.format(new Date(entry.recorded_at)) : timestamp.format(entry.detail.at * 1000)}</td>
        <td>{entry.detail.reason ?? 'Подтверждено пользователем'}{entry.detail.price === undefined ? '' : ` · ${priceNumber.format(entry.detail.price)} USDT · Binance Spot`}</td>
      </tr>)}</tbody>
    </table></div> : <p className="notice">Выписка пока пуста.</p>)}
  </section>
}

export function AgentsPage() {
  const saved = useApi<Session | null>('/agents/session')
  const replays = useApi<Replay[]>('/replays?limit=100')
  const models = useApi<Model[]>('/model-runs?limit=100')
  const [replayId, setReplayId] = useState('')
  const [modelId, setModelId] = useState('')
  const [response, setResponse] = useState<Session | null>()
  const [busy, setBusy] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState<number>()
  const session = response ?? saved.data
  const match = replays.data?.find(item => String(item.id) === replayId)
  const eligible = models.data?.filter(item => item.status === 'completed' && item.config.asset === match?.asset
    && item.config.interval === match?.interval && item.config.end <= match.start) ?? []
  const latest = session?.decisions.find(item => item.cursor === selected) ?? session?.decisions[0]

  async function change(url: string, body: object) {
    setBusy(true)
    setError('')
    try {
      const state = await api<Session>(url, post(body))
      setResponse(state)
      setSelected(undefined)
      if (!state.active) setPlaying(false)
    } catch (cause) {
      setError(explain(cause))
      setPlaying(false)
      if (cause instanceof ApiError && cause.status === 409) {
        try { setResponse(await api<Session | null>('/agents/session')) } catch { saved.retry() }
      }
    } finally { setBusy(false) }
  }

  function step(finish = false) {
    if (session?.active && !busy) void change(`/agents/session/${session.id}/step`, { cursor: session.cursor, finish })
  }

  useEffect(() => {
    if (!playing || busy || !session?.active) return
    const timer = setTimeout(() => step(), 300)
    return () => clearTimeout(timer)
  }, [playing, busy, session])

  return <>
    <section className="panel">
      <div className="panel-heading"><div><h2>Сессия на исторических свечах</h2><p>Два согласованных голоса без встречного сигнала · исполнение на следующем открытии</p></div>
        <a className="button" href="#portfolio">Виртуальный счёт</a></div>
      {!session?.active && <form className="replay-picker" onSubmit={event => {
        event.preventDefault()
        void change('/agents/session', { replay_id: Number(replayId), model_id: modelId ? Number(modelId) : null })
      }}>
        <label className="agent-field">Исторический эксперимент <select value={replayId} onChange={event => { setReplayId(event.target.value); setModelId('') }} required>
          <option value="">Выберите эксперимент</option>
          {replays.data?.map(item => <option value={item.id} key={item.id}>№{item.id} · {item.asset} · {item.interval} · {utc(item.start)}</option>)}
        </select></label>
        <label className="agent-field">Прогон моделей <select value={modelId} onChange={event => setModelId(event.target.value)}>
          <option value="">Только паттерны</option>{eligible.map(item => <option key={item.id} value={item.id}>№{item.id} · {utc(item.config.end)}</option>)}
        </select></label>
        <button className="button primary" disabled={busy || !replayId}>Запустить сессию</button>
        {!replays.data?.length && <a className="button" href="#simulator">Создать эксперимент</a>}
      </form>}
      {(error || saved.error || replays.error || models.error) && <p className="notice feed-warning" role="alert">{error || saved.error || replays.error || models.error}</p>}
    </section>
    {session && <section className="panel portfolio">
      <div className="panel-heading"><div><h2>Сессия №{session.id} · {session.asset}</h2><p>Свечи · {session.cursor} / {session.count}{session.active ? '' : ' · завершена'}</p></div></div>
      <div className="replay-meta">
        <span>{session.state.position ? `Открытая позиция · ${rubles(session.state.position.basis)} при входе · ${priceNumber.format(Number(session.state.position.units) / 100)} индексных ед.` : 'Позиция закрыта'}</span>
        {session.state.pending && <span>Следующее открытие · {labels[session.state.pending.side]}</span>}
      </div>
      {!!session.active && <div className="replay-controls">
        <button className="button primary" onClick={() => setPlaying(value => !value)}>{playing ? 'Пауза' : 'Воспроизвести'}</button>
        <button className="button" disabled={busy || playing} onClick={() => step()}>Шаг вперёд</button>
        <button className="button" disabled={busy || playing} onClick={() => step(true)}>Завершить на следующем открытии</button>
      </div>}
      {latest && <>
        <div className="replay-meta">
          <strong>{utc(latest.at)} · {labels[latest.vote]}</strong><span>Вверх {latest.up} · вниз {latest.down}</span><span>{latest.reason}</span>
          {latest.fill && <span>Исполнено · {labels[latest.fill.side]} · {latest.fill.reason}</span>}
        </div>
        {!!latest.agents.length && <div className="table-scroll"><table>
          <thead><tr><th>Участник</th><th>Голос</th><th>Оценка модели</th><th>Наблюдение</th></tr></thead>
          <tbody>{latest.agents.map(item => <tr key={item.agent}><th scope="row">{item.name}</th><td>{labels[item.vote]}</td>
            <td>{item.score === null ? '—' : number.format(item.score)}</td><td>{item.note}</td></tr>)}</tbody>
        </table></div>}
        <div className="replay-picker agent-history"><label className="agent-field">Журнал последних решений <select value={latest.cursor} onChange={event => setSelected(Number(event.target.value))}>
          {session.decisions.map(item => <option key={item.cursor} value={item.cursor}>{utc(item.at)} · {labels[item.vote]}</option>)}
        </select></label></div>
      </>}
    </section>}
  </>
}
