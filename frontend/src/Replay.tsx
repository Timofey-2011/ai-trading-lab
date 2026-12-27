import { CandlestickChart, Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { api, ApiError, priceNumber, timestamp, useApi, type Candle, type Catalog, type PatternResult } from './api'
import { Chart } from './Chart'
import { PortfolioComparison, type CoordinatorCoverage, type Portfolio } from './PortfolioResults'
import { PatternExplorer } from './PatternExplorer'
import { CoordinatorPortfolio } from './CoordinatorPortfolio'

type Experiment = {
  id: number; asset: string; interval: string; start: number; end: number; count: number;
  cursor: number; revision: number; fee_bps: number; delay_bars: number; cached_history: boolean
}
type Replay = {
  experiment: Experiment; initial_balance: number; candles: Candle[]; portfolios: Portfolio[]; coordinator?: CoordinatorCoverage
}
const dateLabel = (time: number) => timestamp.format(time * 1000)
const selectionKey = 'lab.replay'
const storedSelection = () => Number(localStorage.getItem(selectionKey)) || undefined
const formatInput = (time: number) => new Date(time).toISOString().slice(0, 16)
const parseInput = (value: FormDataEntryValue | null) => Date.parse(`${value}Z`) / 1000
const intervals: Record<string, string> = { '1m': '1 мин', '5m': '5 мин', '15m': '15 мин', '30m': '30 мин', '1h': '1 ч', '4h': '4 ч', '1d': '1 д' }

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

function explain(error: unknown) {
  return error instanceof ApiError ? error.message : 'Не удалось связаться с лабораторией.'
}

export function ReplayPage({ portfolioOnly = false }: { portfolioOnly?: boolean }) {
  const saved = useApi<Experiment[]>('/replays')
  const [selected, setSelected] = useState(storedSelection)
  const [more, setMore] = useState<Experiment[]>([])
  const [loadingMore, setLoadingMore] = useState(false)
  const [allLoaded, setAllLoaded] = useState(false)
  const [listError, setListError] = useState('')
  const [created, setCreated] = useState<Replay>()
  const experiments = [...(saved.data ?? []), ...more]
  if (created && !experiments.some(item => item.id === created.experiment.id)) experiments.unshift(created.experiment)
  const current = selected ?? experiments[0]?.id

  function choose(id: number) {
    localStorage.setItem(selectionKey, String(id))
    setSelected(id)
  }

  async function loadMore() {
    setLoadingMore(true)
    setListError('')
    try {
      const batch = await api<Experiment[]>(`/replays?before=${experiments.at(-1)?.id}`)
      setMore(items => [...items, ...batch])
      setAllLoaded(batch.length < 25)
    } catch (error) {
      setListError(explain(error))
    } finally {
      setLoadingMore(false)
    }
  }

  return <>
    {!portfolioOnly && <CoordinatorPortfolio />}
    {!portfolioOnly && <NewReplay onCreate={view => { setCreated(view); choose(view.experiment.id); saved.retry() }} />}
    <section className="panel">
      <div className="panel-heading">
        <div><h2>Сохранённые эксперименты</h2><p>Позиция воспроизведения сохраняется автоматически</p></div>
      </div>
      <div className="replay-picker">
        <select aria-label="Сохранённый эксперимент" value={current ?? ''} disabled={!experiments.length}
          onChange={event => choose(Number(event.target.value))}>
          {!experiments.some(item => item.id === current) &&
            <option value={current ?? ''}>{current ? `Эксперимент №${current}` : 'Выберите эксперимент'}</option>}
          {experiments.map(item => (
            <option key={item.id} value={item.id}>№{item.id} · {item.asset} · {intervals[item.interval]} · {dateLabel(item.start)} UTC</option>
          ))}
        </select>
        {(saved.data?.length ?? 0) >= 25 && !allLoaded && <button className="button" disabled={loadingMore} onClick={() => void loadMore()}>Предыдущие эксперименты</button>}
        {saved.error && <button className="button" onClick={saved.retry}>Обновить список</button>}
        {(listError || saved.error) && <span className="feed-warning" role="alert">{listError || saved.error}</span>}
      </div>
    </section>
    {current ? <ReplaySession key={`${current}:${portfolioOnly}`} id={current} portfolioOnly={portfolioOnly} /> :
      saved.data && (portfolioOnly ? <><PortfolioComparison expanded />
        <a className="button" href="#simulator">Создать эксперимент в симуляторе</a></> :
        <section className="panel empty">Экспериментов пока нет.</section>)}
  </>
}

function NewReplay({ onCreate }: { onCreate: (view: Replay) => void }) {
  const catalog = useApi<Catalog>('/market/assets')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [hour] = useState(() => Math.floor(Date.now() / 3600000) * 3600000)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setBusy(true)
    setError('')
    try {
      const result = await api<Replay>('/replays', json('POST', {
        asset: String(form.get('asset')).trim().toUpperCase(), interval: form.get('interval'),
        start: parseInput(form.get('start')), end: parseInput(form.get('end')),
        fee_bps: Math.round(Number(form.get('fee')) * 100), delay_bars: Number(form.get('delay')),
      }))
      onCreate(result)
    } catch (error) {
      setError(explain(error))
    } finally {
      setBusy(false)
    }
  }

  return <section className="panel">
    <div className="panel-heading"><div><h2>Новый эксперимент</h2><p>Закрытые свечи Binance Spot · до 1 000 за период</p></div></div>
    <form className="replay-form" onSubmit={submit}>
      <label>Пара с USDT<input name="asset" list="replay-symbols" defaultValue="BTCUSDT" maxLength={28} required /></label>
      <datalist id="replay-symbols">{catalog.data?.assets.map(asset => <option key={asset.id} value={asset.id}>{asset.name}</option>)}</datalist>
      <label>Интервал<select name="interval" defaultValue="1h">{Object.entries(intervals).map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>
      <label>Начало · UTC<input name="start" type="datetime-local" defaultValue={formatInput(hour - 2 * 86400000)} required /></label>
      <label>Конец · UTC<input name="end" type="datetime-local" defaultValue={formatInput(hour)} required /></label>
      <label>Комиссия, %<input name="fee" type="number" min="0" max="5" step="0.01" defaultValue="0.10" required /></label>
      <label>Задержка, свечей<input name="delay" type="number" min="1" max="12" defaultValue="1" required /></label>
      <div className="replay-actions"><button className="button primary" disabled={busy}>{busy ? 'Загрузка свечей…' : 'Создать эксперимент'}</button>
        {error && <span className="feed-warning" role="alert">{error}</span>}</div>
    </form>
  </section>
}

function ReplaySession({ id, portfolioOnly }: { id: number; portfolioOnly: boolean }) {
  const saved = useApi<Replay>(`/replays/${id}`)
  const [current, setCurrent] = useState<Replay>()
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [seeking, setSeeking] = useState<number>()
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const [annotated, setAnnotated] = useState(false)
  const view = current ?? saved.data
  const experiment = view?.experiment
  const patterns = useApi<PatternResult>(annotated && experiment?.cursor
    ? `/replays/${id}/patterns?cursor=${experiment.cursor}` : null)

  async function move(position: number) {
    if (!experiment || position === experiment.cursor || busy) return
    setSeeking(undefined)
    setBusy(true)
    setProblem('')
    try {
      const next = await api<Replay>(`/replays/${id}/cursor`, json('PUT', { cursor: position, revision: experiment.revision }))
      setCurrent(next)
      if (next.experiment.cursor === next.experiment.count) setPlaying(false)
    } catch (error) {
      setPlaying(false)
      if (error instanceof ApiError && error.status === 409) {
        try {
          setCurrent(await api<Replay>(`/replays/${id}`))
        } catch (reloadError) {
          setProblem(explain(reloadError))
          return
        }
      }
      setProblem(explain(error))
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (!playing || busy || !experiment || experiment.cursor >= experiment.count) return
    const timer = setTimeout(() => void move(experiment.cursor + 1), 1000 / speed)
    return () => clearTimeout(timer)
  }, [playing, speed, busy, experiment])

  if (!view || !experiment) return <section className="panel"><div className="notice" role={saved.error ? 'alert' : 'status'}>
    {saved.error ?? 'Загрузка эксперимента…'} {saved.error && <button className="button" onClick={saved.retry}>Повторить</button>}
  </div></section>

  const latest = view.candles.at(-1)
  const time = latest?.close_time
  const cursor = experiment.cursor
  const target = seeking ?? cursor
  const range = `${dateLabel(experiment.start)} — ${dateLabel(experiment.end)} UTC`

  return <>
    <section className="panel">
      <div className="panel-heading">
        <div><h2>№{id} · {experiment.asset}</h2><p>{range}</p></div>
        <span className="pill live-feed">Binance Spot</span>
      </div>
      <div className="replay-meta">
        <span>Свечи · {cursor} / {experiment.count}</span>
        <span>Комиссия · {experiment.fee_bps / 100}%</span><span>Задержка · {experiment.delay_bars} св.</span>
        {experiment.cached_history && <span className="feed-warning">Исторический снимок из кеша</span>}
      </div>
      {!portfolioOnly && <>
        <div className="replay-controls">
          <button className="button primary" disabled={!playing && (busy || cursor === experiment.count)} onClick={() => setPlaying(value => !value)}>
            {playing ? <Pause size={15} /> : <Play size={15} />}{playing ? 'Пауза' : cursor ? 'Продолжить' : 'Воспроизвести'}
          </button>
          <button className="button" aria-label="Назад на свечу" disabled={busy || cursor === 0} onClick={() => { setPlaying(false); void move(cursor - 1) }}><SkipBack size={16} /></button>
          <button className="button" aria-label="Шаг вперёд" disabled={busy || cursor === experiment.count} onClick={() => { setPlaying(false); void move(cursor + 1) }}><SkipForward size={16} /></button>
          <button className="button" disabled={busy || cursor === 0} onClick={() => { setPlaying(false); void move(0) }}><RotateCcw size={14} /> Сбросить</button>
          <button className="button" aria-pressed={annotated} onClick={() => setAnnotated(value => !value)}>Паттерны</button>
          <label>Скорость <select aria-label="Скорость" value={speed} onChange={event => setSpeed(Number(event.target.value))}>
            {[0.5, 1, 2, 4, 8].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
          </select></label>
          <span className="muted text-xs" role="status">{latest && time ? `${dateLabel(time)} UTC · ${priceNumber.format(latest.close)} USDT` : 'Начальная позиция'}</span>
        </div>
        <div className="replay-seek">
          <label>Перемотка · {target} / {experiment.count}<input type="range" min="0" max={experiment.count} value={target} onChange={event => {
            setPlaying(false); setSeeking(Number(event.target.value))
          }} /></label>
          <button className="button" disabled={busy || target === cursor} onClick={() => void move(target)}>Перейти</button>
        </div>
        {problem && <p className="notice feed-warning" role="alert">{problem}</p>}
        {view.candles.length ? (annotated
          ? <PatternExplorer symbol={experiment.asset} bars={view.candles} result={patterns.data} error={patterns.error} />
          : <Chart symbol={experiment.asset} bars={view.candles} />) :
          <div className="replay-placeholder muted"><CandlestickChart size={32} /><span>Запустите воспроизведение или откройте первую свечу.</span></div>}
        <div className="chart-footer"><span>Время UTC · закрытые свечи</span><a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">График от TradingView</a></div>
      </>}
    </section>
    <PortfolioComparison replay={view} expanded={portfolioOnly} />
    <a className="button" href={portfolioOnly ? '#simulator' : '#portfolio'}>{portfolioOnly ? 'Открыть симулятор' : 'Подробности портфелей'}</a>
  </>
}
