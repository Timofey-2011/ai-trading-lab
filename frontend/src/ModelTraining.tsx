import { useState, type FormEvent } from 'react'
import { api, ApiError, number, timestamp, useApi, type Settings } from './api'

const presets: Record<string, [string, number]> = {
  '1m': ['1 мин', 60], '5m': ['5 мин', 300], '15m': ['15 мин', 900], '30m': ['30 мин', 1800],
  '1h': ['1 ч', 3600], '4h': ['4 ч', 14400], '1d': ['1 д', 86400],
}
const statusNames: Record<string, string> = {
  running: 'Выполняется', completed: 'Завершён', cancelled: 'Остановлен', interrupted: 'Прерван', failed: 'Ошибка',
}
const stageNames: Record<string, string> = {
  history: 'Получение свечей', features: 'Расчёт признаков и временных выборок', logistic: 'Логистическая регрессия',
  xgb_basic: 'XGBoost на OHLCV', xgb_patterns: 'XGBoost с паттернами',
  xgb_indicators: 'XGBoost с индикаторами', cnn: 'Нейросеть CNN',
}
const modelNames: Record<string, string> = {
  majority: 'Частый класс', momentum: 'Направление прошлого окна', logistic: 'Логистическая регрессия',
  xgb_basic: 'XGBoost · OHLCV', xgb_patterns: 'XGBoost · OHLCV и паттерны',
  xgb_indicators: 'XGBoost · OHLCV, паттерны и индикаторы', cnn: 'CNN · OHLCV',
}
const utcInput = (time: number) => new Date(time * 1000).toISOString().slice(0, 16)
const utcLabel = (time: number) => timestamp.format(time * 1000)
const formatPercent = (value: number | null) => value === null ? '—' : `${number.format(value * 100)}%`
const post = (body: unknown): RequestInit => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})
const explain = (error: unknown) => error instanceof ApiError ? error.message : 'Не удалось связаться с лабораторией.'

type ModelSummary = {
  accuracy: number; balanced_accuracy: number | null; brier: number; device: string; library: string
  growth_precision?: number | null; growth_hits?: number; growth_calls?: number
}
type Partition = { count: number; from: number; to: number }
type Report = {
  dataset: { source: string; candles: number; cached: boolean }
  partitions: Record<string, Partition>; models: Record<string, ModelSummary>; pattern_delta: number | null; note: string | null
  indicator_delta?: number | null; test_growth_rate?: number
}
type Run = {
  id: number; status: string; stage: string; config: { asset: string; interval: string; horizon: number }
  error?: string; result?: Report
}
const inProgress = (run: Run) => run.status === 'running'

export function ModelTraining() {
  const saved = useApi<Run[]>('/model-runs', 4000)
  const [picked, setPicked] = useState<number>()
  const runId = picked ?? saved.data?.[0]?.id
  const options = saved.data ?? []

  return <>
    <TrainForm onCreate={id => { setPicked(id); saved.retry() }} />
    <section className="panel">
      <div className="panel-heading"><div><h2>Сохранённые прогоны</h2><p>Снимки данных, версии и результаты записываются локально</p></div></div>
      <div className="replay-picker">
        <select aria-label="Сохранённый прогон моделей" value={runId ?? ''} disabled={!options.length} onChange={event => setPicked(Number(event.target.value))}>
          {!options.some(run => run.id === runId) && <option value={runId ?? ''}>{runId ? `Прогон №${runId}` : 'Прогонов пока нет'}</option>}
          {options.map(run => <option key={run.id} value={run.id}>№{run.id} · {run.config.asset} · {statusNames[run.status]}</option>)}
        </select>
        {saved.error && <p className="feed-warning text-xs" role="alert">{saved.error}</p>}
      </div>
    </section>
    {runId && <RunResult key={runId} id={runId} />}
    <FinBert />
  </>
}

function TrainForm({ onCreate }: { onCreate: (id: number) => void }) {
  const [interval, setInterval] = useState('1h')
  const [defaultEnd] = useState(() => Math.floor(Date.now() / 3600000) * 3600)
  const [start, setStart] = useState(utcInput(defaultEnd - 672 * 3600))
  const [end, setEnd] = useState(utcInput(defaultEnd))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setBusy(true)
    setError('')
    try {
      const { id } = await api<{ id: number }>('/model-runs', post({
        asset: String(form.get('asset')).trim().toUpperCase(), interval,
        start: Date.parse(`${start}Z`) / 1000, end: Date.parse(`${end}Z`) / 1000,
        horizon: Number(form.get('horizon')), device: form.get('device'),
      }))
      onCreate(id)
    } catch (error) {
      setError(explain(error))
    } finally {
      setBusy(false)
    }
  }

  return <section className="panel">
    <div className="panel-heading"><div><h2>Сравнение моделей</h2><p>Направление цены через выбранное число свечей · Binance Spot · до 1 000 свечей</p></div></div>
    <p className="notice">После обучения выберите прогон в разделе «ИИ-агенты» → «Одна пара». Для обучения RL используйте «Торговый день».</p>
    <form className="replay-form" onSubmit={submit}>
      <label>Пара с USDT<input name="asset" defaultValue="BTCUSDT" maxLength={28} required /></label>
      <label>Интервал<select value={interval} onChange={event => {
        const next = event.target.value
        const step = presets[next][1]
        const cutoff = Math.floor(defaultEnd / step) * step
        setInterval(next)
        setStart(utcInput(cutoff - 672 * step))
        setEnd(utcInput(cutoff))
      }}>{Object.entries(presets).map(([id, [label]]) => <option key={id} value={id}>{label}</option>)}</select></label>
      <label>Начало · UTC<input type="datetime-local" value={start} onChange={event => setStart(event.target.value)} required /></label>
      <label>Конец · UTC<input type="datetime-local" value={end} onChange={event => setEnd(event.target.value)} required /></label>
      <label>Горизонт, свечей<select name="horizon" defaultValue="3"><option>1</option><option>3</option><option>5</option></select></label>
      <label>Устройство CNN<select name="device"><option value="auto">Автоматически</option><option value="cpu">CPU</option></select></label>
      <div className="replay-actions"><button className="button primary" disabled={busy}>{busy ? 'Запуск…' : 'Запустить сравнение'}</button>
        {error && <span className="feed-warning" role="alert">{error}</span>}</div>
    </form>
  </section>
}

function RunResult({ id }: { id: number }) {
  const run = useApi<Run>(`/model-runs/${id}`, 1200, inProgress)
  const [stopping, setStopping] = useState(false)
  const [error, setError] = useState('')
  async function stop() {
    setStopping(true)
    setError('')
    try {
      const response = await api<{ cancel_requested: boolean }>(`/model-runs/${id}/cancel`, { method: 'POST' })
      if (!response.cancel_requested) run.retry()
    } catch (error) {
      setError(explain(error))
      setStopping(false)
    }
  }

  const data = run.data
  const report = data?.result
  return <section className="panel portfolio">
    <div className="panel-heading">
      <div><h2>Прогон №{id}{data && ` · ${data.config.asset}`}</h2>
        <p role="status">{data ? statusNames[data.status] + (data.status === 'running' ? ` · ${stageNames[data.stage]}` : '') : 'Загрузка результатов…'}</p></div>
      {data?.status === 'running' && <button className="button" disabled={stopping} onClick={() => void stop()}>{stopping ? 'Остановка…' : 'Остановить обучение'}</button>}
    </div>
    {(run.error || error || data?.error) && <p className="notice feed-warning" role="alert">{run.error || error || data?.error}</p>}
    {report && <>
      <div className="training-partitions">
        {Object.entries({ train: 'Обучение', validation: 'Проверка при обучении', test: 'Итоговый тест' }).map(([key, title]) => {
          const part = report.partitions[key]
          return <div key={key} className="meter"><strong>{title} · {part.count}</strong><p>{utcLabel(part.from)} — {utcLabel(part.to)} UTC</p></div>
        })}
      </div>
      {Object.keys(report.models).length > 0 && <div className="table-scroll">
        <table>
          <thead><tr><th scope="col">Модель</th><th scope="col">Accuracy</th><th scope="col">Сбалансированная точность</th>
            <th scope="col">Точность роста</th><th scope="col">Попадания / сигналы роста</th><th scope="col">Brier ↓</th><th scope="col">Устройство</th></tr></thead>
          <tbody>{Object.entries(modelNames).filter(([id]) => report.models[id]).map(([id, title]) => {
            const model = report.models[id]
            return <tr key={id}><th scope="row">{title}</th>
              <td>{formatPercent(model.accuracy)}</td><td>{formatPercent(model.balanced_accuracy)}</td>
              <td>{formatPercent(model.growth_precision ?? null)}</td>
              <td>{model.growth_calls === undefined ? '—' : `${model.growth_hits} / ${model.growth_calls}`}</td>
              <td>{model.brier.toFixed(3).replace('.', ',')}</td><td>{model.device.toUpperCase()}</td></tr>
          })}</tbody>
        </table>
      </div>}
      <div className="training-notes">
        {report.pattern_delta !== null && <strong>Разница XGBoost с паттернами · {report.pattern_delta > 0 ? '+' : ''}{number.format(report.pattern_delta * 100)} п. п. точности</strong>}
        {report.indicator_delta != null && <strong>Вклад индикаторов сверх паттернов · {report.indicator_delta > 0 ? '+' : ''}{number.format(report.indicator_delta * 100)} п. п. точности</strong>}
        {report.test_growth_rate !== undefined && <p>Обычная частота роста в тесте · {formatPercent(report.test_growth_rate)}. Сигнал роста считается при оценке модели от 0,5.</p>}
        <p>{report.dataset.candles} закрытых свечей · Binance Spot{report.dataset.cached ? ' · снимок из кеша' : ''}. Результат относится к одному выбранному периоду.</p>
        {report.note && <p>{report.note}</p>}
      </div>
    </>}
  </section>
}

type Sentiment = { label: 'positive' | 'negative' | 'neutral'; score: number }
const sentiments = { positive: 'Положительная', negative: 'Отрицательная', neutral: 'Нейтральная' }

function FinBert() {
  const settings = useApi<Settings>('/settings')
  const [text, setText] = useState('')
  const [download, setDownload] = useState(false)
  const [busy, setBusy] = useState(false)
  const [scores, setScores] = useState<Sentiment[]>([])
  const [problem, setProblem] = useState('')

  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setProblem('')
    setScores([])
    try {
      const result = await api<{ scores: Sentiment[] }>('/sentiment', post({ text, download }))
      setScores(result.scores)
    } catch (error) {
      setProblem(explain(error))
    } finally {
      setBusy(false)
    }
  }

  return <section className="panel">
    <div className="panel-heading"><div><h2>Тональность текста · FinBERT</h2><p>Классификация англоязычного финансового текста на CPU</p></div></div>
    {settings.data?.news_enabled ? <form className="sentiment-form" onSubmit={submit}>
      <label>Текст на английском<textarea value={text} onChange={event => setText(event.target.value)} minLength={8} maxLength={2500} rows={3} required /></label>
      <label className="download-option"><input type="checkbox" checked={download} onChange={event => setDownload(event.target.checked)} />
        Разрешить загрузку весов с Hugging Face при необходимости · около 440 МБ</label>
      <button className="button primary" disabled={busy}>{busy ? 'Анализ…' : 'Определить тональность'}</button>
      {problem && <p className="feed-warning" role="alert">{problem}</p>}
      {!!scores.length && <div className="sentiment-scores" role="status">
        {scores.map(item => <span key={item.label}>{sentiments[item.label]} · {formatPercent(item.score)}</span>)}
      </div>}
    </form> : <div className="notice">{settings.error || (settings.data ? <a className="button" href="#settings">Разрешить в настройках</a> : 'Загрузка настройки…')}</div>}
  </section>
}
