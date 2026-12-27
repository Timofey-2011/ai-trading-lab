import { Activity, ArrowDown, ArrowRight, ArrowUp, Cpu, Database, FlaskConical, Layers3, Menu, X } from 'lucide-react'
import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api, number, priceNumber, timestamp, useApi, type Asset, type Catalog, type Event, type Quote, type Resources, type Series, type Settings, type Snapshot } from './api'
import { Chart } from './Chart'
import { PatternExplorer } from './PatternExplorer'
import { ModelTraining } from './ModelTraining'
import { AgentWallet } from './Agents'
import { AgentWorkspace } from './DayTerminal'
import { ReplayPage } from './Replay'
import { agentList, pages } from './navigation'
import './style.css'

const PortfolioStrategyResearch = lazy(() => import('./PortfolioStrategyResearch').then(module => ({ default: module.PortfolioStrategyResearch })))

const intervals: Record<string, string> = { '1m': '1 мин', '5m': '5 мин', '15m': '15 мин', '30m': '30 мин', '1h': '1 ч', '4h': '4 ч', '1d': '1 д' }
const intervalSeconds: Record<string, number> = { '1m': 60, '5m': 300, '15m': 900, '30m': 1800, '1h': 3600, '4h': 14400, '1d': 86400 }
const dateLabel = (time: number) => timestamp.format(time * 1000)
const quoteTime = new Intl.DateTimeFormat('ru-RU', { timeStyle: 'medium', timeZone: 'UTC' })
type Page = typeof pages[number]

function getPage(): Page {
  return pages.find(page => '#' + page.id === location.hash) ?? pages[0]
}

function RequestStatus({ error, retry }: { error?: string; retry: () => void }) {
  if (!error) return <p className="notice" role="status">Загрузка…</p>
  return <div className="notice" role="alert">{error} <button className="button" onClick={retry}>Повторить</button></div>
}

function Market({ dashboard = false, annotated = false }: { dashboard?: boolean; annotated?: boolean }) {
  const [demo, setDemo] = useState(false)
  return <>
    <div className="source-toolbar" role="group" aria-label="Источник данных">
      <button className="button" aria-pressed={!demo} onClick={() => setDemo(false)}>Binance Spot</button>
      <button className="button" aria-pressed={demo} onClick={() => setDemo(true)}>Демоданные</button>
    </div>
    <MarketWorkspace key={String(demo)} dashboard={dashboard} demo={demo} annotated={annotated} />
  </>
}

function FeedStatus({ title, snapshot, error }: { title: string; snapshot: Snapshot; error?: string }) {
  const stale = snapshot.stale || !!error
  return <span className={stale ? 'feed-warning' : undefined}>
    {title} · {stale ? `устаревшие данные от ${dateLabel(snapshot.fetched_at)} UTC` :
      `возраст кеша ${number.format(snapshot.age_seconds)} с · ответ ${snapshot.latency_ms} мс`}
  </span>
}

function MarketWorkspace({ dashboard, demo, annotated }: { dashboard: boolean; demo: boolean; annotated: boolean }) {
  const catalog = useApi<Catalog>(demo ? '/demo/assets' : '/market/assets', demo ? undefined : 60000)
  const [picked, setPicked] = useState('')
  const [filter, setFilter] = useState('')
  const [interval, setInterval] = useState('15m')
  const [shown, setShown] = useState(6)
  const assets = catalog.data?.assets ?? []
  const asset = assets.find(item => item.id === picked) ?? assets[0]
  const visible = assets.filter(item => `${item.id} ${item.name}`.toLowerCase().includes(filter.trim().toLowerCase()))

  if (!asset) return <section className="panel"><RequestStatus {...catalog} /></section>

  return (
    <>
      <div className={dashboard ? 'market-grid' : 'market-grid market-full'}>
        <MarketChart asset={asset} demo={demo} interval={interval} annotated={annotated}
          available={catalog.data?.intervals ?? []} selectInterval={setInterval} />
        {dashboard && <AgentPanel />}
      </div>
      <section className="panel assets">
        <div className="panel-heading">
          <div><h2>{demo ? 'Демоактивы' : 'Спотовые пары с USDT'}</h2><p>{visible.length} из {assets.length}</p></div>
          <input type="search" aria-label="Поиск инструментов" placeholder="Поиск по названию или тикеру" value={filter} onChange={event => { setFilter(event.target.value); setShown(6) }} />
        </div>
        <div className="asset-list">
          {visible.slice(0, shown).map(item => (
            <button key={item.id} aria-pressed={item.id === asset.id} className="asset" onClick={() => setPicked(item.id)}>
              <span className="coin">{item.ticker.slice(0, 3)}</span><span><strong>{item.name}</strong><small>{item.id}</small></span><ArrowRight size={16} className="asset-arrow" />
            </button>
          ))}
          {visible.length === 0 && <p className="empty inline">Активы не найдены.</p>}
        </div>
        {(visible.length > shown || catalog.data?.source === 'binance-spot' && (catalog.data.stale || catalog.error)) &&
          <div className="catalog-footer">
            {visible.length > shown && <button className="button" onClick={() => setShown(count => count + 24)}>Показать ещё</button>}
            {catalog.data?.source === 'binance-spot' && (catalog.data.stale || catalog.error) &&
              <FeedStatus title="Каталог" snapshot={catalog.data} error={catalog.error} />}
          </div>}
      </section>
    </>
  )
}

function MarketChart({ asset, demo, interval, annotated, available, selectInterval }: {
  asset: Asset; demo: boolean; interval: string; annotated: boolean; available: string[];
  selectInterval: (interval: string) => void
}) {
  const symbol = encodeURIComponent(asset.id)
  const series = useApi<Series>(
    `/${demo ? 'demo' : 'market'}/candles/${symbol}?interval=${interval}${annotated ? '&patterns=true' : ''}`,
    demo ? undefined : 10000,
  )
  const quote = useApi<Quote>(demo ? null : `/market/quote/${symbol}`, 10000)
  const bars = series.data?.candles
  const latest = bars?.at(-1)
  const missing = bars?.reduce((total, bar, index) => {
    const previous = bars[index - 1]
    return previous ? total + Math.max(0, Math.floor((bar.time - previous.time) / intervalSeconds[interval]) - 1) : total
  }, 0) ?? 0
  const change = demo && latest ? (latest.close / latest.open - 1) * 100 : quote.data?.change_percent ?? 0
  const price = demo ? latest?.close : quote.data?.price
  const Direction = change >= 0 ? ArrowUp : ArrowDown

  return (
    <section className="panel chart-panel" aria-label="График демоактива">
      <div className="panel-heading">
        <div className="flex items-center gap-3"><span className="coin main-coin">{asset.ticker.slice(0, 3)}</span><div><h2>{asset.id}</h2><p>{asset.name} · {demo ? 'условные единицы' : 'спот'}</p></div></div>
        <span className={demo ? 'pill demo' : 'pill live-feed'}><Database size={13} /> {demo ? 'Демоданные' : 'Binance Spot'}</span>
      </div>
      <div className="quote">
        {price !== undefined ? <><strong>{priceNumber.format(price)}{!demo && ' USDT'}</strong>
          <span className={change >= 0 ? 'gain' : 'loss'}><Direction size={14} />{number.format(Math.abs(change))}% {demo ? 'за свечу' : 'за 24 ч'}</span></> :
          !demo && <span className="muted">{quote.error ?? 'Загрузка цены…'}</span>}
        {quote.data && <span className="muted">Объём 24 ч · {number.format(quote.data.volume_24h)} {asset.ticker}</span>}
      </div>
      <div className="chart-toolbar">
        <div className="intervals" role="group" aria-label="Интервал свечей">
          {available.map(value => (
            <button key={value} aria-pressed={value === interval} onClick={() => selectInterval(value)}>{intervals[value]}</button>
          ))}
        </div>
        <span className="muted text-xs">UTC</span>
      </div>
      {bars?.length ? (annotated
        ? <PatternExplorer key={`${asset.id}:${interval}`} bars={bars} symbol={asset.id} result={series.data?.patterns} error={series.error} />
        : <Chart key={`${asset.id}:${interval}`} bars={bars} symbol={asset.id} />) :
        <div className="chart placeholder">{bars && !series.error ? <p className="notice">Свечей за этот период пока нет.</p> : <RequestStatus {...series} />}</div>}
      <div className="chart-footer">
        <div className="chart-metadata">
          {latest && <span>{demo ? 'Последняя демосвеча' : latest.closed ? 'Последняя свеча' : 'Текущая свеча формируется'} · {dateLabel(latest.time)} UTC</span>}
          {missing > 0 && <span className="feed-warning">Свечей пропущено · {number.format(missing)}</span>}
          {series.data?.source === 'binance-spot' && <FeedStatus title="Свечи" snapshot={series.data} error={series.error} />}
          {quote.data && <>
            <FeedStatus title={`Цена от ${quoteTime.format(quote.data.as_of * 1000)} UTC`} snapshot={quote.data} error={quote.error} />
          </>}
        </div>
        <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">График от TradingView</a>
      </div>
    </section>
  )
}

function AgentPanel() {
  return (
    <section className="panel agents-panel">
      <div className="panel-heading"><div><h2>ИИ-агенты</h2><p>Участники исторической сессии</p></div><Layers3 size={18} className="muted" /></div>
      <ul className="agent-list">
        {agentList.map(({ name, icon: Icon }) => (
          <li key={name}><span className="agent-icon"><Icon size={16} /></span><span>{name}</span></li>
        ))}
      </ul>
      <a className="agent-link" href="#agents">Открыть раздел <ArrowRight size={15} /></a>
    </section>
  )
}

function ResourcePanel() {
  const resources = useApi<Resources>('/resources', 15000)
  const data = resources.data
  return (
    <section className="panel">
      <div className="panel-heading"><div><h2>Ресурсы компьютера</h2><p>Обновление каждые 15 секунд</p></div><Cpu size={18} className="muted" /></div>
      {data ? (
        <div className="meters">
          <Meter title="CPU" value={data.cpu_percent} />
          <Meter title={`RAM · ${number.format(data.ram_total_mib / 1024)} ГиБ`} value={data.ram_percent} />
          {data.gpu ? <>
            <Meter title={data.gpu.name} value={data.gpu.percent} />
            <Meter title={`VRAM · ${data.gpu.used_mib} / ${data.gpu.total_mib} МиБ`} value={100 * data.gpu.used_mib / data.gpu.total_mib} />
          </> : <p className="muted">Телеметрия GPU недоступна.</p>}
        </div>
      ) : <RequestStatus {...resources} />}
    </section>
  )
}

function Meter({ title, value }: { title: string; value: number }) {
  return <div className="meter"><div><span>{title}</span><strong>{Math.round(value)}%</strong></div><progress aria-label={title} value={value} max={100} /></div>
}

function EventLog() {
  const events = useApi<Event[]>('/events', 15000)
  return (
    <section className="panel">
      <div className="panel-heading"><div><h2>Локальные события</h2><p>До 50 последних записей · UTC</p></div><button className="button" onClick={events.retry}>Обновить</button></div>
      {events.data ? events.data.length ? (
        <ul className="event-list">
          {events.data.map(entry => <li key={entry.id}><time dateTime={entry.time}>{timestamp.format(new Date(entry.time))}</time><span>{entry.message}</span></li>)}
        </ul>
      ) : <p className="notice">Событий пока нет.</p> : <RequestStatus {...events} />}
    </section>
  )
}

function Preferences() {
  const settings = useApi<Settings>('/settings')
  const [saved, setSaved] = useState<Settings>()
  const [pending, setPending] = useState<boolean | null>(null)
  const [message, setMessage] = useState('')
  const current = saved ?? settings.data

  async function save(news_enabled: boolean) {
    setPending(news_enabled)
    setMessage('')
    try {
      setSaved(await api<Settings>('/settings', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ news_enabled }),
      }))
      setMessage('Настройка сохранена.')
    } catch {
      setMessage('Сохранить настройку не удалось. Попробуйте ещё раз.')
    } finally {
      setPending(null)
    }
  }

  return <>
    <section className="panel">
      <div className="panel-heading"><div><h2>Анализ новостей</h2><p>Разрешение на локальную классификацию текста FinBERT.</p></div></div>
      {current ? <div className="preference">
        <label><input type="checkbox" checked={pending ?? current.news_enabled} disabled={pending !== null} onChange={event => void save(event.target.checked)} /> Разрешить новостной анализ</label>
        <span className="muted" role="status">{pending !== null ? 'Сохранение…' : message}</span>
      </div> : <RequestStatus {...settings} />}
    </section>
    <ResourcePanel />
  </>
}

function App() {
  const [page, setPage] = useState(getPage)
  const [menuOpen, setMenuOpen] = useState(false)
  const health = useApi<{ version: string; phase: number }>('/health', 15000)
  useEffect(() => {
    function navigate() {
      setPage(getPage())
      setMenuOpen(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])

  const subtitle = {
    dashboard: 'Рыночные свечи и состояние рабочей станции.',
    market: 'Цены, объёмы и интерактивные графики криптовалют.',
    simulator: 'Воспроизведение исторических свечей и проверка контрольных стратегий.',
    portfolio: 'Результаты воспроизведения и история условного виртуального баланса.',
    agents: 'Воспроизведение рынка, отбор пар и управление виртуальными позициями.',
    patterns: 'Графические и свечные совпадения на закрытых свечах.',
    training: 'Пилотная проверка моделей на последовательных исторических выборках.',
    logs: 'История действий в этой установке AI Trading Lab.',
    settings: 'Локальные параметры и мониторинг ресурсов.',
  }

  return (
    <div className="shell">
      <aside className={menuOpen ? 'sidebar open' : 'sidebar'} id="sidebar">
        <a className="brand" href="#dashboard" onClick={() => setMenuOpen(false)}><span><Activity size={21} /></span><strong>AI Trading Lab<small>Локальная лаборатория</small></strong></a>
        <nav aria-label="Основная навигация">
          {pages.map(({ id, title, icon: Icon }) => (
            <a key={id} href={`#${id}`} aria-current={page.id === id ? 'page' : undefined} onClick={() => setMenuOpen(false)}>
              <Icon size={18} /><span>{title}</span>
            </a>
          ))}
        </nav>
        <div className="sidebar-bottom"><FlaskConical size={16} /> Исследовательский режим</div>
      </aside>
      {menuOpen && <button className="scrim" onClick={() => setMenuOpen(false)} aria-label="Закрыть меню" />}
      <div className="workspace">
        <header className="topbar">
          <button className="menu-toggle button" aria-controls="sidebar" aria-expanded={menuOpen} aria-label="Меню" onClick={() => setMenuOpen(value => !value)}>{menuOpen ? <X size={20} /> : <Menu size={20} />}</button>
          <span className="breadcrumb">Лаборатория <span>/</span> <strong>{page.title}</strong></span>
          <span className={health.data && !health.error ? 'connection online' : 'connection'} role="status"><i />{health.error ? 'API недоступен' : health.data ? 'Локально' : 'Подключение'}</span>
        </header>
        <main className="content" key={page.id}>
          <div className="page-heading">
            <div><h1>{page.id === 'dashboard' ? 'Обзор лаборатории' : page.title}</h1>
              <p>{'summary' in page ? page.summary : subtitle[page.id]}</p></div>
            {health.data && <span className="pill version">Фаза {health.data.phase} · v{health.data.version}</span>}
          </div>
          {(page.id === 'dashboard' || page.id === 'market') && <Market dashboard={page.id === 'dashboard'} />}
          {page.id === 'patterns' && <Market annotated />}
          {page.id === 'training' && <ModelTraining />}
          {page.id === 'simulator' && <ReplayPage />}
          {page.id === 'analytics' && <Suspense fallback={<p className="notice" role="status">Загрузка портфельных стратегий…</p>}>
            <PortfolioStrategyResearch />
          </Suspense>}
          {page.id === 'portfolio' && <><AgentWallet /><ReplayPage portfolioOnly /></>}
          {page.id === 'agents' && <AgentWorkspace />}
          {page.id === 'dashboard' && <ResourcePanel />}
          {page.id === 'logs' && <EventLog />}
          {page.id === 'settings' && <Preferences />}
        </main>
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
