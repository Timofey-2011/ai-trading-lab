import { ColorType, LineSeries, createChart, type UTCTimestamp } from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import { number, priceNumber, timestamp } from './api'
import { CoordinatorPortfolio } from './CoordinatorPortfolio'

type Fill = { time: number; side: 'buy' | 'sell'; price: number; notional: number; fee: number;
  asset?: string; action?: 'open' | 'close'; forced?: boolean }
export type Portfolio = {
  id: string; cash: number; equity: number; return_percent: number; max_drawdown_percent: number;
  fees: number; trade_count: number; history: { time: number; value: number }[]; fills: Fill[]
}
export type CoordinatorCoverage = {
  status: 'archive_missing' | 'archive_unreadable' | 'outside_archive' | 'available'; start?: number; end?: number
}

const strategies: Record<string, { name: string; color: string; description: string }> = {
  cash: { name: 'Денежный остаток', color: '#b2bdca', description: 'Держит весь баланс в виртуальных рублях.' },
  hold: { name: 'Купить и держать', color: '#f5bc77', description: 'Открывает позицию после первой закрытой свечи и сохраняет её.' },
  momentum: { name: 'Импульс', color: '#9ea8ff', description: 'Открывает позицию, если закрытие выше предыдущего. Иначе держит остаток.' },
  reversion: { name: 'Возврат к среднему', color: '#e58db6', description: 'Открывает позицию, когда закрытие ниже среднего пяти закрытых свечей.' },
  ensemble: { name: 'Ансамбль стратегий', color: '#6de5cc', description: 'Использует среднюю долю позиции трёх контрольных стратегий.' },
  coordinator_75_25: { name: 'Координатор 75/25 с резервом', color: '#74baff',
    description: 'Тренд и пробой на BTC, ETH и SOL. После двух убыточных месяцев контроля половина бюджета уходит в резерв.' },
  coordinator_60_40: { name: 'Координатор 60/40', color: '#ba96ec',
    description: 'Те же сигналы тренда и пробоя на BTC, ETH и SOL, с долями до 60/40 и без временного резерва.' },
  coordinator_hybrid: { name: 'Гибрид 75/25 с новым выходом', color: '#f58973',
    description: 'Виртуальный портфель BTC, ETH и SOL. Шорты закрываются по меньшему из трёхдневного максимума и суточного максимума плюс 2%.' },
  coordinator_defensive: { name: 'Защитный гибрид 75/25', color: '#79d680',
    description: 'Порог выхода из ложного пробоя 0,50% в первые 12 часов при подтверждении BTC.' },
  coordinator_filtered_90h: { name: '90 часов с фильтром и паузой', color: '#43d8cd',
    description: 'Фильтр входов после резких движений и пауза в новых сделках на пробой при просадке от 3%.' },
  coordinator_filtered_trend: { name: '90 часов · подтверждение тренда BTC', color: '#e9a1f2',
    description: 'Трендовый лонг пропускается при развороте BTC за 12 часов и слабом недельном тренде.' },
  coordinator_adaptive_short: { name: 'Адаптивный выход из шортов · 72/144 часа', color: '#f6c875',
    description: 'Граница выхода из шорта рассчитывается по окну в 144 часа при сильном снижении BTC и в 72 часа в остальных случаях.' },
  coordinator_similar_trades: { name: 'Координатор 72/144 часа · 20 аналогов тренда', color: '#6ed9ce',
    description: 'Виртуальный режим оценивает новые трендовые входы по 20 завершённым похожим сделкам при прохождении проверки качества прогнозов.' },
  coordinator_similar_trades_both: { name: 'Координатор 72/144 часа · 20 аналогов обоих агентов', color: '#a6a0fa',
    description: 'Виртуальный режим оценивает новые трендовые и пробойные входы по завершённым аналогам с индивидуальной проверкой качества прогнозов.' },
  coordinator_similar_trades_context: { name: 'Контекстные аналоги обоих агентов', color: '#7edbc5', description: 'Виртуальная оценка завершённых аналогов с учётом контекста рынка.' },
  coordinator_similar_trades_context_trend: { name: 'Контекстные аналоги трендового агента', color: '#91b5ff', description: 'Контекстный прогноз для трендового агента в виртуальной лаборатории.' },
  coordinator_auxiliary_breakout: { name: 'Вспомогательный прогноз пробоя · основной', color: '#c4b5fd', description: 'Кандидат B: дополнительная оценка пробойных виртуальных сигналов.' },
  coordinator_context_range_trend: { name: 'Контекст и диапазон для трендового агента', color: '#b6a2df', description: 'Совместная оценка трендовых виртуальных входов контекстным и диапазонным прогнозами.' },
  coordinator_range_filter: { name: 'Координатор 72/144 часа · фильтр боковика', color: '#a2e8b4',
    description: 'Прогноз боковика может пропустить новый вход в противоположную сторону.' },
}

const primaryId = 'coordinator_auxiliary_breakout'
const coordinatorIds = [primaryId, 'coordinator_context_range_trend', 'coordinator_similar_trades_context_trend', 'coordinator_similar_trades_context', 'coordinator_similar_trades_both', 'coordinator_similar_trades', 'coordinator_adaptive_short', 'coordinator_range_filter', 'coordinator_filtered_trend', 'coordinator_filtered_90h', 'coordinator_75_25', 'coordinator_60_40',
  'coordinator_hybrid', 'coordinator_defensive']
const rubles = (value: number) => `${number.format(value)} ₽`
const utc = (value: number) => timestamp.format(value * 1000)

export function PortfolioComparison({ replay, expanded }: {
  replay?: { portfolios: Portfolio[]; initial_balance: number; coordinator?: CoordinatorCoverage }; expanded: boolean
}) {
  return <section className="panel portfolio">
    <div className="panel-heading">
      <div><h2>Сравнение портфелей симуляции</h2>
        {replay && <p>Старт каждого портфеля · {rubles(replay.initial_balance)} виртуальных</p>}</div>
    </div>
    {replay ? <PortfolioResults portfolios={replay.portfolios} coverage={replay.coordinator ?? { status: 'archive_missing' }} expanded={expanded} />
      : <CoordinatorPortfolio embedded />}
  </section>
}

function PortfolioResults({ portfolios, coverage, expanded }: {
  portfolios: Portfolio[]; coverage: CoordinatorCoverage; expanded: boolean
}) {
  const [picked, setPicked] = useState(primaryId)
  const ordered = [...portfolios].sort((a, b) => Number(b.id === primaryId) - Number(a.id === primaryId))
  const detail = ordered.find(item => item.id === picked) ?? ordered[0]
  const hasHistory = portfolios.some(item => item.history.length)
  const missing = coordinatorIds.filter(id => !portfolios.some(item => item.id === id))
  const detailsAreCoordinator = detail && coordinatorIds.includes(detail.id)
  return <>
    <div className="table-scroll">
      <table>
        <thead><tr><th scope="col">Стратегия</th><th scope="col">Стоимость</th><th scope="col">Свободно</th>
          <th scope="col">Результат</th><th scope="col">Просадка</th><th scope="col">Условные исполнения</th><th scope="col">Комиссии</th></tr></thead>
        <tbody>{ordered.map(item => (
          <tr key={item.id}>
            <th scope="row"><i style={{ background: strategies[item.id].color }} />{strategies[item.id].name}</th>
            <td>{rubles(item.equity)}</td><td>{rubles(item.cash)}</td>
            <td className={item.return_percent > 0 ? 'gain' : item.return_percent < 0 ? 'loss' : ''}>
              {number.format(item.return_percent)}%
            </td>
            <td>{number.format(item.max_drawdown_percent)}%</td><td>{item.trade_count}</td><td>{rubles(item.fees)}</td>
          </tr>
        ))}{missing.map(id => <tr key={id}>
          <th scope="row"><i style={{ background: strategies[id].color }} />{strategies[id].name}</th>
          <td colSpan={6}>Данные для этого отрезка недоступны</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="day-data-note muted">
      {coverage.status === 'available' ? 'Координаторы: фьючерсы BTC, ETH и SOL, часовые данные и повышенные издержки. Открытые позиции на старте сохранены, стоимость нормирована к стартовому бюджету.'
        : coverage.start !== undefined && coverage.end !== undefined
          ? `Часовой архив координаторов: ${utc(coverage.start)} — ${utc(coverage.end)} UTC.`
          : coverage.status === 'archive_unreadable' ? 'Не удалось прочитать часовой архив координаторов.'
            : 'Для координаторов нужен локальный часовой архив прогонов.'}
    </p>
    {expanded && <>
      {hasHistory && <EquityChart portfolios={portfolios} />}
      <div className="chart-footer">
        <span>Виртуальные рубли индексированы по изменению цены в USDT. Курс RUB/USDT в расчёте отсутствует.</span>
        {hasHistory && <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">График от TradingView</a>}
      </div>
      {detail && <div className="portfolio-detail">
        <label>Последние условные исполнения <select value={detail.id} onChange={event => setPicked(event.target.value)}>
          {ordered.map(item => <option key={item.id} value={item.id}>{strategies[item.id].name}</option>)}
        </select></label>
        <p className="muted text-xs">{strategies[detail.id].description}</p>
        {detail.fills.length ? <div className="table-scroll fills"><table>
          <thead><tr><th scope="col">Время UTC</th>{detailsAreCoordinator && <th scope="col">Инструмент</th>}
            <th scope="col">Сторона</th><th scope="col">Цена USDT</th>
            <th scope="col">Сумма</th><th scope="col">Комиссия</th></tr></thead>
          <tbody>{detail.fills.map((fill, index) => <tr key={`${fill.time}:${index}`}>
            <td>{utc(fill.time)}</td>{detailsAreCoordinator && <td>{fill.asset}</td>}
            <td>{fill.side === 'buy' ? 'Покупка' : 'Продажа'}{fill.forced ? ' · принудительное закрытие'
              : fill.action === 'open' ? ' · вход' : fill.action === 'close' ? ' · выход' : ''}</td>
            <td>{priceNumber.format(fill.price)}</td><td>{rubles(fill.notional)}</td><td>{rubles(fill.fee)}</td>
          </tr>)}</tbody>
        </table></div> : <p className="muted text-xs">Условных исполнений пока нет.</p>}
      </div>}
    </>}
  </>
}

function EquityChart({ portfolios }: { portfolios: Portfolio[] }) {
  const container = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!container.current) return
    const chart = createChart(container.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: '#15181e' }, textColor: '#949ead' },
      grid: { vertLines: { color: '#222630' }, horzLines: { color: '#222630' } },
      timeScale: { timeVisible: true, borderColor: '#2b303b' },
      rightPriceScale: { borderColor: '#2b303b' },
    })
    for (const portfolio of portfolios) {
      const line = chart.addSeries(LineSeries, {
        color: strategies[portfolio.id].color, lineWidth: 2, priceLineVisible: false, pointMarkersVisible: true,
      })
      line.setData(portfolio.history.map(point => ({ time: point.time as UTCTimestamp, value: point.value })))
    }
    chart.timeScale().fitContent()
    return () => chart.remove()
  }, [portfolios])
  return <div ref={container} className="equity-chart" role="img" aria-label="История стоимости виртуальных портфелей" />
}
