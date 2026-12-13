import { ColorType, LineSeries, createChart, type UTCTimestamp } from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import { number, priceNumber, timestamp } from './api'

type Fill = { time: number; decision_at: number; side: 'buy' | 'sell'; price: number; notional: number; fee: number }
export type Portfolio = {
  id: string; cash: number; equity: number; return_percent: number; max_drawdown_percent: number;
  fees: number; trade_count: number; history: { time: number; value: number }[]; fills: Fill[]
}

const strategies: Record<string, { name: string; color: string; description: string }> = {
  cash: { name: 'Денежный остаток', color: '#b2bdca', description: 'Держит весь баланс в виртуальных рублях.' },
  hold: { name: 'Купить и держать', color: '#f5bc77', description: 'Открывает позицию после первой закрытой свечи и сохраняет её.' },
  momentum: { name: 'Импульс', color: '#9ea8ff', description: 'Открывает позицию, если закрытие выше предыдущего. Иначе держит остаток.' },
  reversion: { name: 'Возврат к среднему', color: '#e58db6', description: 'Открывает позицию, когда закрытие ниже среднего пяти закрытых свечей.' },
  ensemble: { name: 'Ансамбль стратегий', color: '#6de5cc', description: 'Использует среднюю долю позиции трёх контрольных стратегий.' },
}

const rubles = (value: number) => `${number.format(value)} ₽`
const utc = (value: number) => timestamp.format(value * 1000)

export function PortfolioResults({ portfolios, initial, expanded }: {
  portfolios: Portfolio[]; initial: number; expanded: boolean
}) {
  const [picked, setPicked] = useState('ensemble')
  const detail = portfolios.find(item => item.id === picked)
  const hasHistory = portfolios.some(item => item.history.length)
  return <section className="panel portfolio">
    <div className="panel-heading">
      <div><h2>Сравнение портфелей симуляции</h2><p>Расчёт контрольных стратегий при воспроизведении · старт {rubles(initial)} виртуальных</p></div>
    </div>
    <div className="table-scroll">
      <table>
        <thead><tr><th scope="col">Стратегия</th><th scope="col">Стоимость</th><th scope="col">Свободно</th>
          <th scope="col">Результат</th><th scope="col">Просадка</th><th scope="col">Условные исполнения</th><th scope="col">Комиссии</th></tr></thead>
        <tbody>{portfolios.map(item => (
          <tr key={item.id}>
            <th scope="row"><i style={{ background: strategies[item.id].color }} />{strategies[item.id].name}</th>
            <td>{rubles(item.equity)}</td><td>{rubles(item.cash)}</td>
            <td className={item.return_percent > 0 ? 'gain' : item.return_percent < 0 ? 'loss' : ''}>
              {number.format(item.return_percent)}%
            </td>
            <td>{number.format(item.max_drawdown_percent)}%</td><td>{item.trade_count}</td><td>{rubles(item.fees)}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
    {expanded && <>
      {hasHistory && <EquityChart portfolios={portfolios} />}
      <div className="chart-footer">
        <span>Виртуальные рубли индексированы по изменению цены в USDT. Курс RUB/USDT в расчёте отсутствует.</span>
        {hasHistory && <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">График от TradingView</a>}
      </div>
      {detail && <div className="portfolio-detail">
        <label>Последние условные исполнения <select value={picked} onChange={event => setPicked(event.target.value)}>
          {portfolios.map(item => <option key={item.id} value={item.id}>{strategies[item.id].name}</option>)}
        </select></label>
        <p className="muted text-xs">{strategies[detail.id].description}</p>
        {detail.fills.length ? <div className="table-scroll fills"><table>
          <thead><tr><th scope="col">Время UTC</th><th scope="col">Сторона</th><th scope="col">Цена USDT</th>
            <th scope="col">Сумма</th><th scope="col">Комиссия</th></tr></thead>
          <tbody>{detail.fills.map((fill, index) => <tr key={`${fill.time}:${index}`}>
            <td>{utc(fill.time)}</td><td>{fill.side === 'buy' ? 'Покупка' : 'Продажа'}</td>
            <td>{priceNumber.format(fill.price)}</td><td>{rubles(fill.notional)}</td><td>{rubles(fill.fee)}</td>
          </tr>)}</tbody>
        </table></div> : <p className="muted text-xs">Условных исполнений пока нет.</p>}
      </div>}
    </>}
  </section>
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
