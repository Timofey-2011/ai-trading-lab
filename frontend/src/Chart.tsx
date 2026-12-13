import {
  CandlestickSeries, ColorType, CrosshairMode, HistogramSeries, LineSeries, createChart, createSeriesMarkers,
  type IChartApi, type ISeriesApi, type SeriesMarker, type Time, type UTCTimestamp,
} from 'lightweight-charts'
import { useEffect, useRef } from 'react'
import type { Candle, Pattern } from './api'

const up = '#54dbc0'
const down = '#ee7b87'
const accent = '#d1b3ff'
const noPatterns: Pattern[] = []

export function Chart({ bars, symbol, patterns = noPatterns, focused }: {
  bars: Candle[]; symbol: string; patterns?: Pattern[]; focused?: Pattern
}) {
  const container = useRef<HTMLDivElement>(null)
  const series = useRef<{ chart: IChartApi; prices: ISeriesApi<'Candlestick'>; volume: ISeriesApi<'Histogram'> }>(null)
  const drawn = useRef(false)
  useEffect(() => {
    if (!container.current) return
    const chart = createChart(container.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: '#15181e' }, textColor: '#949ead' },
      localization: { priceFormatter: (value: number) => value.toLocaleString('ru-RU', { maximumSignificantDigits: 9 }) },
      grid: { vertLines: { color: '#222630' }, horzLines: { color: '#222630' } },
      timeScale: { timeVisible: true, borderColor: '#2b303b', rightOffset: 3 },
      rightPriceScale: { borderColor: '#2b303b', scaleMargins: { top: 0.1, bottom: 0.22 } },
      crosshair: { mode: CrosshairMode.Normal },
    })
    const prices = chart.addSeries(CandlestickSeries, {
      upColor: up, downColor: down, wickUpColor: up, wickDownColor: down, borderVisible: false,
    })
    const volume = chart.addSeries(HistogramSeries, {
      priceScaleId: '', priceFormat: { type: 'volume' },
      lastValueVisible: false, priceLineVisible: false,
    })
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.78, bottom: 0 } })
    series.current = { chart, prices, volume }
    return () => {
      chart.remove()
      series.current = null
      drawn.current = false
    }
  }, [])

  useEffect(() => {
    if (!series.current) return
    const { chart, prices, volume } = series.current
    const scale = chart.timeScale()
    const visible = scale.getVisibleLogicalRange()
    const previous = prices.data()
    const oldFirstInNew = bars.findIndex(bar => bar.time === previous[0]?.time)
    const newFirstInOld = previous.findIndex(bar => bar.time === bars[0]?.time)
    prices.setData(bars.map(bar => ({
      time: bar.time as UTCTimestamp, open: bar.open, high: bar.high, low: bar.low, close: bar.close,
    })))
    volume.setData(bars.map(bar => ({
      time: bar.time as UTCTimestamp, value: bar.volume,
      color: bar.close >= bar.open ? '#54dbc044' : '#ee7b8744',
    })))
    if (!drawn.current || !visible || (oldFirstInNew < 0 && newFirstInOld < 0)) {
      scale.fitContent()
    } else {
      const shift = visible.to >= previous.length - 2
        ? bars.length - previous.length
        : oldFirstInNew >= 0 ? oldFirstInNew : -newFirstInOld
      scale.setVisibleLogicalRange({ from: visible.from + shift, to: visible.to + shift })
    }
    drawn.current = true
  }, [bars])

  useEffect(() => {
    if (!series.current || !patterns.length) return
    const { chart, prices } = series.current
    const candles = new Set(bars.map(bar => bar.time))
    const marks = new Map<number, SeriesMarker<Time>>()
    const visible = focused ? [focused, ...patterns.slice(0, 17)] : patterns.slice(0, 18)
    for (const hit of visible) {
      if (!candles.has(hit.bar_time) || marks.has(hit.bar_time)) continue
      marks.set(hit.bar_time, {
        time: hit.bar_time as UTCTimestamp,
        position: hit.direction === 'up' ? 'belowBar' : 'aboveBar',
        shape: hit.direction === 'neutral' ? 'circle' : hit.direction === 'up' ? 'arrowUp' : 'arrowDown',
        color: hit.id === focused?.id ? accent : hit.direction === 'up' ? up : hit.direction === 'down' ? down : '#a9b5c7',
        text: hit.id === focused?.id ? hit.name : undefined,
      })
    }
    const markers = createSeriesMarkers(prices, [...marks.entries()].sort(([a], [b]) => a - b).map(([, mark]) => mark))
    const lines = (focused?.lines ?? []).filter(points => points.every(point => candles.has(point.time))).map(points => {
      const line = chart.addSeries(LineSeries, {
        color: accent, lineWidth: 2, priceLineVisible: false, lastValueVisible: false,
        crosshairMarkerVisible: false, autoscaleInfoProvider: () => null,
      })
      line.setData(points.map(point => ({ ...point, time: point.time as UTCTimestamp })))
      return line
    })
    return () => {
      if (series.current?.chart !== chart) return
      markers.detach()
      lines.forEach(line => chart.removeSeries(line))
    }
  }, [bars, patterns, focused])
  return <div className="chart" ref={container} role="img" aria-label={`Свечной график ${symbol} с объёмами. Время UTC.`} />
}
