import { useEffect, useState } from 'react'

export type Candle = { time: number; open: number; high: number; low: number; close: number; volume: number; closed?: boolean; close_time?: number }
export type Asset = { id: string; name: string; ticker: string; quote?: string }
export type Pattern = {
  id: string; kind: string; name: string; category: 'chart' | 'candle';
  direction: 'up' | 'down' | 'neutral'; start_time: number; bar_time: number; confirmed_at: number;
  lines: { time: number; value: number }[][];
}
export type PatternResult = { version: number; items: Pattern[] }
type Source = { source: 'synthetic' } | { source: 'binance-spot' } & Snapshot
export type Snapshot = { fetched_at: number; age_seconds: number; latency_ms: number; stale: boolean }
export type Catalog = { assets: Asset[]; intervals: string[] } & Source
export type Series = { candles: Candle[]; asset: string; interval: string; patterns?: PatternResult } & Source
export type Quote = Snapshot & {
  source: 'binance-spot'; price: number; change_percent: number; volume_24h: number; quote: string; as_of: number
}
export type Resources = {
  cpu_percent: number
  ram_percent: number
  ram_total_mib: number
  gpu: { name: string; percent: number; used_mib: number; total_mib: number } | null
}
export type Event = { id: number; time: string; kind: string; message: string }
export type Settings = { news_enabled: boolean }

export class ApiError extends Error {
  constructor(readonly status: number, message: string) { super(message) }
}

export async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + url, { cache: 'no-store', ...init })
  if (!response.ok) {
    const body = await response.json().catch(() => undefined)
    throw new ApiError(response.status, typeof body?.detail === 'string' ? body.detail : 'Не удалось получить данные.')
  }
  return response.json()
}

export function useApi<T>(url: string | null, refreshMs?: number, refreshWhile?: (data: T) => boolean) {
  const [result, setResult] = useState<{ url: string; data?: T; error?: string }>()
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (url === null) return
    const requestUrl = url
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      let repeat = true
      try {
        const data = await api<T>(requestUrl, { signal: controller.signal })
        repeat = refreshWhile?.(data) ?? true
        if (!controller.signal.aborted) setResult({ url: requestUrl, data })
      } catch (error) {
        if (!controller.signal.aborted) {
          setResult(previous => ({
            url: requestUrl, data: previous?.url === requestUrl ? previous.data : undefined,
            error: error instanceof ApiError ? error.message : 'Не удалось получить данные.',
          }))
        }
      } finally {
        if (refreshMs && repeat && !controller.signal.aborted) timer = setTimeout(load, refreshMs)
      }
    }
    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [url, refreshMs, refreshWhile, attempt])
  return { ...(result?.url === url ? result : {}), retry: () => { setResult(undefined); setAttempt(n => n + 1) } }
}

export const number = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 })
export const priceNumber = new Intl.NumberFormat('ru-RU', { maximumSignificantDigits: 9 })
export const timestamp = new Intl.DateTimeFormat('ru-RU', {
  dateStyle: 'short', timeStyle: 'short', timeZone: 'UTC',
})
