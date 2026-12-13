import { useMemo, useState } from 'react'
import { timestamp, type Candle, type PatternResult } from './api'
import { Chart } from './Chart'

const categories = { chart: 'Графические', candle: 'Свечные' } as const
const directions = { up: 'Вверх', down: 'Вниз', neutral: 'Нейтрально' }

export function PatternExplorer({ bars, symbol, result, error }: {
  bars: Candle[]; symbol: string; result?: PatternResult; error?: string
}) {
  const [category, setCategory] = useState<keyof typeof categories>('chart')
  const [selected, setSelected] = useState('')
  const [shown, setShown] = useState(12)
  const matches = useMemo(() => result?.items.filter(pattern => pattern.category === category) ?? [], [result, category])
  const focused = matches.find(pattern => pattern.id === selected) ?? matches[0]

  return <>
    <Chart bars={bars} symbol={symbol} patterns={matches} focused={focused} />
    <div className="patterns-panel">
      <div className="patterns-heading">
        <div><h3>Разметка паттернов</h3><p>Метки по закрытым свечам · время подтверждения UTC</p></div>
        <div className="source-toolbar" role="group" aria-label="Тип паттерна">
          {(Object.keys(categories) as (keyof typeof categories)[]).map(id => (
            <button key={id} className="button" aria-pressed={category === id} onClick={() => {
              setCategory(id); setSelected(''); setShown(12)
            }}>{categories[id]}</button>
          ))}
        </div>
      </div>
      {error && <p className="feed-warning text-xs" role="alert">{error}</p>}
      {!result && !error && <p className="muted text-xs" role="status">Анализ свечей…</p>}
      {result && (matches.length ? <>
        <p className="muted text-xs">{matches.length} найдено · выберите совпадение для подсветки</p>
        <div className="pattern-list">
          {matches.slice(0, shown).map(hit => (
            <button key={hit.id} className="pattern-row" aria-pressed={hit.id === focused?.id} onClick={() => setSelected(hit.id)}>
              <span><strong>{hit.name}</strong><small>{timestamp.format(hit.confirmed_at * 1000)} UTC</small></span>
              <small className={hit.direction === 'up' ? 'gain' : hit.direction === 'down' ? 'loss' : 'muted'}>{directions[hit.direction]}</small>
            </button>
          ))}
        </div>
        {matches.length > shown && <button className="button" onClick={() => setShown(count => count + 24)}>Показать ещё</button>}
      </> : <p className="muted text-xs">На этом участке совпадений нет.</p>)}
    </div>
  </>
}
