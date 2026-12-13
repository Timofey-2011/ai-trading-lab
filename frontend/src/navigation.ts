import {
  Activity, Bot, CandlestickChart, ChartNoAxesCombined, FlaskConical, Gauge,
  History, LayoutDashboard, ListChecks, Radar, Settings, Wallet,
} from 'lucide-react'

export const pages = [
  { id: 'dashboard', title: 'Обзор', icon: LayoutDashboard },
  { id: 'market', title: 'Рынок', icon: CandlestickChart },
  { id: 'agents', title: 'ИИ-агенты', icon: Bot },
  { id: 'patterns', title: 'Паттерны', icon: Radar },
  { id: 'portfolio', title: 'Портфель', icon: Wallet },
  { id: 'simulator', title: 'Симулятор', icon: History },
  { id: 'training', title: 'Обучение', icon: FlaskConical },
  { id: 'analytics', title: 'Аналитика', icon: ChartNoAxesCombined, phase: 7, summary: 'Метрики, калибровка оценок, неопределённость и сравнение экспериментов.' },
  { id: 'logs', title: 'Журнал', icon: ListChecks },
  { id: 'settings', title: 'Настройки', icon: Settings },
] as const

export const agentList = [
  { name: 'Графические паттерны', icon: Radar },
  { name: 'Свечной анализ', icon: CandlestickChart },
  { name: 'Статистический анализ', icon: ChartNoAxesCombined },
  { name: 'Нейросеть', icon: Activity },
  { name: 'Анализ новостей', icon: ListChecks },
  { name: 'Оценка моделей', icon: Gauge },
]
