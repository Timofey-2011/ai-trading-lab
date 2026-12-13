from typing import Literal


PortfolioExitRule = Literal["break_even", "profit_5", "step_down", "trail", "profit_or_cut"]
PORTFOLIO_EXIT_RULES = ("break_even", "profit_5", "step_down", "trail", "profit_or_cut")
PortfolioExperiment = Literal["exit_timer_12", "exit_profit_or_cut"]
PORTFOLIO_MODES: dict[PortfolioExperiment, PortfolioExitRule | None] = {
    "exit_timer_12": None,
    "exit_profit_or_cut": "profit_or_cut",
}


def exit_reason(rule: PortfolioExitRule, net_bps: float, peak_bps: float, held: int) -> str | None:
    """Evaluate an observed close. A returned reason queues a sale at the next open."""
    if rule == "trail":
        if peak_bps >= 12 and 0 < net_bps <= peak_bps - 6:
            return "Прибыль сократилась от максимума"
        return None

    if rule == "profit_or_cut" and held >= 6 and net_bps <= -50:
        return "Убыток после шести свечей превысил порог"

    if rule == "profit_5":
        target = 5
    elif rule == "step_down":
        target = 12 if held <= 3 else 5 if held <= 7 else 0
    else:
        target = 0
    return "Цель чистой прибыли достигнута" if net_bps > target else None
