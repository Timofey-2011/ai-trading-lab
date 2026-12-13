from decimal import Decimal, ROUND_HALF_UP, localcontext
from math import tanh

import numpy as np

from .agent_store import AgentConflict
from .market import INTERVALS
from .model_data import FEATURE_VERSION, feature_steps
from .neural_model import network
from .patterns import PATTERN_VERSION, analyze_patterns, candle_segments


NAMES = {
    "geometry": "Графические паттерны", "candles": "Свечной анализ",
    "statistics": "Статистический анализ", "neural": "Нейросеть CNN",
    "news": "Анализ новостей", "evaluation": "Оценка данных",
}


def signal(agent, vote, note, score=None):
    return {"agent": agent, "name": NAMES[agent], "vote": vote, "note": note, "score": score}


def classify_score(score):
    if score >= .55:
        return "up"
    if score <= .45:
        return "down"
    return "skip"


def predict(neural, basic, sequence, artifacts):
    logistic = artifacts["logistic"]["model"]
    row = (np.asarray(basic) - logistic["mean"]) / logistic["scale"]
    logit = float(row @ np.asarray(logistic["coef"][0]) + logistic["intercept"][0])
    statistical = .5 * (1 + tanh(logit / 2))
    import torch

    torch.set_num_threads(2)
    net = network(len(basic))
    net.load_state_dict({name: torch.tensor(value, dtype=torch.float32)
                         for name, value in neural["weights"].items()})
    net.eval()
    normalized = (np.array(sequence, dtype=np.float32) - neural["mean"]) / neural["scale"]
    with torch.inference_mode():
        score = torch.sigmoid(net(torch.tensor(normalized.T[None, :], dtype=torch.float32))).item()
    return statistical, score


def assess(observed, interval, model=None, *, include_patterns=False):
    step = INTERVALS[interval]
    latest = observed[-1]["close_time"]
    segment = list(candle_segments(observed, step))[-1]
    matches = analyze_patterns(segment, step)["items"]
    notes = []
    for category, name in (("chart", "geometry"), ("candle", "candles")):
        recent = [item for item in matches if item["category"] == category
                  and latest - item["confirmed_at"] < step * 3 and item["direction"] != "neutral"]
        directions = {hit["direction"] for hit in recent}
        vote = next(iter(directions)) if len(directions) == 1 else "skip"
        detail = ", ".join(dict.fromkeys(hit["name"] for hit in recent[:5])) if recent else "Свежих направленных совпадений нет."
        notes.append(signal(name, vote, detail))

    row = None
    if model:
        for row in feature_steps(segment, step, matches):
            pass
    if row is not None:
        artifacts = model[2]
        _, basic, _, sequence = row
        scores = predict(artifacts["cnn"]["model"], basic, sequence, artifacts)
        for agent, score in zip(("statistics", "neural"), scores, strict=True):
            notes.append(signal(agent, classify_score(score), "Оценка сохранённой модели.", score))
    else:
        detail = "Нужно 36 последовательных закрытых свечей." if model else "Для этой сессии модель не выбрана."
        notes.extend(signal(agent, "skip", detail) for agent in ("statistics", "neural"))

    notes.append(signal("news", "skip", "Для этого периода нет привязанных ко времени текстов."))
    valid = len(segment) >= 3
    notes.append(signal("evaluation", "check" if valid else "skip",
                        "Последние три свечи последовательны." if valid else "Мало последовательных свечей после начала или пропуска."))
    up = sum(note["vote"] == "up" for note in notes)
    down = sum(note["vote"] == "down" for note in notes)
    vote = "up" if valid and up >= 2 and down == 0 else "down" if valid and down >= 2 and up == 0 else "skip"
    decision = {"at": latest, "vote": vote, "up": up, "down": down, "agents": notes}
    if include_patterns:
        decision["patterns"] = [
            {"id": hit["id"], "kind": hit["kind"], "name": hit["name"], "category": hit["category"],
             "direction": hit["direction"], "age": (latest - hit["confirmed_at"]) // step}
            for hit in matches if 0 <= latest - hit["confirmed_at"] < 3 * step and hit["direction"] != "neutral"
        ]
    return decision


def model_for(book, model_id, replay, bars):
    if model_id is None:
        return None
    model = book.model(model_id)
    if model:
        config, result, artifacts = model
        versions = result["versions"]
        if (config["asset"] == replay["asset"] and config["interval"] == replay["interval"]
                and config["end"] <= bars[0]["time"]
                and versions["features"] == FEATURE_VERSION and versions["patterns"] == PATTERN_VERSION
                and {"cnn", "logistic"} <= artifacts.keys()):
            return model
    raise AgentConflict("Выберите завершённый прогон той же пары и интервала, закончившийся до начала воспроизведения.")


def cents(value):
    return int(Decimal(value).to_integral_value(rounding=ROUND_HALF_UP))


def advance_state(session, replay, bars, decision, balance, horizon, finish):
    index = session["cursor"]
    bar = bars[index]
    state = session["state"]
    position = state.get("position")
    pending = state.get("pending")
    price = Decimal(str(bar["open"])) / Decimal(str(bars[0]["open"]))
    last = index == len(bars) - 1
    fee_rate = Decimal(replay["fee_bps"]) / 10_000
    fill = None
    if position and (finish or (pending and pending["side"] == "sell")):
        gross = cents(Decimal(position["units"]) * price)
        fee = cents(gross * fee_rate)
        fill = dict(side="sell", amount=gross - fee, fee=fee, units=position["units"],
                    reason="Ручное завершение" if finish else pending["reason"],
                    signal_at=bars[index - 1]["close_time"] if finish else pending["at"])
        position = None
    elif pending and pending["side"] == "buy" and balance >= 5 and not (finish or last):
        allocated = balance // 5
        cost = int(Decimal(allocated) / (1 + fee_rate))
        if cost:
            fee = cents(cost * fee_rate)
            with localcontext() as ctx:
                ctx.prec = 32
                units = str(Decimal(cost) / price)
            position = {"units": units, "expires": pending["expires"], "basis": cost + fee}
            fill = dict(side="buy", amount=-(cost + fee), fee=fee, units=units,
                        reason=pending["reason"], signal_at=pending["at"])
    if fill:
        fill.update(price=bar["open"], at=bar["time"], asset=replay["asset"], source=replay["source"])
    pending = None
    reason = "Ансамбль воздержался." if decision["vote"] == "skip" else "Условия для исполнения не выполнены."
    if finish or last:
        reason = "Сессия завершена."
    elif position and (index == len(bars) - 2 or decision["vote"] == "down" or index >= position["expires"]):
        reason = ("Конец периода" if index == len(bars) - 2 else
                  "Согласованный сигнал вниз" if decision["vote"] == "down" else "Истёк горизонт прогноза")
        pending = {"side": "sell", "reason": reason, "at": decision["at"]}
    elif not position and decision["vote"] == "up":
        if balance + (fill["amount"] if fill else 0) < 5:
            reason = "Для входа нужен доступный виртуальный остаток."
        elif index < len(bars) - 2:
            reason = "Согласованный сигнал вверх"
            pending = {"side": "buy", "reason": reason, "at": decision["at"], "expires": index + horizon}
    decision.update(cursor=index + 1, reason=reason, order=pending["side"] if pending else None,
                    fill=fill, asset=replay["asset"], close=None if finish else bar["close"])
    return {"position": position, "pending": pending}, not (finish or last), fill
