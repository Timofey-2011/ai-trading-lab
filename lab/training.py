from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from json import dumps
from logging import getLogger
from threading import Event, Lock
from typing import Literal

import psutil

from .market import INTERVALS, Market, MarketUnavailable, UnknownMarketAsset
from .market_features import INDICATOR_VERSION
from .model_data import FEATURE_VERSION, TrainingDataError, build_samples, split_samples
from .model_fit import run_models
from .neural_model import SEED
from .patterns import PATTERN_VERSION
from .replay import HistoryConfig, ReplayError, load_history
from .sentiment import SentimentUnavailable, classify_text
from .store import Store

LOGGER = getLogger(__name__)
MODEL_EXPERIMENT_VERSION = 2
MIN_RAM = 1_500 * 1024**2


class TrainingConfig(HistoryConfig):
    horizon: Literal[1, 3, 5] = 3
    device: Literal["auto", "cpu"] = "auto"


class WorkerBusy(Exception):
    pass


class TrainingCancelled(Exception):
    pass


class TrainingWorker:
    def __init__(self, store: Store, market: Market):
        self.store = store
        self.market = market
        self.lock = Lock()
        self.active_id = None
        self.inference_running = False
        self.cancel_flag = Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lab-model")
        store.interrupt_model_runs()

    def start(self, config: TrainingConfig):
        with self.lock:
            if self.active_id is not None or self.inference_running:
                raise WorkerBusy
            run = self.store.create_model_run(config.model_dump())
            self.active_id = run
            self.cancel_flag.clear()
            self.pool.submit(self._run, run, config)
            return run

    def cancel(self, run: int):
        with self.lock:
            if self.active_id != run:
                return False
            self.cancel_flag.set()
            return True

    @contextmanager
    def reserve_inference(self):
        with self.lock:
            if self.active_id is not None or self.inference_running:
                raise WorkerBusy
            self.inference_running = True
        try:
            yield
        finally:
            with self.lock:
                self.inference_running = False

    def classify(self, config):
        with self.reserve_inference():
            if psutil.virtual_memory().available < MIN_RAM:
                raise SentimentUnavailable("Для FinBERT требуется не менее 1,5 ГиБ доступной RAM.")
            return classify_text(config, self.store.path.parent / "finbert-cache")

    def close(self):
        self.cancel_flag.set()
        self.pool.shutdown(wait=True)

    def _check(self):
        if self.cancel_flag.is_set():
            raise TrainingCancelled

    def _run(self, run, config):
        try:
            self._check()
            if psutil.virtual_memory().available < MIN_RAM:
                raise TrainingDataError("Для запуска требуется не менее 1,5 ГиБ доступной RAM.")
            self._train(run, config)
            self.store.finish_model_run(run, "completed")
        except TrainingCancelled:
            self.store.finish_model_run(run, "cancelled")
        except UnknownMarketAsset:
            self.store.finish_model_run(run, "failed", "Неизвестный рыночный инструмент.")
        except (TrainingDataError, ReplayError, MarketUnavailable) as error:
            self.store.finish_model_run(run, "failed", str(error))
        except MemoryError:
            self.store.finish_model_run(run, "failed", "Обучение остановилось из-за нехватки памяти.")
        except Exception:
            LOGGER.exception("Model experiment %s failed", run)
            self.store.finish_model_run(run, "failed", "Модель завершилась ошибкой. Технические подробности есть в журнале сервера.")
        finally:
            with self.lock:
                self.active_id = None

    def _train(self, run, config):
        meta, bars = load_history(self.market, config)
        self._check()
        self.store.set_model_stage(run, "features")
        samples = build_samples(bars, INTERVALS[config.interval], config.horizon)
        split = split_samples(samples)
        test = split["test"]
        fingerprint = sha256(dumps(bars, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        report = {
            "dataset": {"source": meta["source"], "candles": len(bars), "sha256": fingerprint,
                        "fetched_at": meta["fetched_at"], "cached": meta["cached_history"]},
            "versions": {"experiment": MODEL_EXPERIMENT_VERSION, "features": FEATURE_VERSION,
                         "patterns": PATTERN_VERSION, "indicators": INDICATOR_VERSION, "seed": SEED},
            "partitions": {
                name: {"count": len(indexes), "from": int(samples.decision_at[indexes[0]]),
                       "to": int(samples.decision_at[indexes[-1]]),
                       "last_outcome": int(samples.outcome_at[indexes[-1]])}
                for name, indexes in split.items()
            },
            "models": {}, "pattern_delta": None, "indicator_delta": None,
            "test_growth_rate": float(samples.target[test].mean()), "note": None,
        }
        artifacts = {"test_targets": samples.target[test].tolist(), "test_decisions": samples.decision_at[test].tolist()}
        self.store.save_model_dataset(run, {"history": meta, "candles": bars})
        self.store.save_model_checkpoint(run, report, artifacts)

        def stage(name):
            self._check()
            self.store.set_model_stage(run, name)

        def checkpoint(name, summary, artifact):
            report["models"][name] = summary
            artifacts[name] = artifact
            self.store.save_model_checkpoint(run, report, artifacts)

        report["note"] = run_models(samples, split, config.device, stage, checkpoint, self._check)
        basic, with_patterns = (report["models"][name] for name in ("xgb_basic", "xgb_patterns"))
        report["pattern_delta"] = with_patterns["accuracy"] - basic["accuracy"]
        report["indicator_delta"] = report["models"]["xgb_indicators"]["accuracy"] - with_patterns["accuracy"]
        self._check()
        self.store.save_model_checkpoint(run, report, artifacts)
