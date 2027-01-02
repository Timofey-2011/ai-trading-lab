# AI Trading Lab

Карта 81 комбинации синтетических условий AEAB-9.10 запускается `python -m scripts.audit_aeab9_predictability_map`. Отчёт `.local/aeab9-predictability-map.json` содержит два повторения и атомарно записывается после каждой комбинации.

Расширенный учебный эталон исходного синтетического расписания запускается `python -m scripts.audit_aeab9_schedule_observable`. Отчёт `.local/aeab9-schedule-observable.json` атомарно обновляется после каждой независимой группы. Это дискретное приближение, не строгий популяционный предел.

Аудит идентичности искусственного календаря AEAB-9 запускается `python -m scripts.audit_aeab9_calendar_identity`. Отчёт `.local/aeab9-calendar-audit.json`.

Парное сравнение всех уровней AEAB-9.4 на новых синтетических камерах запускается `python -m scripts.audit_aeab9_matched_decomposition`; отчёт `.local/aeab9-matched-decomposition.json`.

Независимая численная сверка наблюдаемого синтетического фильтра запускается `python -m scripts.audit_aeab9_particle_verification`; отчёт `.local/aeab9-particle-verification.json`.

Учебные проверки ценности измерения и контрфактических близнецов AEAB-9.8/9.9 запускаются `python -m scripts.audit_aeab9_information_twins`; отчёт `.local/aeab9-information-twins.json`.

Приближённый учебный наблюдаемый фильтр и диагностика скрытых параметров AEAB-9.3/9.5 запускаются `python -m scripts.audit_aeab9_observable_approximation`. Отчёт `.local/aeab9-observable-approximation.json`. Метод приближённый и не задаёт строгого предела O2.

Учебные тесты AEAB-9.6/9.7 запускаются `python -m scripts.audit_aeab9_soft_shift`. Результаты двух независимых синтетических наборов сохраняются в `.local/aeab9-soft-shift.json`.

Первый этап AEAB-9 выполняется `python -m scripts.audit_aeab9_first_stage`. Изолированная синтетическая вентиляция, замороженные HGB, два независимых теста и эталон O1 с задержанным наблюдением. Отчёт `.local/aeab9-first-stage.json`.

Учебный эталон AEAB-8 запускается `python -m scripts.audit_aeab8_synthetic_oracle`. Использует синтетические камеры и 8192 независимые условные траектории на наблюдение; отчёт `.local/aeab8-synthetic-oracle.json` сравнивает старый и новый наборы, а при наличии предыдущего отчёта также RPS прежней архитектуры.

Отдельный учебный тест AEAB-8 на синтетических датчиках вентиляции без внешних данных запускается `python -m scripts.audit_aeab8_synthetic_ventilation`. Используются `requirements-research.txt` и не более двух вычислительных потоков модели. Отчёт `.local/aeab8-synthetic-ventilation.json` содержит результаты пяти условий, сравнение контролей и интервалы по независимым эпизодам.

Независимая репликация AEAB-8 запускается `python -m scripts.audit_nonfinancial_mexico_robustness_replication --audit-only` для аудита покрытия, затем без флага для проверки. Официальные RAMA/REDMET CDMX за 2021–2025 годы (https://www.aire.cdmx.gob.mx/rama.php и https://www.aire.cdmx.gob.mx/redmet.php) сохраняются `.local/mexico-21RAMA.zip` … `.local/mexico-25RAMA.zip` и аналогично REDMET; зависимости `pip install -r requirements-research.txt`. Отчёты `.local/nonfinancial-mexico-coverage-audit.json` и `.local/nonfinancial-mexico-robustness-replication.json`.

Учебный стресс-тест AEAB-7 устойчивости измерений запускается `python -m scripts.audit_nonfinancial_sensor_robustness`; официальный архив UCI Beijing Multi-Site Air Quality (Chen, 2017, DOI 10.24432/C5RK5G, CC BY 4.0) https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip сохраняется в `.local/airquality-501.zip`. Отчёт `.local/nonfinancial-sensor-robustness.json`.

Учебный эксперимент AEAB-6 минимально достаточной информации запускается `python -m scripts.audit_nonfinancial_minimal_information`. Официальный архив UCI Appliances Energy Prediction (Candanedo, 2017, DOI 10.24432/C5VC8G, CC BY 4.0) https://archive.ics.uci.edu/static/public/374/appliances%2Benergy%2Bprediction.zip сохраняется в `.local/appliances-374.zip`. Отчёт `.local/nonfinancial-minimal-information.json`.

Учебный эксперимент распределения времени до смены измеряемого состояния на MetroPT-3 запускается `python -m scripts.audit_nonfinancial_transition_distribution`; официальный архив Davari et al., DOI 10.24432/C5VW3R, CC BY 4.0, https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip хранится в `.local/metropt-791.zip`. Отчёт `.local/nonfinancial-transition-distribution.json`.

Независимое расширение AEAB-5 на HAR70+ запускается `python -m scripts.audit_nonfinancial_har70_transition_replication`; официальный архив Logacjov & Ustad, DOI 10.24432/C5CW3D, CC BY 4.0, https://archive.ics.uci.edu/static/public/780/har70.zip хранится в `.local/har70-780.zip` рядом с `.local/harth-779.zip`. Отчёт `.local/nonfinancial-har70-transition-replication.json`.

Учебный эксперимент AEAB-5 на HARTH (Logacjov et al., DOI 10.24432/C5NC90, CC BY 4.0) запускается `python -m scripts.audit_nonfinancial_harth_transition`; официальный архив https://archive.ics.uci.edu/static/public/779/harth.zip хранится в `.local/harth-779.zip`. Основной отчёт `.local/nonfinancial-harth-transition.json`; отдельная исследовательская оценка после аудита `python -m scripts.audit_nonfinancial_harth_transition --exploratory-audit-eligible` записывает `.local/nonfinancial-harth-transition-exploratory.json`.

Учебная проверка информативности временного порядка на WISDM Activity Prediction v1.1 запускается `python -m scripts.audit_nonfinancial_temporal_information`, предварительно скачав официальный архив в `.local/wisdm-ar-v1.1.tar.gz` (https://www.cis.fordham.edu/wisdm/dataset.php). Отчёт `.local/nonfinancial-temporal-information.json`. Источник: Kwapisz, Weiss, Moore (2010), Activity Recognition using Cell Phone Accelerometers; оригинальный README сохранён в архиве.

Учебную проверку переноса диагностического инструментария на UCI Human Activity Recognition Using Smartphones (Reyes-Ortiz et al., 2013, DOI 10.24432/C54S4K, CC BY 4.0) можно запустить `python -m scripts.audit_nonfinancial_har_transfer`, предварительно скачав официальный архив в `.local/uci-har-240.zip` (https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip). Отчёт `.local/nonfinancial-har-transfer.json`.

Точный учебный расчёт диагностической ёмкости AEAB-3 запускается `python -m scripts.audit_synthetic_diagnostic_capacity`. Отчёт `.local/synthetic-diagnostic-capacity.json` содержит конечный оптимум, независимую проверку всех сценариев и проверку худшего случая.

Учебный эксперимент диагностики сочетаний дефектов при неполных и ошибочных измерениях запускается `python -m scripts.audit_synthetic_composite_diagnosis`. Отчёт `.local/synthetic-composite-diagnosis.json` содержит результаты по 20 независимым группам и трём контрактам наблюдения.

Учебный эксперимент последовательного получения свидетельств (AEAB-1) запускается `python -m scripts.audit_synthetic_sequential_evidence`. Отчёт `.local/synthetic-sequential-evidence.json` содержит результаты калибровки и 20 подтверждающих групп, контрфактические пары и ограничение бюджета.

Учебная диагностика целостности синтетических записей запускается `python -m scripts.audit_synthetic_diagnostic_investigator`. Отчёт `.local/synthetic-diagnostic-investigator.json` сравнивает четыре способа выбора проверок при одинаковом бюджете и независимой верификации свидетельств.

Тест доказуемой эквивалентности скрытых искусственных автоматов запускается `python -m scripts.audit_synthetic_bounded_equivalence_verification`. Отчёт `.local/synthetic-bounded-equivalence-verification.json` содержит стоимость сертификатов и проверку редких исключений.

Учебное восстановление скрытой конечной абстракции запускается `python -m scripts.audit_synthetic_hidden_state_abstraction_learning`. Отчёт `.local/synthetic-hidden-state-abstraction-learning.json` сравнивает пассивный и активные способы с учётом разной доступности проверки эквивалентности.

Учебный эксперимент причинной абстракции запускается `python -m scripts.audit_synthetic_causal_abstraction`. Отчёт `.local/synthetic-causal-abstraction.json` содержит минимальные разбиения, проверку переходов и контрпримеры для трёх наборов воздействий.

Точный учебный эталон автономного исследователя запускается `python -m scripts.audit_synthetic_optimal_researcher`. Отчёт `.local/synthetic-optimal-researcher.json` содержит оптимальные деревья, независимо проверенные на исходной конечной библиотеке правил.

Учебный эксперимент активного опровержения запускается `python -m scripts.audit_synthetic_active_falsification`. Отчёт `.local/synthetic-active-falsification.json` сравнивает способы дополнительных проверок при одинаковой исходной идентификации.

Учебный эксперимент расширения гипотез через контрпримеры запускается `python -m scripts.audit_synthetic_counterexample_researcher`. Отчёт `.local/synthetic-counterexample-researcher.json` содержит независимые группы известных, грамматически новых и внешних механизмов.

Учебный эксперимент автономного исследователя запускается `python -m scripts.audit_synthetic_autonomous_researcher`. Отчёт `.local/synthetic-autonomous-researcher.json` сравнивает активный, случайный и фиксированный планы на искусственных конечных механизмах.

Нефинансовый контроль существующей архитектуры запускается `python -m scripts.audit_nonfinancial_bike_benchmark`. Публичный набор UCI Bike Sharing, Fanaee-T (2013), DOI 10.24432/C5W894, CC BY 4.0, хранится локально в `.local/research/nonfinancial-benchmark`; там же отчёт `bike-sharing-lab-architecture.json`.

Контролируемый искусственный эксперимент конкурирующих сценариев запускается командой `python -m scripts.audit_synthetic_competing_scenarios`. Итог `.local/synthetic-competing-scenarios.json` содержит сравнение плотности и знаковой точности на независимых искусственных наблюдениях. Метки генератора используются только в обучении.

Пределы обнаружения повреждений проверяются командой `python -m scripts.audit_synthetic_depth_corruption` на искусственных потоках с известным эталоном. Отчёт `.local/synthetic-depth-corruption-audit.json` сравнивает предупреждения проверки исходных ID и структурной проверки нормализованных уровней с фактическими расхождениями искусственного эталона.

Проверка доверительных интервалов на зависимых искусственных наблюдениях запускается `python -m scripts.audit_synthetic_cluster_uncertainty`. Эксперимент сравнивает интервалы с независимыми строками, парами в рамках даты и группами дат при известной дисперсии генератора. Результат `.local/synthetic-cluster-uncertainty-audit.json` предназначен для проверки статистической процедуры; параметры искусственны.

Эксперимент различимости причин ухудшения запускается `python -m scripts.audit_synthetic_shift_identifiability`. Он сравнивает два искусственных механизма с одинаковым наблюдаемым распределением и проверку с дополнительным независимым измерением. Результат `.local/synthetic-shift-identifiability-audit.json` относится только к заданной гауссовской системе.

Проверка различий между калибровкой, классификацией и различимостью запускается `python -m scripts.audit_synthetic_calibration_metrics`. На искусственных данных с известными вероятностями сравниваются точность, ROC-AUC, log loss и разложение Brier на надёжность, различимость и неопределённость. Отчёт `.local/synthetic-calibration-metrics-audit.json` не содержит оценки рыночной стратегии.

Проверка различимости дублирующей и дополнительной информации запускается `python -m scripts.audit_synthetic_incremental_information`. Два искусственных измерительных канала имеют одинаковую попарную корреляцию, но различную условную информативность; сравнение выполняется с известными вероятностями и одинаковыми исходами внутри каждой постановки. Отчёт `.local/synthetic-incremental-information-audit.json` относится только к искусственной системе.

Контролируемая проверка калибровки при искусственном сдвиге запускается `python -m scripts.audit_synthetic_calibration_shift`. Она сравнивает замороженную модель, поправку по исторически доступным искусственным исходам и известную генератору вероятность при изменениях частоты классов и условного распределения. Отчёт `.local/synthetic-calibration-shift-audit.json` не оценивает рыночные прогнозы.

Контролируемый искусственный эксперимент влияния представления наблюдений запускается `python -m scripts.audit_synthetic_recording_representation`. Фиксированные классификаторы латентной искусственной активности сравниваются при изменении числа строк на группу и потере групп. Отчёт `.local/synthetic-recording-representation-audit.json` показывает, как различаются измерительные искажения в известном генераторе, и не оценивает направление цены.

Контролируемый учебный эксперимент обнаружения деградации последовательного классификатора запускается командой `python -m scripts.audit_synthetic_temporal_diagnostics`. Локальный отчёт `.local/synthetic-temporal-diagnostics.json` сравнивает диагностику по входам и по завершённым искусственным меткам на пяти сценариях с независимой калибровкой порогов.

Чувствительность к частичным изменениям, задержке меток и сопоставлению двух искусственных измерителей проверяется `python -m scripts.audit_synthetic_diagnostic_resolution`. Отчёт `.local/synthetic-diagnostic-resolution.json` включает доли тревог и задержку обнаружения среди сработавших случаев.

Сравнение скользящих и накопительных диагностик слабых искусственных изменений запускается `python -m scripts.audit_synthetic_weak_change_detection`; отчёт `.local/synthetic-weak-change-detection.json` содержит результаты двух независимо сгенерированных групп с одинаковым целевым уровнем ложных тревог.

Проверка различимости одновременных причин искусственной деградации через несколько измерителей запускается `python -m scripts.audit_synthetic_mixed_change_identification`. Отчёт `.local/synthetic-mixed-change-identification.json` включает ошибки диагностики и долю неопределённых результатов при нарушении предпосылок измерительной модели.

Учебная калибровка вероятностей с задержкой искусственных меток запускается `python -m scripts.audit_synthetic_delayed_calibration`. Отчёт `.local/synthetic-delayed-calibration.json` содержит Brier, log loss, ECE, accuracy и парные интервалы по двум группам траекторий.

Независимое повторение калибровки на другом искусственном генераторе запускается `python -m scripts.audit_synthetic_delayed_calibration_confirmation`. Отчёт `.local/synthetic-delayed-calibration-confirmation.json` содержит результаты неизменного протокола и отдельного сценария чередующихся условий.

Стресс-проверка калибровки при чередующихся искусственных условиях запускается `python -m scripts.audit_synthetic_calibration_switching`. Отчёт `.local/synthetic-calibration-switching.json` сравнивает прежний метод с постоянной вероятностью 0,5 при различных длительностях условий.

Проверка обнаружения устаревшей калибровки по завершённым искусственным меткам запускается `python -m scripts.audit_synthetic_stale_calibration`. Отчёт `.local/synthetic-stale-calibration.json` содержит чувствительность, ложные тревоги и интервалы бутстрепа по целым траекториям.

Учебный расчёт информационного предела скрытого марковского состояния выполняется `python -m scripts.audit_synthetic_hidden_state_limit`. Отчёт `.local/synthetic-hidden-state-limit.json` сравнивает точное запаздывающее состояние и искусственный независимый измеритель текущего состояния.

Проверка калибровки при редких, запаздывающих и выборочно отсутствующих искусственных метках запускается `python -m scripts.audit_synthetic_calibration_missing_labels`. Отчёт `.local/synthetic-calibration-missing-labels.json` отражает показатели вероятностей и количество доступных меток.

Пределы определимости частот исходов при выборочно отсутствующих искусственных метках проверяются `python -m scripts.audit_synthetic_missingness_identification`. Отчёт `.local/synthetic-missingness-identification.json` содержит охват фактических частот, ширину границ и чувствительность к предпосылке о механизме отбора.

Случайная контрольная разметка искусственных наблюдений проверяется `python -m scripts.audit_synthetic_random_label_audit`. Отчёт `.local/synthetic-random-label-audit.json` содержит одновременный охват частот и сокращение границ при трёх объёмах случайной разметки.

Независимое повторение на другом искусственном генераторе запускается `python -m scripts.audit_synthetic_random_label_audit_confirmation`. Отчёт `.local/synthetic-random-label-audit-confirmation.json` содержит проверку неизменного протокола при нелинейных, редких и смешанных исходах и новых механизмах пропусков.

Локальная лаборатория для проверки гипотез о криптовалютных рынках. Версия 0.7.0 добавляет портфельные издержки, архив стакана и хронологическую проверку Meta-Agent.

## Запуск в Windows

1. Для первоначальной сборки нужны 64-битный Python 3.14, Node.js 24 и pnpm 11 в `PATH`. На этой машине проверены Python 3.14.2, Node.js 24.22.3 и pnpm 11.25.0. На другой машине с установленным Node.js и npm pnpm можно установить командой `npm install --global pnpm@11`.
2. Откройте `Start-Lab.cmd` двойным щелчком или выполните `.\Start-Lab.cmd` из корня проекта. При первом запуске нужны интернет и свободное место для установки библиотек. Скрипт создаёт окружение в `.venv`, устанавливает зависимости и собирает интерфейс. При изменении версии или списков зависимостей он повторяет сборку.
3. Откройте [локальную лабораторию](http://127.0.0.1:8765/). Чтобы остановить сервер, нажмите Ctrl+C в окне запуска.

После сборки терминал запускается без интернета. Для обновления котировок требуется доступ к Binance. Скрипт запускает один сервер в текущем окне. Обёртка передаёт `-ExecutionPolicy Bypass` только новому процессу PowerShell, чтобы выполнить локальный скрипт, и не меняет политику системы.

| Команда PowerShell из корня | Действие |
|---|---|
| `.\Start-Lab.cmd -SetupOnly` | Установить зависимости и собрать интерфейс |
| `.\Start-Lab.cmd -Rebuild` | Пересобрать и запустить после правок или изменения зависимостей |
| `.\Start-Lab.cmd -Port 8766` | Запустить на другом порту, если порт 8765 занят |
| `.\.venv\Scripts\python.exe -m pytest -q` | Выполнить автоматические тесты |
| `.\.venv\Scripts\python.exe -m pip check` | Проверить совместимость установленных пакетов Python |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_daily_rotation` | Сравнить 18 правил дневной спотовой ротации и проверить выбранное правило по годам |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_rotation_agents` | Сравнить 16 связок агентов прежней дневной ротации и проверить выбранную связку на двух наборах пар |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_monthly_rotation` | Сравнить 16 вариантов по частоте прибыльных календарных месяцев и средней месячной доходности |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_five_percent` | Проверить цель +5% средней месячной доходности на споте, виртуальных фьючерсах и смешанных портфелях |
| `.\.venv\Scripts\python.exe -m scripts.check_five_percent_history` | Проверить зафиксированное правило на 2023–2024 годах и посчитать все трёх- и шестимесячные окна проверки 2026 года |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_adaptive_entries` | Сравнить адаптивный выбор времени входа на трёх и девяти парах с недельным лимитом и без него |
| `.\.venv\Scripts\python.exe -m scripts.audit_adaptive_returns` | Разложить итог по движению цен и издержкам и сравнить накопленную доходность на трёх и девяти парах |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_basket_confirmation` | Сравнить состав голосующих пар, распределение капитала, подтверждение входа и досрочный выход |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_channel_breakouts` | Проверить стратегию пробоя диапазона на трёх и девяти парах и сравнить перенос позиций через границы месяцев |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_channel_expansion` | Сравнить расширение корзины, распределение капитала и условный банк с эффективной ставкой 30% годовых |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_trend_agreement` | Проверить согласие трендов и разложить прибыль и убытки по отдельным сделкам |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_entry_quality` | Сравнить дополнительные фильтры входа и увеличение доли виртуального капитала |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_risk_history` | Сравнить лимиты 60%, 75% и 90% и другие режимы на ранней фьючерсной истории |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_bear_defense` | Проверить защиту прежнего сигнала с лимитом 90% на истории 2022 года |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_bounded_coordinator` | Сравнить ограниченное перераспределение между трендом и пробоем с фиксированными долями |
| `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_losses` | Разобрать убытки основного координатора по рынку, стратегиям и издержкам на локальных архивах после прогона `evaluate_bounded_coordinator`; выход в `.local/coordinator-loss-audit.json` |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_chop` | Проверить резерв, фильтр входов и паузу после пробоя на тех же архивах; итоговые метрики и помесячные ряды в `.local/coordinator-chop.json` |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_failed_breakout_reentry` | Сравнить повторный вход после ложного пробоя и исключение для сильного движения на трёх и девяти парах при трёх уровнях издержек; отчёт в `.local/failed-breakout-reentry.json` |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_trend_exit_guard` | Сравнить ранние выходы из трендовых лонгов, защитные условия и веса координатора по годам; отчёт в `.local/trend-exit-guard.json` |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_partial_guards` | Проверить частичное применение защитных правил и подтверждение только для повторных шортов; запуск после отчётов `evaluate_failed_breakout_reentry` и `evaluate_trend_exit_guard`, результат в `.local/partial-guards.json` |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_confirmation` | Сравнить три способа оценки отставания и пороги перераспределения |
| `.\.venv\Scripts\python.exe -m scripts.export_coordinator_operations` | Сформировать помесячную статистику и журнал операций с января по 14 декабря 2026 года |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_negative_months` | Разложить убыточные месяцы по причинам и сравнить плавное перераспределение |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_monthly_diversification` | Сравнить дополнительные виртуальные портфели по доходности и числу убыточных месяцев |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_bear_sleeve` | Проверить отдельный защитный шорт BTC, ETH и SOL на слабом рынке |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_shock_sleeve` | Сравнить продолжение резкого движения с входом после признака разворота |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_trailing_exits` | Сравнить выходы по откату в тренде и пробое с прежними выходами |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_breakout_confirmation` | Сравнить фильтры входа и раздельные выходы из лонгов и шортов |
| `.\.venv\Scripts\python.exe -m scripts.check_short_exit_robustness` | Проверить выход из шортов по откату при разных издержках, корзинах и порогах |
| `.\.venv\Scripts\python.exe -m scripts.check_trailing_exits_history` | Повторить проверку зафиксированного выхода 9% на 2020–2022 годах |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_2019` | Проверить основной координатор на ранней фьючерсной истории BTC и ETH |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_monthly_coordinator` | Сравнить помесячный выбор стратегии, фиксированные веса и равные доли |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_strategies_2023` | Повторить основные месячные исследования на истории 2023 года |
| `.\.venv\Scripts\python.exe -m scripts.evaluate_intraday_evolution` | Сравнить внутридневных агентов, эволюционный и случайный подбор, оборот и месячный порог +5% |

Эксперимент с адаптивными входами использует те же публичные часовые архивы Binance USDⓈ-M. Отчёт `.local/adaptive-entries.json` содержит даты, пары и оценки всех входов, результаты по месяцам и максимальное число входов за неделю UTC.

Аудит использует зафиксированное правило из `.local/adaptive-entries.json` и при первом запуске скачивает историю шести дополнительных контрактов за 2025 год. В `.local/adaptive-forced-audit.json` сохраняются события принудительного закрытия, 30 вариантов настройки каждой корзины, результаты выбранных правил и контрольный портфель 50/50. Подбор проводится на 2025 году, проверка — на январе–ноябре 2026 года. Результаты прежнего аудита находятся в `.local/adaptive-return-audit.json`.

Отчёт `.local/basket-confirmation.json` использует те же снимки. В нём сохранены варианты подбора на 2025 году, помесячная проверка 2026 года и сравнение выхода по ослаблению сигнала на трёх парах за 2024 год.

Отчёт `.local/channel-breakouts.json` использует снимок часовых фьючерсов для ретроспективной проверки 2023–2024 годов и архивы трёх и девяти пар за 2025–2026 годы. В отчёте сохранены все 24 варианта подбора, зафиксированная стратегия, сравнение с прежним правилом и календарное сравнение.

Проверка расширения корзины сохраняет отчёт в `.local/channel-expansion.json`. При первом запуске она загружает недостающие архивы за 2024 год. Условный банк служит расчётным ориентиром с ежемесячной капитализацией и эффективной годовой ставкой 30%.

Отчёт `.local/trend-agreement.json` сохраняет итоги подбора на 2025 году, последующий прогон и журнал сделок с вкладом движения цены, комиссии, спреда, проскальзывания и фандинга. Время сигналов и исполнений указано в UTC.

Проверка качества входов использует зафиксированное правило из `.local/trend-agreement.json` и записывает в `.local/entry-quality.json` результаты с обычными и повышенными издержками, просадку и долю сделок с неблагоприятным движением цены.

Отчёт `.local/risk-history.json` использует указанные два локальных отчёта, а при первом запуске дополняет архив фьючерсов для 2020–2022 годов. Из 2020 года в сравнение входят октябрь–декабрь из-за даты появления SOLUSDT и прогрева признаков.

Основной виртуальный режим — «90 часов · подтверждение тренда BTC» на BTC, ETH и SOL. Стратегия пропускает трендовый лонг при 12-часовом развороте BTC и слабом недельном тренде. Координатор выделяет 75% рабочего бюджета выбранной стратегии, при нейтральном сигнале доли равные. После двух убыточных месяцев подряд в режиме 60/40 половина бюджета на следующий месяц уходит в резерв. Режим открывается первым в «Симуляторе» и «Аналитике».

В «Портфеле» и «Симуляторе» откройте таблицу «Сравнение портфелей симуляции». Координаторы 75/25 и 60/40 отображаются рядом с контрольными стратегиями. При перемещении курсора они показывают виртуальные позиции на момент последней доступной закрытой часовой свечи. Суммы нормируются к стартовому бюджету эксперимента, открытая экспозиция переносится с начала интервала. Координаторы используют фьючерсы BTC, ETH и SOL и повышенные издержки. Контрольные стратегии используют спот и настройки выбранного эксперимента.

Команда `python -m scripts.export_coordinator_replay` собирает локальный часовой архив из сохранённых данных исследования. Для получения закрытых декабрьских свечей из публичного источника можно указать `--through 2026-12-18T19:00Z`. Архив `.local/coordinator-replay-v1.json.gz` создаётся рядом с базой по умолчанию. Вне покрытия строки сообщают об отсутствии данных.

Команда `python -m scripts.observe_coordinator_forward` фиксирует текущую часовую точку виртуального координатора, а `--watch` записывает следующие закрытые часы до окончания поддерживаемого декабрьского периода. Журнал `.local/coordinator-forward-observations.jsonl` сохраняет время получения, задержку, пропуски и проверки неизменности всех записанных балансов. Команда `--status` показывает число закрытых часов, долю наблюдений, записанных в первые 10 минут после закрытия, пропуски и состояние процесса. Это последовательное наблюдение за готовым виртуальным расчётом с моделью исполнения архива. Результат между точками с пропущенными часами включает архивный пересчёт этих часов.

Обновлённый гибрид отображается в таблице сравнения под именем «Гибрид 75/25 с новым выходом». В «Симуляторе» задайте даты UTC через «Новый эксперимент» и запустите воспроизведение. В разделе «Портфель» можно выбрать гибрид в списке условных исполнений.

Команда `python -m scripts.evaluate_coordinator_hybrid` сравнивает гибрид с основным координатором и кандидатами А и Б. Сбалансированный вариант использует семидневный пробой для входа в лонг, когда BTC выше своей средней за 30 дней и его суточный тренд положительный. В остальных случаях вход использует 14-дневный диапазон. Шорты закрываются по трёхдневному диапазону с действующей проверкой раннего выхода. Результаты по месяцам и искусственным медвежьим годам сохраняются в `.local/coordinator-hybrid.json`.

Команда `python -m scripts.evaluate_coordinator_hybrid --refine` сравнивает небольшие поправки к гибриду. Вариант с наибольшей доходностью закрывает шорт при пересечении более низкого из двух порогов: трёхдневного максимума или суточного максимума плюс 2%. В отчёте `.local/coordinator-hybrid-refinement.json` он записан под ключом `daily_exit_with_2pct_buffer`.

Команда `python -m scripts.evaluate_hybrid_synthetic_years` проверяет замороженные правила на семи искусственных рыночных сценариях. Для каждого сценария генерируются шесть ценовых траекторий без разрывов. У всех стратегий внутри одного прогона общие свечи, повышенные издержки и 45 дней прогрева. Сводка и месячные результаты сохраняются в `.local/hybrid-synthetic-ordinary-years.json`.

Команда `python -m scripts.evaluate_hybrid_baskets` сравнивает корзины из 3, 6 и 9 монет за январь 2023 – ноябрь 2026 на архивных свечах. В начале каждого месяца бюджет каждой составляющей делится поровну между монетами корзины. Результаты сохраняются в `.local/hybrid-basket-comparison.json`.

Команда `python -m scripts.evaluate_coordinator_combination` проверяет сочетания входов и выходов основного координатора и обновлённого гибрида. Поиск кандидата использует октябрь 2020 – декабрь 2024. В `.local/coordinator-combination.json` сохраняются сравнение по месяцам и результаты финальных вариантов на двух наборах искусственных лет.

Команда `python -m scripts.evaluate_hybrid_signal_losses` разбирает результат основного гибрида на движение цены, торговые издержки и фандинг. Она также сравнивает фильтры входа и ранний выход из ложного пробоя. Помесячный отчёт сохраняется в `.local/hybrid-signal-losses.json`.

Флаг `--refine-defensive` сравнивает параметры защитного гибрида с подтверждением трендовых лонгов и ранним выходом из ложного пробоя. Результаты сохраняются в `.local/hybrid-defensive-refinement.json`.

Флаг `--adaptive-defensive` проверяет пороги по волатильности, разные пороги для лонгов и шортов и минимальную величину встречного движения BTC. Сравнение с фиксированными порогами сохраняется в `.local/hybrid-defensive-adaptive.json`.

Команда `python -m scripts.evaluate_defensive_fictional_years` проверяет основной защитный гибрид 0,50% на 36 новых искусственных траекториях. Правила заморожены. Координатор и прежний гибрид проходят те же сценарии. Почасовые свечи формируются без разрывов, доходности после повышенных издержек сохраняются в `.local/defensive-fictional-years.json`.

Команда `python -m scripts.audit_defensive_market_regimes` раскладывает доходность на движение цены, издержки и фандинг. Она сравнивает четыре фильтра входа по направленности недельного движения BTC. Итоги сохраняются в `.local/defensive-market-regime-audit.json`.

Команда `python -m scripts.evaluate_defensive_profit` сравнивает параметры входа и выхода защитного гибрида и паузы после ложного пробоя. Проверка охватывает 74 исторических месяца и 36 искусственных лет для финалистов. Отчёт сохраняется в `.local/defensive-profit-comparison.json`.

Команда `python -m scripts.evaluate_defensive_90h_drawdown` сравнивает просадки по ежедневной стоимости портфеля для варианта 90 часов. Она проверяет ранние выходы, уменьшение размера позиции по волатильности и постоянные ограничения размера. Отчёт сохраняется в `.local/defensive-90h-drawdown.json`.

Флаг `--keep-return` проверяет выборочный пропуск входов при резких движениях и при просадке расчётной копии базового портфеля за последние семь дней. Размер позиции и доли стратегий берутся из исходного режима. Отчёт сохраняется в `.local/defensive-90h-keep-return.json`.

Команда `python -m scripts.validate_defensive_promotion` проверяет версию 90 часов с фильтром и паузой перед возможным назначением основной. Проверка измеряет почасовую просадку, чувствительность к издержкам и результаты на новых искусственных траекториях. Итог сохраняется в `.local/defensive-promotion-validation.json`.

Команда `python -m scripts.evaluate_filtered_coordinator_limits` проверяет механические ограничения риска для основного режима. В сравнении есть лимиты размера позиции, паузы и выход до конца месяца при достигнутом убытке. Отчёт сохраняется в `.local/filtered-coordinator-risk-limits.json`.

Команда `python -m scripts.evaluate_filtered_trend_forecast` сравнивает подтверждение трендовых лонгов и прогнозы по закрытым свечам. На каждом историческом месяце модель обучается на уже завершённых базовых сделках. Итоги исторического сравнения и искусственных сценариев сохраняются в `.local/filtered-trend-forecast.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_primary_synthetic_years` проверяет прежний режим подтверждённого тренда BTC на 35 вымышленных годах. Для текущего основного режима используется проверка поиска аналогов, описанная ниже.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_regime_defense` сравнивает защитные фильтры входа и досрочные выходы на архивной истории и 70 вымышленных годах. Сводка и результаты отдельных прогонов сохраняются в `.local/coordinator-regime-defense.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_failed_entries` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_range_reserve` проверяют ранний выход с возможностью возврата и отдельный сигнал для денежного резерва. Правила отбираются по истории до 2025 года. Итоги поздней истории и искусственных лет сохраняются в `.local/coordinator-failed-entries.json` и `.local/coordinator-range-reserve.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_confirmed_false_break` проверяет сигнал для резерва после закрытия двух свечей внутри пробитого диапазона. Результаты по истории и искусственным годам сохраняются в `.local/coordinator-confirmed-false-break.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_forecast_execution` проверяет подтверждение входов и отдельно пересчитывает оборот и издержки текущего режима при взаимозачёте одновременных исполнений. Результаты сохраняются в `.local/coordinator-forecast-execution.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_entry_value` проверяет отбор входов по регрессии ожидаемого итогового результата или движения против позиции. Модели обучаются перед каждым месяцем по уже закрытым контрольным сделкам. Отчёт сохраняется в `.local/coordinator-entry-value.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_relative_pairs` сравнивает самостоятельную парную стратегию на BTC, ETH и SOL с основным координатором. Сводка по истории и искусственным годам сохраняется в `.local/coordinator-relative-pairs.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_spot_futures_route` сравнивает исполнение одних и тех же сигналов координатора на фьючерсах и на споте с фьючерсами. Для сравнения используются только полностью совпадающие месяцы локальных архивов. Отчёт сохраняется в `.local/coordinator-spot-futures-route.json`.

Флаг `--validate` повторяет сравнение с четырьмя сочетаниями издержек площадок и записывает отдельный отчёт `.local/coordinator-spot-futures-route-validation.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_break_retry` проверяет подтверждение повторного входа в ту же сторону после фактически исполненного и закрытого ложного пробоя. Отчёт по архивной истории и вымышленным годам сохраняется в `.local/coordinator-break-retry.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_month_carry` сравнивает календарное закрытие с удержанием ранее открытых позиций в последние сутки месяца и переносом совпадающего объёма через границу месяца. Отчёт сохраняется в `.local/coordinator-month-carry.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_winner_extension` проверяет продление прибыльных позиций. Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_wide_baskets` сравнивает корзины из 3, 6 и 9 монет за совпадающие месяцы. Отчёты сохраняются в `.local/coordinator-winner-extension.json` и `.local/coordinator-wide-baskets.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_selective_baskets`, `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_pullback_entry` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_shock_reserve` проверяют выборочную корзину, ожидание отката перед входом и сделки на свободный резерв после резкого движения. Отчёты создаются в `.local` с именами `coordinator-selective-baskets.json`, `coordinator-pullback-entry.json` и `coordinator-shock-reserve.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_adaptive_venue` проверяет выбор площадки перед лонгом по фандингу и разнице последних закрытых цен. Отчёт сохраняется в `.local/coordinator-adaptive-venue.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_adaptive_short_exit` сравнивает постоянные и адаптивные окна канала для выхода из шортов. Отчёт сохраняется в `.local/coordinator-adaptive-short-exit.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_primary_adaptive_synthetic_years` сравнивает основной адаптивный режим с фиксированным окном 90 часов на 42 вымышленных годах. Отчёт сохраняется в `.local/coordinator-adaptive-short-fresh-years.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_confirmed_range` проверяет сделки на резерв после повторных разворотов у обеих границ диапазона. Отчёт сохраняется в `.local/coordinator-confirmed-range.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_range_edge` и `.\.venv\Scripts\python.exe -m scripts.evaluate_range_forecast` проверяют самостоятельную торговлю в диапазоне. Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_range_forecast_robustness` и `.\.venv\Scripts\python.exe -m scripts.evaluate_range_stability_gate` проверяют отобранный прогноз на нерегулярных диапазонах и переходах в тренд. Отчёты сохраняются в `.local` под соответствующими именами с дефисами.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_range_combination` проверяет сделки на резерв и пропуск конфликтующих входов активного координатора. С флагом `--irregular` она повторяет сравнение на нерегулярных боковиках. Отчёты сохраняются в `.local/coordinator-range-combination.json` и `.local/coordinator-range-combination-irregular.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_volatility_compression` и `.\.venv\Scripts\python.exe -m scripts.evaluate_slow_directional` сравнивают две самостоятельные стратегии с основным координатором. Отчёты сохраняются в `.local/volatility-compression.json` и `.local/slow-directional.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_basis_convergence` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_funding_gate` проверяют схождение цен спота и фьючерса и фильтр неблагоприятного фандинга. Отчёты сохраняются в `.local/basis-convergence.json` и `.local/coordinator-funding-gate.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_whipsaw_gate` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_whipsaw_exit` сравнивают пропуск входов и ускоренный выход из шортов после смен направления. Для проверки выхода на нерегулярных боковиках повторите вторую команду с флагом `--irregular` после основного прогона.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_calibrated_forecast`, `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_trade_flow` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_model_reliability` сравнивают вероятностные прогнозы входов, признаки публичного часового потока сделок и фильтр качества прошлых прогнозов. Архив потока и отчёты сохраняются в `.local`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_pooled_learning` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_similar_trades` проверяют совместное обучение агентов, больший вес недавних наблюдений и прогноз по сходным завершённым сделкам. Флаг `--irregular` второй команды повторяет проверку отобранного правила на нерегулярных боковиках.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_context_neighbors` сравнивает обычный и контекстный поиск аналогов на одинаковых исторических и демонстрационных выборках. Результаты и качество вероятностных прогнозов сохраняются в `.local/coordinator-context-neighbors.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_neighbors_validation` повторяет проверку двух фиксированных моделей на 56 новых искусственных траекториях и рассчитывает парные различия с условными интервалами бутстрэпа внутри групп сценариев. Отчёт сохраняется в `.local/coordinator-neighbors-validation.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_forecast_quality` проверяет ранжирование и калибровку прогнозов, неопределённость Brier score при пересэмплировании месяцев и влияние хронологии закрытия сделок на фильтр доверия. Отчёт сохраняется в `.local/coordinator-forecast-quality-audit.json`. Для повторной проверки с исправленной хронологией используется `--report .local/coordinator-neighbors-validation-chronological.json` у команды `evaluate_coordinator_neighbors_validation`.

Команды `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_forecast_targets` и `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_dense_forecasts` раздельно оценивают чистый результат, направление на выходе и направление через 24/72 часа, а также сравнивают обучение по входам с обучением на ежедневных наблюдениях. Отчёты сохраняются в `.local/coordinator-forecast-targets.json` и `.local/coordinator-dense-forecasts.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_research_hypotheses` сравнивает согласие моделей, дополнительный архив потока сделок, специализацию по ролям и отдельные оценки длительности и величины движения. Используются имеющиеся локальные архивы; покрытие стаканом фиксируется отдельно. Отчёт сохраняется в `.local/coordinator-research-hypotheses.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_distribution_shift` измеряет изменение признаков и качество прогнозов по заранее определённым группам рыночных состояний. Отчёт сохраняется в `.local/coordinator-distribution-shift.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_forecast_intervals` оценивает интервалы прогноза по скользящей выборке завершённых сделок и повторяет проверку на семи новых искусственных годах. Отчёт сохраняется в `.local/coordinator-forecast-intervals.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_tail_intervals` сравнивает симметричные, асимметричные и нормированные интервалы прогнозирования, включая частоту превышения верхней границы, на исторической выборке и 14 новых искусственных годах. Отчёт сохраняется в `.local/coordinator-tail-intervals.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_result_concentration` измеряет концентрацию результатов по месяцам и условную неопределённость при парном пересэмплировании блоков месяцев фиксированных режимов. Отчёт сохраняется в `.local/coordinator-result-concentration.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_online_calibration` проверяет адаптивную калибровку вероятностей по известным исходам, сравнивая её с историческими и недавними частотами. Флаг `--fresh` запускает независимую группу из 14 искусственных лет и сохраняет отдельный отчёт `.local/coordinator-online-calibration-fresh.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_causality` изменяет искусственные данные после заданного момента и проверяет неизменность предшествующих признаков, сигналов, параметров распределения и стоимости виртуальных счетов. Отчёт `.local/coordinator-causality-audit.json`; при нарушении причинности команда завершается с ненулевым кодом.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_clustered_learning` проверяет концентрацию виртуальных входов во временных блоках и сравнивает обучение с равными суммарными весами дневных и трёхдневных групп. Отчёт `.local/coordinator-clustered-learning.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_instrument_transfer` сравнивает модели с идентичностью инструмента, без неё и без обучающих исходов проверяемого инструмента на одинаковых виртуальных входах. Отчёт `.local/coordinator-instrument-transfer.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_final_comparison` повторно проверяет пять фиксированных вариантов координатора на одинаковой истории и независимой группе из 28 искусственных лет, сохраняет статистику по календарным годам и историю остальных опубликованных режимов. Отчёт `.local/coordinator-final-comparison.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_negative_control` проводит отрицательный контроль на 12 случайных искусственных годах без условного среднего направления и сравнивает оценку направления с нейтральной вероятностью. Отчёт `.local/coordinator-negative-control.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_signal_detection` проверяет обнаружение зависимости соседних часовых изменений на искусственных положительных и отрицательных контролях и измеряет соответствие архивным виртуальным входам. Флаг `--fresh` использует вторую группу из 48 искусственных рядов. Отчёты `.local/coordinator-signal-detection.json` и `.local/coordinator-signal-detection-fresh.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_multiscale_dependence` проверяет зависимость неперекрывающихся часовых, шестичасовых и суточных изменений с общей поправкой на множественные проверки. Отчёт сохраняется в `.local/coordinator-multiscale-dependence.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_historical_attribution` сверяет опубликованные виртуальные доходы и потери по годам и источникам издержек. Суммы выражаются в процентных пунктах капитала на начало соответствующего периода. Отчёт `.local/coordinator-historical-attribution.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_primary_irregular` проверяет основной режим поиска аналогов и фиксированные контрольные варианты на 18 новых нерегулярных искусственных годах. Отчёт `.local/coordinator-primary-irregular-fresh.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_primary_forecasts` повторяет зафиксированные исторические и искусственные сценарии, сверяет входы по инструментам и оценивает охват прогнозов, пропущенные виртуальные сделки и качество прогнозов по ролям. Для текущего основного режима используется флаг `--both` и отчёт `.local/coordinator-primary-forecast-audit-both.json`. Без флага сохраняется воспроизводимость исследования трендового варианта и отчёта `.local/coordinator-primary-forecast-audit.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_analogue_roles` сравнивает фиксированные варианты оценки аналогов по ролям на 74 исторических месяцах, 28 стандартных и 12 нерегулярных искусственных годах. Отчёт `.local/coordinator-analogue-roles.json`. Ключ `--fresh` сохраняет независимую проверку на 60 искусственных годах в `.local/coordinator-analogue-roles-fresh.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_specialist_analogues` сравнивает общий, контекстный и раздельный поиск аналогов. Ключ `--mixed` проверяет смешанную модель на 40 новых искусственных годах. Отчёты `.local/coordinator-specialist-analogues.json` и `.local/coordinator-mixed-analogues.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_return_objective` сравнивает вероятность положительного виртуального исхода с прогнозом его величины при одинаковом контроле доверия и проверяет качество оценки значения. Ключ `--fresh` повторяет испытание на другой группе из 60 искусственных лет. Отчёты `.local/coordinator-return-objective.json` и `.local/coordinator-return-objective-fresh.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_context_range_combination` сравнивает фиксированные сочетания контекстного и диапазонного фильтров на одинаковых виртуальных входах. Ключ `--fresh` проверяет новую независимую группу из 60 искусственных лет после первой группы из 40. Отчёты `.local/coordinator-context-range-combination.json` и `.local/coordinator-context-range-combination-fresh.json`.

Ключ `--thresholds` сравнивает ранее определённые уровни подтверждения прогноза в совместной модели, а `--trend-study` — вариант совместной оценки трендовой роли. Каждый эксперимент имеет отдельные группы искусственных траекторий и отчёты `.local/coordinator-context-range-thresholds*.json` и `.local/coordinator-context-range-role-study*.json`. Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_joint_filter` сверяет разницу результатов с пропущенными и общими виртуальными входами по ролям. Отчёт `.local/coordinator-joint-filter-audit.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_joint_neighbor_count` проверяет чувствительность основного режима к размеру выборки аналогов на одинаковых виртуальных входах и фиксированных искусственных сценариях. Ключ `--fresh` повторяет проверку на второй независимой группе. Отчёты `.local/coordinator-joint-neighbor-count*.json`.

Ключ `--ensemble` у этой команды проверяет равновесное усреднение прогнозов трёх уже фиксированных моделей. Для него предусмотрены отдельные независимые искусственные выборки и отчёты `.local/coordinator-joint-neighbor-ensemble*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_joint_calibration` проверяет калибровку вероятностей действующего виртуального агента на неизменных теневых наблюдениях. Ключ `--fresh` повторяет проверку на независимой группе. Отчёты `.local/coordinator-joint-calibration*.json` включают Brier score, логарифмическую ошибку, калибровку по ролям и интервалы парной разницы по искусственным годам.

Ключ `--transitions` запускает отдельный аудит на искусственных переходах между направленным движением и боковиком. Отчёты `.local/coordinator-joint-transitions*.json` разделены по времени формирования прогноза до и после перехода.

Ключ `--fast-study` сравнивает ускоренную калибровку по давности завершённых наблюдений и поправку на недавние ошибки, используя новые искусственные траектории. Отчёты `.local/coordinator-joint-fast*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_virtual_regime_detection` проверяет обнаружение изменений в искусственных бинарных последовательностях, включая оценку дисперсии по неперекрывающимся блокам. Отчёт `.local/virtual-regime-detection-block.json` содержит частоту ложных тревог, задержку и зависимость результатов от серийности наблюдений.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_virtual_sequence_forecasts` сравнивает четыре вероятностные модели на новых искусственных бинарных последовательностях с разными задержками доступности исходов. Отчёт `.local/virtual-sequence-forecasts.json` включает ошибки прогнозов и парные статистические интервалы по фазам.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_virtual_latent_state` проверяет вероятностную модель скрытых состояний и смесь прогнозов при задержке наблюдений. Отчёт `.local/virtual-latent-state.json` содержит результаты независимых искусственных сценариев.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_virtual_expert_mixture` сравнивает два способа объединения пяти вероятностных моделей на новых искусственных последовательностях. Отчёт `.local/virtual-expert-mixture.json` включает парные сравнения с прежней моделью скрытых состояний при задержках 1, 5 и 20 наблюдений.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_cold_start` сравнивает пустую и архивную начальную историю виртуального модуля аналогов при общих фиксированных правилах и искусственной предварительной истории свечей. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/coordinator-cold-start*.json` включают охват прогнозов по кварталам и парные результаты виртуального воспроизведения.

Ключ `--synthetic-prior` добавляет начальную историю из трёх отдельных искусственных обучающих лет и проверяет её на новых траекториях. Отчёты `.local/coordinator-synthetic-prior*.json` содержат сравнение трёх способов инициализации.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_memory_cutoff` проверяет воспроизведение января 2024 — ноября 2026 с архивом аналогов до 2024 года, замороженным архивом и пустым архивом. Помесячные и годовые результаты находятся в `.local/coordinator-memory-cutoff-2024.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_component_contribution` сравнивает базовый виртуальный координатор, контекстный прогноз, диапазонный прогноз в трендовой роли и их комбинацию. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/coordinator-component-contribution*.json` включают историческую атрибуцию и сравнение искусственных сценариев.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_forecasts` измеряет ошибки 48-часового диапазонного прогноза на неперекрывающихся наблюдениях исторических и искусственных рядов. Ключ `--fresh` повторяет искусственную оценку на независимой выборке. Отчёты `.local/virtual-range-forecast-audit*.json`.

Ключ `--normalized-study` проверяет прогноз нормализованного по наблюдаемой волатильности результата на новых искусственных рядах с повышенным масштабом движения и историческом контрольном периоде. Отчёты `.local/virtual-range-normalized*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_reversion` сравнивает диапазонный прогноз при исходном, ослабленном и отсутствующем искусственном возврате к среднему. Ключ `--fresh` повторяет проверку на независимых seed. Отчёты `.local/virtual-range-reversion*.json`.

Ключ `--reliability` сравнивает оценку надёжности по ранее завершённым наблюдениям с фиксированными вероятностными моделями на новых искусственных траекториях. Отчёты `.local/virtual-range-reliability*.json` содержат ошибки, охват и месячные коэффициенты диагностического прогноза.

Ключ `--multiscale` сравнивает короткую, длинную и консервативную оценки надёжности с учётом месячных блоков. Результаты сохраняются в `.local/virtual-range-multiscale*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_instrument_transfer` проверяет прогноз диапазона с общей историей, отдельной историей инструмента и исключением его обучающих целевых значений. Ключ `--fresh` повторяет искусственную оценку на независимых seed. Отчёты `.local/virtual-range-instrument-transfer*.json`.

Ключ `--partial-pool` сравнивает частично объединённую модель и равновесную смесь общего и индивидуального прогнозов. Результаты сохраняются в `.local/virtual-range-partial-pool*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_direction` сравнивает прогноз направления, историческую частоту, нейтральную вероятность и направление численного прогноза на общих наблюдениях. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-range-direction*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_horizons` сравнивает 12-, 24- и 48-часовые вероятностные прогнозы на общих неперекрывающихся точках наблюдения. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-range-horizons*.json` включают парные интервалы ошибки.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_horizon_phases` проверяет прогнозы при четырёх временных смещениях и отдельно по инструментам. Ключ `--fresh` повторяет независимые искусственные сценарии. Отчёты `.local/virtual-range-horizon-phases*.json`.

После обеих проверок команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_selection` оценивает хронологический выбор прогнозного варианта, независимую проверку и чувствительность к удалению лучших блоков. Результат `.local/virtual-range-selection-audit.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_block_training` сравнивает обучение с пересекающимися целевыми периодами, усиленной регуляризацией и ансамблем неперекрывающихся обучающих блоков. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-range-block-training*.json` включают интервалы по месячным и годовым блокам.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_feature_groups` проверяет вклад групп признаков и контроль с перемешанными завершёнными целевыми наблюдениями. Ключ `--fresh` повторяет искусственную оценку на независимых seed. Отчёты `.local/virtual-range-feature-groups*.json`.

Ключ `--relative-study` сравнивает относительные признаки инструмента, отклонения от общих движений и локальные характеристики распределения цен. Отчёты `.local/virtual-range-relative-features*.json`.

Команды `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_learning_design --experiment history` и `--experiment model` сравнивают соответственно состав и длину обучающей истории, а также линейные и нелинейные модели. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-range-learning-*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_range_uncertainty` проверяет эмпирическое покрытие и ширину прогнозных интервалов на архивных и искусственных наблюдениях. Ключ `--fresh` повторяет независимое испытание. Отчёты `.local/virtual-range-uncertainty*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_transitions` сравнивает оценку прогнозных интервалов при резком изменении масштаба искусственных наблюдений. Ключ `--fresh` повторяет независимую проверку. Отчёты `.local/virtual-uncertainty-transitions*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_repeated` проверяет объединение короткой и длинной оценок прогнозных интервалов при повторных и редких искусственных изменениях волатильности. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-uncertainty-repeated*.json`.

Ключ `--robust` добавляет оценку масштаба по абсолютным движениям и отдельный контроль с изолированными ценовыми разрывами. Отчёты `.local/virtual-uncertainty-robust*.json`.

Ключ `--asymmetric` проверяет раздельную оценку нижней и верхней границ интервалов на новых искусственных траекториях с направленными скачками. Отчёты `.local/virtual-uncertainty-asymmetric*.json` включают частоту ошибок обеих границ и парные интервалы ошибки.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_instruments` сравнивает общую и индивидуальные оценки интервалов при неоднородной волатильности инструментов. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-uncertainty-instruments*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_extremes` проверяет эмпирическое покрытие 95%- и 99%-интервалов при искусственных редких и сгруппированных скачках. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-uncertainty-extremes*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_clusters` измеряет повторные выходы из прогнозных интервалов на неперекрывающихся виртуальных наблюдениях. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-uncertainty-clusters*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_uncertainty_online` сравнивает периодическую и последовательную калибровку виртуальных интервалов, учитывая момент завершения каждого наблюдения. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-uncertainty-online*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_virtual_joint_uncertainty` проверяет одновременное покрытие виртуальных прогнозных интервалов трёх коррелирующих инструментов и сравнивает совместную оценку с раздельной. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/virtual-joint-uncertainty*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.audit_coordinator_reversion_stress` проверяет виртуальные портфели с фиксированными компонентами на новых искусственных траекториях с тремя уровнями возврата к среднему. Ключ `--fresh` запускает независимую выборку. Отчёты `.local/coordinator-reversion-stress*.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.compare_coordinator_entry_minutes` сравнивает цену исполнения одного часового сигнала при задержках по локальным минутным фьючерсным свечам. Отчёт сохраняется в `.local/coordinator-entry-minutes.json`.

Флаг `--binance` скачивает только дневные архивы минутных свечей, необходимые для проверки входов. Отчёт по цене и издержкам входа сохраняется в `.local/coordinator-entry-minutes-binance.json`.

Команда `.\.venv\Scripts\python.exe -m scripts.evaluate_coordinator_optional_minutes` использует этот отчёт для сравнения портфельной доходности девяти правил с пропуском входа. Итоги сохраняются в `.local/coordinator-optional-minutes-portfolio.json`.

Секция `exposure_comparison_all_years` сравнивает лимит 90% с использованием до 100% выделенной доли в одной или обеих стратегиях. Все варианты используют прежние сигналы, корректировку размера по волатильности и полное виртуальное обеспечение.

Секция `improvement_comparison` сравнивает фиксированные доли тренда от 40% до 65% при лимитах 100/100, а также частичный уход в деньги в начале месяца по результатам завершённых месяцев.

Отчёт `.local/bounded-coordinator.json` хранит доли и оценку координатора для каждого месяца. Команда пересчитывает исходные стратегии, если старый отчёт ещё не содержит отдельные результаты тренда и пробоя при лимите 100%.

Отчёт `.local/coordinator-confirmation.json` проверяет альтернативы для основного координатора на тех же месячных результатах отдельных стратегий. Для запуска используется `.local/bear-defense.json` с рядами `trend100` и `always_breakout100`.

Экспорт использует даты UTC и создаёт `.local/coordinator-operations-2026.json` для двух настроек и двух сценариев издержек, а также `.local/coordinator-operations-2026.csv` для порога 0,5 п.п. при обычных издержках. На 14 декабря незакрытые позиции переоцениваются по последней часовой свече. Плановое закрытие неполного месяца в журнал не записывается. Суммы закрытий в CSV масштабированы по выделенной доле и капиталу на начало месяца.

Файл `.local/negative-months.json` хранит вклады стратегий, движения цены, издержек и фандинга по убыточным полным месяцам 2026 года. Денежное разложение использует 2 500 виртуальных ₽ на начало каждого месяца.

Файл `.local/monthly-diversification.json` сопоставляет координатора с выделением 10%, 20% или 30% бюджета на дополнительный режим. Он использует локальные отчёты координатора, ранней фьючерсной истории и сравнения стратегий за 2023 год.

Файл `.local/bear-sleeve.json` содержит сравнение координатора и защитных шортов, включая январь, февраль и июль 2026 года. Для запуска используется отчёт `.local/coordinator-confirmation.json`.

Файл `.local/shock-sleeve.json` содержит отдельное сравнение коротких сделок после резкого движения. При условном выделении средств доля определяется до первого входа месяца по закрытым свечам. Не выделенная этому режиму часть капитала остаётся у координатора. Используются те же часовые архивы и прежний отчёт координатора.

Файл `.local/trailing-exits.json` содержит сравнение 16 сочетаний выходов. Порог отслеживается на закрытом часе, исполнение происходит на следующем открытии. После выхода прежняя серия сигнала блокируется до его смены.

Файл `.local/breakout-confirmation.json` сравнивает контроль, фильтр объёма и согласия рынка, а также выход по откату только для лонгов или только для шортов. `.local/breakout-confirmation-months.csv` содержит помесячные ряды с октября 2020 по ноябрь 2026 года при обычных и повышенных издержках.

Файл `.local/short-exit-robustness.json` сравнивает прежний выход и откат 9% только для шортов пробоя. В отчёте есть три сценария издержек, корзины из трёх и девяти пар, интервалы блочного бутстрепа, скользящие двенадцатимесячные окна и результаты без месяца с наибольшим преимуществом.

Файл `.local/trailing-exits-history.json` фиксирует дополнительную проверку выхода 9% на ранней фьючерсной истории и критерий перевода в основной режим.

Отчёт `.local/coordinator-2019-20.json` показывает отдельную корзину BTC и ETH. За 2019 год проверяется только период с открытия 24 декабря до открытия 31 декабря UTC. Полный 2020 год использует три первых месяца для накопления истории координатора с равными долями, затем включает перераспределение. Для расчёта фандинга старого архива используется открытие часовой mark-свечи.

Отчёт `.local/monthly-coordinator.json` сохраняет оценки координатора, доли капитала и чистую доходность каждого месяца. Выбор производится по завершённым месяцам, а затраты на каждую стратегию уже учтены в её месячном результате.

Отчёт `.local/strategy-comparison-2023.json` содержит результаты с обычными и повышенными издержками. При первом запуске загружаются недостающие часовые архивы. Хедж и его комбинации пропускают март из-за пропуска часового спота в публичном источнике. Месячный координатор использует январь–июнь для накопления истории и оценивается с июля.

В «ИИ-агенты» → «Исследования» → «Портфель после издержек» выберите «Внутридневные агенты и эволюция». Первый запуск загружает недостающие публичные снимки Binance USDⓈ-M, последующие используют локальные архивы. Исследование выполняет поиск последовательно на CPU. Ctrl+C останавливает расчёт. После каждого поколения скрипт атомарно сохраняет контрольную точку в `.local/intraday-evolution-search.json`; повторный запуск с тем же кодом поиска, симулятора и обучающим снимком продолжает с завершённого поколения. Итоговый файл `.local/intraday-evolution.json` содержит параметры, результаты валидации, помесячные ряды, издержки и хеши источников.

Историческая проверка сохраняет результат в `.local/five-percent-history.json`. Для первого прогона нужен доступ к публичному архиву Binance. Отдельный снимок хранит часовые цены и историю фандинга за 2023–2024 годы. Если в ответе отсутствует расчётная цена фандинга, для выплаты в первую минуту часа используется цена открытия соответствующей часовой свечи mark price. Такие записи помечены в снимке.
| `.\.venv\Scripts\python.exe -m scripts.evaluate_residual_reversal` | Проверить покупку после отклонения от двух других монет и сопоставить с прежней дневной ротацией |

Дневная ротация использует исследовательское окружение из `requirements-research.txt`. При первом прогоне команда сохраняет публичные дневные свечи Binance Spot в `.local/daily-rotation-spot.json`. Повторный прогон использует тот же снимок и проверяет его SHA-256. В `.local/daily-rotation.json` сохраняются результаты подбора за 2021–2022 годы, зафиксированное правило, результаты за 2023–2024 годы и дополнительная проверка за 2025 год и январь–ноябрь 2026 года. Каждый период начинается с 2 500 виртуальных ₽. Расписание пересмотра отсчитывается от первого дня окна. Позиции закрываются на открытии последнего дня UTC.

Эксперимент с отклонением цены использует то же окружение и тот же снимок. При первом запуске команда также загружает отдельный снимок за 1–13 декабря 2026 года. Отчёт `.local/residual-reversal.json` содержит все 12 вариантов подбора, журнал входов и причины выхода, модельные издержки и просадку. Вариант с полной активной долей использует те же входы и выходы и позволяет оценить эффект уменьшения позиции при высокой волатильности.

Для просмотра связки откройте «ИИ-агенты» → «Исследования» → «Портфель после издержек» и выберите «Дневная ротация с агентами». Список пар переключает основной тест и проверку переноса. Таблица показывает прогоны с отдельным бюджетом и непрерывный портфель, под ней — результат при отключении каждого выбранного агента. Команда использует исследовательское окружение и дневные снимки Binance Spot, при первом запуске загружает недостающую историю. Журнал предложений, решений, размеров позиции и сделок сохраняется в `.local/rotation-agents.json`.

Для месячного горизонта выберите в том же списке «Прибыль по месяцам». Список «Бюджет» переключает отдельный старт с 2 500 виртуальных ₽ каждый месяц и непрерывную симуляцию с переоценкой открытой позиции по закрытию месяца. Разверните «Посмотреть каждый месяц», чтобы увидеть процент и сумму. Скрипт использует то же исследовательское окружение и снимки данных, отчёт сохраняется в `.local/monthly-rotation.json`. В отдельном прогоне последняя продажа происходит на открытии последнего дня UTC. Входы и выходы между месяцами непрерывной симуляции определяются сигналами.

В пункте «Цель +5% в месяц» сравниваются средняя и медианная доходность всего счёта, частота достижения цели и результат при повышенных издержках. Бюджет 2 500 виртуальных ₽ выделяется заново каждый месяц. Подбор охватывает январь–декабрь 2025 года, проверка — январь–ноябрь 2026 года. Команда использует исследовательское окружение и публичные снимки дневного и часового спота, часовых фьючерсов и фандинга. При первом запуске она загружает недостающие снимки. Подробные результаты находятся в `.local/five-percent-monthly.json`.

Если при первом запуске из Проводника команда `pnpm` недоступна, проверьте `pnpm --version` в обычном терминале Windows. Встроенный терминал Codex может иметь собственный набор команд.

### Стресс-тест на искусственном годе

Команда `python -m scripts.evaluate_synthetic_year` создаёт вымышленный 2031 год для BTC, ETH и SOL. Для запуска используется сохранённое правило тренда из `.local/trend-agreement.json`. Покрыты все дни 12 месяцев и 21 день прогрева. Снимок свечей и фандинга сохраняется в `.local/synthetic-market-year.json.gz`, сводка с тремя наборами издержек и вкладом обеих частей стратегии — в `.local/synthetic-market-report.json`.

Команда `python -m scripts.evaluate_synthetic_bear_year` проверяет 12 вариантов искусственного медвежьего года с резкими отскоками и разрывами. Первый вариант сохраняется в `.local/synthetic-bear-year.json.gz`, результаты всех прогонов — в `.local/synthetic-bear-report.json`.

Команда `python -m scripts.evaluate_coordinator_risk_limits` использует готовые отчёты основного режима и двух синтетических сценариев. Она сравнивает постоянный и временный резерв, учитывая только завершённые месяцы. Результат сохраняется в `.local/coordinator-risk-limits.json`.

Команда `python -m scripts.evaluate_third_agent` сравнивает возврат к среднему и вход на отскоке с денежным резервом такого же размера. Для сравнения нужны отчёты `evaluate_trend_exit_guard` и `evaluate_synthetic_bear_year`. Результат сохраняется в `.local/third-agent.json`.

Команда `python -m scripts.evaluate_breakout_loss_streak` проверяет уменьшение следующей позиции после серии убыточных пробоев по той же монете и стороне. Она использует те же два отчёта. Результат сохраняется в `.local/breakout-loss-streak.json`.

### Неттинг заявок координатора

Команда `python -m scripts.evaluate_coordinator_netting` сопоставляет исполнение исходного режима с объединением заявок по инструменту и часовому открытию. Для запуска нужны локальные рыночные архивы и `.local/trend-exit-guard.json`. Годовая сводка доступна в `COORDINATOR_NETTING.md`, подробный отчёт сохраняется в `.local/coordinator-netting.json`.

Команда `python -m scripts.evaluate_coordinator_costs` создаёт исходный отчёт с ограничением входов за 24 часа до обязательного закрытия месяца. Он нужен для сравнения ранних выходов и более широких долей координатора. Для искусственного стресс-теста нужен отчёт `.local/synthetic-bear-report.json`.

Команда `python -m scripts.evaluate_coordinator_loss_sources` проверяет неттинг текущего режима, раскладывает убытки и сравнивает ограничения на вход и ранний выход. Отчёт сохраняется в `.local/coordinator-loss-sources.json`.

Команда `python -m scripts.evaluate_breakout_ml_filter` проверяет, помогает ли логистическая модель отсеивать убыточные входы пробоя по признакам закрытых свечей. Модель переобучается перед каждым тестовым годом на предыдущих завершённых сделках. Отчёт сохраняется в `.local/breakout-ml-filter.json`.

Команда `python -m scripts.evaluate_breakout_ml_exit` воспроизводит основной режим и сравнивает его с другими ранними выходами. Основной режим закрывает позицию пробоя после 12 часов при движении на 1,5% против позиции, если BTC тоже идёт против неё. Для прогона нужны исторические архивы и отчёты `evaluate_coordinator_costs` и `evaluate_synthetic_bear_year`. В `.local/breakout-ml-exit.json` основная конфигурация указана в `strategy_status`, а годовые результаты находятся в `price_rules_history`.

Команда `python -m scripts.evaluate_primary_allocation` формирует отчёт прежнего координатора `.local/primary-allocation.json`. Команда `python -m scripts.publish_primary_coordinator` создаёт `.local/coordinator-primary.json` для основного виртуального режима кандидата B (`coordinator_auxiliary_breakout`) с дополнительной оценкой пробойного компонента. Прежний координатор 72/144 с контекстной и диапазонной оценкой тренда остаётся контрольным режимом; исторические и искусственные результаты приведены в `RESEARCH_HANDOFF.md`. После публикации команда `python -m scripts.export_coordinator_replay` обновляет архив условных исполнений для таблицы симулятора.

## Что работает

- Тёмный русскоязычный терминал с навигацией по десяти разделам.
- Реальные спотовые пары с USDT, поиск и интерактивный график OHLCV. Семь интервалов от минуты до дня. Отображаются последняя цена, изменение и базовый объём за 24 часа.
- Автообновление цены и свечей примерно каждые 10 секунд, пока открыт раздел «Обзор» или «Рынок». Интерфейс показывает время котировки, возраст снимка и длительность ответа источника. Время графика и журнала указано в UTC.
- Отдельный режим демоданных с тремя вымышленными инструментами. Фиксированный синтетический пример охватывает 48 часов.
- Историческое воспроизведение реальных закрытых свечей с паузой, изменением скорости, перемоткой и шагом. Снимок данных и позиция сохраняются в SQLite.
- Сравнение независимых контрольных портфелей и их ансамбля с комиссиями, задержкой и журналом виртуальных сделок.
- Разметка 15 графических фигур и 16 свечных паттернов в разделе «Паттерны» и в симуляторе.
- Сравнение логистической регрессии, XGBoost, небольшой CNN и двух контрольных алгоритмов на хронологических выборках.
- Классификация тональности англоязычного текста FinBERT по явному запуску.
- Мониторинг CPU и RAM через psutil, NVIDIA GPU и VRAM через `nvidia-smi`. Телеметрия GPU может быть недоступна при отсутствии драйвера или утилиты.
- SQLite с журналом локальных событий и настройкой разрешения для будущего новостного агента. Файл состояния находится в `.local/lab.sqlite3`.
- Локальный API и [интерактивная документация](http://127.0.0.1:8765/docs).

Расширенная независимая оценка запланирована на фазу 7. Порядок и критерии приёмки описаны в [PROJECT_PLAN.md](PROJECT_PLAN.md), результаты проверок в [PROGRESS.md](PROGRESS.md).

## Рыночный источник и кеш

Лаборатория читает котировки и свечи с публичного источника Binance Spot без учётной записи или ключа. При сбое используется последний сохранённый ответ для того же запроса с пометкой «устаревшие данные». При отсутствии снимка терминал показывает ошибку. Для офлайн-просмотра графика можно вручную выбрать режим «Демоданные». [Документация публичного API Binance](https://developers.binance.com/en/docs/products/spot/rest-api)

График показывает последние 144 свечи. Для работы с историей API `/api/market/candles/{asset}` принимает `interval`, `limit` до 1000 свечей и границы `start` и `end` в Unix-секундах UTC. Начало включается, конец исключается. Последняя свеча может формироваться, её состояние приводится в поле `closed`.

Кеш хранит до 256 запросов в SQLite. При HTTP 429 или 418 повторные запросы к источнику приостанавливаются с учётом `Retry-After`. При перезапуске сохранённые снимки доступны из того же файла SQLite.

## Исторический симулятор

1. Откройте «Симулятор». Выберите пару, интервал и период в UTC с двумя или более закрытыми свечами, максимум 1 000 свечей.
2. Укажите комиссию и задержку. Задержка в одну свечу означает исполнение на открытии следующей доступной свечи после сигнала. Для увеличенной задержки пропускаются дополнительные доступные открытия.
3. Нажмите «Создать эксперимент». Для автоматического воспроизведения выберите скорость и нажмите «Воспроизвести». Для одиночного шага используйте кнопки со стрелками. Для перемотки выберите позицию и нажмите «Перейти».
4. Откройте «Портфель» для сравнения стоимости, свободного остатка, результата, просадки, комиссий и сделок. «Сбросить» возвращает текущий эксперимент к нулевой позиции. Сохранённый снимок свечей остаётся доступен для повторного прогона.

Каждый портфель начинается с 1 000 виртуальных ₽. Виртуальная единица сначала стоит один виртуальный рубль и затем меняется пропорционально цене пары в USDT. Курс RUB/USDT в расчёте отсутствует. Все контрольные стратегии видят один и тот же префикс закрытых свечей. Исполнения используют цену открытия известной на соответствующем шаге свечи. Сохраняются параметры, версия расчёта, снимок данных и текущая позиция. По ним при открытии восстанавливаются результаты.

## Паттерны

В разделе «Паттерны» выберите биржевой или демонстрационный источник, пару и интервал. Переключатель «Графические / Свечные» меняет список и метки графика. Щелчок по строке подсвечивает найденную фигуру или свечу. В симуляторе разметка включается кнопкой «Паттерны» и рассчитывается на уже открытом участке истории.

Графические правила используют локальные экстремумы. Для подтверждения экстремума нужны две последующие закрытые свечи. Фигура отмечается после пересечения границы на закрытии, а пропуск между свечами прерывает поиск. Свечные совпадения рассчитываются функциями TA-Lib. Стрелка показывает направление пробоя или классификацию свечного паттерна. Оценка вероятности движения в этой фазе отсутствует. [Функции TA-Lib](https://ta-lib.org/functions/)

При обновлении предыдущей установки выполните `.\Start-Lab.cmd -Rebuild`, чтобы установить новые пакеты по lock-файлу.

## Обучение и анализ текста

Чтобы применить обученные логистическую модель и CNN, откройте «ИИ-агенты» → «Одна пара» и выберите «Прогон моделей». Перед этим создайте воспроизведение той же пары и интервала, начинающееся после конца обучения. Для Q-learning используйте отдельный режим в «Торговом дне».

В разделе «Обучение» можно выбрать пару, интервал, период UTC и горизонт в 1, 3 или 5 свечей. Прогон проверяет бинарную задачу. Положительный класс означает, что цена закрытия через заданный горизонт выше текущего закрытия. Равенство входит в класс «без роста». Используются только закрытые свечи Binance. Один прогон ограничен 1 000 свечами и требует хотя бы 180 примеров после расчёта признаков.

Обучение, проверка и итоговый тест идут в хронологическом порядке. Метки, выходящие за границу следующей выборки, удаляются из предыдущей. Две версии XGBoost видят одинаковые примеры и одинаковые OHLCV-признаки. Вторая дополнительно получает паттерны, известные на момент примера. На итоговом тесте показываются точность, сбалансированная точность и Brier по исходным оценкам. Разница в точности измеряется для выбранного периода. Устойчивость оценивается на нескольких заранее выбранных периодах в фазе 7.

Третья версия XGBoost получает тот же набор и восемь дополнительных признаков. Это RSI, ADX, относительный ATR, гистограмма MACD, положение и ширина полос Боллинджера, отклонение от 20-свечного VWAP и изменение OBV относительно оборота за 20 свечей. Все три версии проверяются на одних и тех же примерах. В таблице отдельно показаны точность прогнозов роста, количество попаданий и сигналов, а также обычная частота роста в тестовом периоде. Для этой таблицы оценка от 0,5 считается сигналом роста. [Функции TA-Lib](https://ta-lib.org/functions/)

В SQLite сохраняются параметры, биржевой снимок, хеш данных, версия признаков, контрольные точки моделей и результаты. Кнопка остановки проверяется между итерациями XGBoost и пакетами CNN. Результаты завершившихся моделей сохраняются. Одновременно выполняется одна задача с моделями. CNN использует CPU по умолчанию в установленной сборке. Режим «Автоматически» выбирает CUDA при совместимой сборке PyTorch, доступном драйвере и наличии свободной видеопамяти. [Установка PyTorch](https://pytorch.org/get-started/locally/)

Для FinBERT включите разрешение в «Настройках», затем введите англоязычный финансовый текст в разделе «Обучение». Загрузка официальных весов требует отдельной отметки, если кеш пуст. Веса занимают около 440 МБ и хранятся в `.local/finbert-cache/`. Текст анализируется локально и отсутствует в журнале. Результат относится к тональности текста. [Карточка FinBERT](https://huggingface.co/ProsusAI/finbert)

## Многовалютный торговый день

Откройте «ИИ-агенты» → «Торговый день», выберите завершившуюся дату по Москве и задайте виртуальный бюджет. В поле пар можно оставить шесть предложенных пар Binance Spot или перечислить от двух до восьми своих. Поддерживаются свечи 5 и 15 минут. Пары с неполной историей показываются в списке исключений. На старте каждой паре загружается прогрев из предыдущих 48 свечей.

В поле «Стратегия эксперимента» доступны исходный ансамбль, таймер, обучаемые агенты и режимы с отдельными голосами паттернов. Каждый прогон начинает обучение с исходных весов и сохраняет их вместе с состоянием дня. Агент получает разметку после того, как воспроизведение дошло до обоих открытий. Он обновляет веса, если выбранный вариант дал меньшую виртуальную выручку после комиссии.

«Обучаемый агент с порогом» меняет решение ансамбля, если модуль оценки модели достигает 0,30. Оценка модели служит для отбора решений и не является вероятностью. Режим «Агент без обучения» применяет тот же порог с замороженными исходными весами. Терминал показывает долю изменённых решений среди решений с известными исходами и точность этих изменений без учёта равных исходов.

В режимах «Паттерны с равными весами» и «Паттерны с обучаемыми весами» направленные паттерны получают собственные голоса. Графические и свечные паттерны подают по одному итоговому голосу на группу. Вес обучается на направлении цены между ближайшим открытием после подтверждения и открытием тремя свечами позже. Агент выхода отдельно получает тип, направление и давность подтверждения и учится на виртуальной выручке после комиссии. В терминале можно посмотреть отдельные голоса по выбранной паре.

«Отскок после снижения», «Продолжение после паузы» и «Выход из бокового диапазона» используют отдельное правило входа на закрытых свечах. Минимальный размер движения задан относительно недавнего диапазона цены. Позиция открывается на следующем открытии и закрывается через 12 свечей. Новые входы отключаются, если до конца дня не осталось полного горизонта. Терминал показывает долю прибыльных сделок после комиссий и размер выборки.

«Ансамбль с выходом через 12 свечей» и «Ансамбль с фиксацией прибыли и ограничением убытка» используют один входной сигнал, одинаковый лимит 20% виртуального капитала на позицию и не открывают позиции без полного горизонта. Во втором режиме досрочный выход запрашивается, если на закрытии доступна прибыль после комиссий, либо если начиная с шестой свечи расчётный убыток достиг 0,5%. Заявка исполняется на следующем открытии, поэтому порог не ограничивает фактический убыток.

«Ансамбль с порогом в 3 голоса» воздерживается, если разница между числом голосов вверх и вниз меньше трёх. Закрытия по таймеру или концу дня выполняются независимо от фильтра. В списке пар помечается сигнал, пропущенный из-за малого перевеса.

Для оценки решения об ожидании используется гипотетический выход на три свечи позже ближайшего открытия. В самом симуляторе решение можно пересмотреть уже на следующей свече. Равные исходы показаны отдельно. Решения, для которых второй исход выходит за границы дня, в точность не входят. Для повторения сравнения на четырёх днях выполните из корня проекта:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_day_exits 2026-11-20 2026-11-23 2026-11-26 2026-11-29
.\.venv\Scripts\python.exe -m scripts.evaluate_day_exits --confidence 2026-12-01 2026-12-04 2026-12-07 2026-12-09
.\.venv\Scripts\python.exe -m scripts.evaluate_day_exits --patterns 2026-11-18 2026-11-21 2026-11-24 2026-11-27
.\.venv\Scripts\python.exe -m scripts.evaluate_day_abstention 2026-11-17 2026-11-22 2026-11-25 2026-11-28
.\.venv\Scripts\python.exe -m scripts.evaluate_day_research
.\.venv\Scripts\python.exe -m scripts.evaluate_expected_entry
.\.venv\Scripts\python.exe -m scripts.evaluate_matched_entries
.\.venv\Scripts\python.exe -m scripts.evaluate_late_entries
.\.venv\Scripts\python.exe -m scripts.evaluate_agent_ablation
.\.venv\Scripts\python.exe -m scripts.evaluate_entry_rules
.\.venv\Scripts\python.exe -m scripts.evaluate_early_exits
.\.venv\Scripts\python.exe -m scripts.evaluate_portfolio_exits
```

Эти два исследовательских сценария разделяют даты на обучение, подбор и итоговую проверку. Первый сравнивает горизонты 3, 6 и 12 свечей. Второй прогнозирует величину результата после обеих комиссий при постоянном горизонте в 6 свечей. Его оценка равна среднему прогнозу трёх моделей за вычетом стандартного отклонения прогнозов. Это эвристика, а не доверительный интервал. Дополнительный запас подбирается до итогового прогона.

Оценка кандидатов применяет пропорциональные комиссии, а портфельный прогон учитывает округление и ограничения симулятора. Случайный контроль использует тот же горизонт и то же число допущенных кандидатов по каждому дню. Фактическое число сделок может отличаться из-за ограничений портфеля.

`evaluate_matched_entries` сравнивает обычные сигналы входа со случайным временем входа на той же паре, в тот же день и час исполнения. Обе версии выходят спустя 12 свечей. В портфельном сравнении заявки обеих версий получают одинаковые приоритет и правило размера позиции. Контроль уравнивает число кандидатов в каждом часовом интервале. Число исполненных сделок может различаться.

`evaluate_late_entries` делит сигналы по изменению цены за три закрытые свечи и сравнивает их со случайными входами с учётом времени, а затем также с учётом категории движения. В портфеле отдельно проверяется пропуск сигналов после роста от 0,3%. Правило выхода остаётся тем же.

`evaluate_agent_ablation` по очереди исключает по одному голосу при неизменном пороге. На первой группе дат выбирается вариант с наибольшим средним преимуществом над случайным временем входа с подбором по паре, дню и часу. Затем выбранный вариант сравнивается с полным ансамблем на отложенных датах. Размер позиции и таймер выхода в сравнении одинаковы.

`evaluate_early_exits` сравнивает таймер и выход при покрытии обеих комиссий с двумя заранее заданными запасами. Сигнал считается по закрытию, исполнение по следующему открытию. Расписание входов фиксировано, процентные исходы позиций считаются независимо от общего портфеля. Максимумы, минимумы и последующие открытия служат диагностикой и не используются для выбора выхода.

`evaluate_portfolio_exits` проверяет шесть правил в полном портфеле. Выбор производится по числу прибыльных виртуальных сделок на одних датах и проверяется на других. Проверка повторяется при большей комиссии, на 15-минутных свечах и с тремя альтернативными правилами входа. Отдельно измеряется эффект на фиксированных входах.

День автоматически воспроизводится с ускорением 300×. Темп 1× соблюдает исторический интервал между свечами, а пауза позволяет перейти на один шаг. Позиции, заявки, решения и капитал видны в терминале. «Сохранённые дни» открывают предыдущие эксперименты с их последней сохранённой позиции. У каждого дня собственный бюджет.

После каждого закрытия правила тренда, импульса, объёма, графических и свечных паттернов голосуют по каждой паре. Ансамбль ранжирует кандидатов по перевесу голосов и силе тренда, держит до трёх позиций и выделяет 10%, 20% или 30% текущего капитала в зависимости от согласия и свободного остатка. Исполнение происходит на следующем открытии, комиссия составляет 0,1%. В режиме по умолчанию выход вызывается голосом вниз, истечением шести свечей или концом дня. Стоимость позиции индексируется по цене пары в USDT относительно её первого открытия. Сохранённые обученные модели предыдущих фаз подключаются в режиме «Одна пара».

## Портфельные исследования и walk-forward

В «ИИ-агенты» → «Торговый день» можно задать полный спред и проскальзывание на сторону в базисных пунктах. К открытию следующей свечи добавляются полуспред и проскальзывание на покупке, на продаже они вычитаются. Комиссия применяется к цене исполнения. Журнал показывает модельную цену и исходное открытие, портфель считает чистый результат и максимальную просадку. Открытые позиции оцениваются по закрытию. К концу каждого дня позиции ликвидируются по правилам симулятора.

Запустите исследование из корня проекта после установки основных зависимостей. По умолчанию используются 12 разнесённых дат января 2026 года, шесть пар, комиссия 10 б.п. на сторону, полный спред 4 б.п. и проскальзывание 3 б.п. на сторону.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_walk_forward
.\.venv\Scripts\python.exe -m scripts.evaluate_walk_forward --model lightgbm
```

На Windows запуск можно остановить Ctrl+C. Готовые окна сохраняются атомарно. Минутные снимки со временем загрузки и признаком кеша сохраняются в Parquet под `.local/research` и повторно читаются через DuckDB. Даты и пары можно задать через `--days` и `--pairs`. Исследование строит UTC-свечи 1m, 5m, 15m, 1h и 4h из минутной истории. Перед каждым днём загружается 48 часов прогрева. Сигналы на закрытии пятиминутной свечи используют только уже закрытые свечи каждого таймфрейма. Корреляция считается по 48 синхронным логарифмическим доходностям. Режим рынка определяется по направлению и эффективности движения за 12 закрытых свечей. Оборот по свечам служит косвенным показателем ликвидности.

Meta-Agent отдельно обучает вход на чистом результате 12-свечной позиции и выход на преимуществе ближайшего открытия перед ожиданием трёх свечей. Постоянные и почти дублирующие признаки исключаются по обучающей выборке. Калибровка и пороги подбираются на более поздней валидации. Примеры с исходами за пределами дня исключаются. По умолчанию два последовательных окна walk-forward предшествуют отдельному двухдневному holdout. Для нового выбора конфигурации зарезервируйте другие даты итогового теста.

В отчёте сравниваются Meta-Agent, исходное голосование, каждый агент отдельно, переобучение ансамбля без его сигнала, случайный отбор с совпадающим числом кандидатов по паре и часу и портфель без сделок. В портфельных сравнениях используются одинаковые лимиты и таймер. Для оценки адаптивного выхода входы берутся из портфеля исходных сигналов и фиксируются. Это парное сравнение процентных результатов, без пересчёта размера позиции и перераспределения высвободившихся средств.

В «ИИ-агенты» → «Исследования» доступны отчёты обеих моделей, результаты после издержек, вклад агентов, корреляции, калибровка и сдвиг метрик между валидацией и тестом. Полные отчёты лежат в `.local/walk-forward.json` и `.local/walk-forward-lightgbm.json`. Brier дополнительно сравнивается с константой из валидации. Интервалы в таблице калибровки и для разницы со случайным портфелем строятся повторной выборкой целых дней. Их разрешение ограничено количеством дней. Наблюдаемые сдвиги признаков и Brier относятся к историческим окнам отчёта.

Для локального MLflow и объяснений сохранённой CNN установите дополнительные зависимости. Артефакты и база MLflow сохраняются в `.local/research`. Команда объяснения принимает номер завершённого прогона из раздела «Обучение». Gradient SHAP объясняет логиты CNN на тестовых примерах относительно фона из train и записывает вклады в `.local/cnn-shap.json`. Для LightGBM отчёт walk-forward включает TreeSHAP сырой оценки, а для логистической модели — вклад признаков в логит.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv\Scripts\python.exe -m scripts.evaluate_walk_forward --model lightgbm --track
.\.venv\Scripts\python.exe -m scripts.explain_cnn 3 --limit 8
```

## Архив стакана

Лаборатория импортирует предоставленные исторические снимки и может накапливать новые снимки из публичного Binance Spot. Публичный архив Binance Spot документирует свечи и сделки. Для воспроизведения стакана за прошлый период нужен датированный архив глубины с происхождением. [Архив Binance](https://github.com/binance/binance-public-data#data-information) · [Публичный API Binance](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md)

```powershell
.\.venv\Scripts\python.exe -m scripts.archive_depth --import-jsonl .local\depth.jsonl
.\.venv\Scripts\python.exe -m scripts.archive_depth --capture BTCUSDT ETHUSDT --samples 6 --seconds 10
.\.venv\Scripts\python.exe -m scripts.archive_depth --tardis-day 2026-01-01 --pair BTCUSDT --samples 6
```

Для первого дня месяца Tardis публикует образцы Spot без ключа. Команда берёт первый доступный снимок из каждой минуты, использует время получения сообщения и сохраняет ссылку на источник. [Архив Tardis](https://docs.tardis.dev/historical-data-details/binance)

Каждая строка JSONL содержит один снимок с `source`, `pair`, `observed_ms` в миллисекундах Unix UTC и массивами `bids` и `asks` из пар «цена, объём». Поле `update_id` необязательно. Виртуальный терминал показывает последний снимок на момент закрытия или раньше, если он найден в минутном окне. Показываются наблюдаемый спред и суммарный объём в USDT в пределах 10 б.п. от середины стакана. Модельные издержки сделок задаются отдельно в форме запуска.

## Проверка ожидаемой чистой доходности

`python -m scripts.evaluate_rebound_confirmation` сравнивает вход по первому сигналу отскока и вход после подтверждения следующей закрытой свечой. Сначала оба варианта используют шестисвечный таймер. Затем на одних входах сравниваются таймеры и досрочные выходы. Отдельная парная диагностика оценивает разницу цен входа среди тех сигналов, которые впоследствии подтвердились. Отчёт `.local/rebound-confirmation.json` содержит два отложенных окна и проверку повышенных издержек.

`python -m scripts.audit_day_trades 12 22 17 21` разбирает завершённые сохранённые торговые дни по их номерам. Отчёт `.local/day-trade-audit.json` содержит сверку результата с издержками, средний выигрыш и убыток, вклад худших сделок и цены возможных выходов. Для таймеров на 3, 6, 12 и 24 свечи используются одни и те же входы с полным горизонтом. Максимум результата до фактического выхода считается по следующим открытиям как диагностика с учётом уже известной траектории.

`python -m scripts.evaluate_day_exit_and_flow 12 17 22 26` проверяет таймер, выход по сигналу вниз и его подтверждение потоком сделок. Из публичного API считываются общий оборот и оборот сделок, инициированных покупателями. Эти поля сопоставляются с точными временами и OHLCV сохранённых свечей. Выходы оцениваются на тех же входах и размерах позиций независимо друг от друга. Результат при удержании без таймера ограничен последним открытием дня. Отчёт сохраняется в `.local/day-exit-and-flow.json`.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_net_return
```

Ridge и LightGBM прогнозируют чистую доходность позиции на горизонтах от одного до восьми часов. Порог входа и горизонт подбираются на октябре 2025 года после обучения на сентябре. Конфигурация фиксируется до загрузки ноябрьского теста. Отчёт `.local/net-return.json` показывает результат после издержек, вклад комиссии и исполнения, сравнение со случайным отбором, портфелем без сделок и повышенными издержками.

## Обучение с подкреплением

1. Запустите лабораторию через `Start-Lab.cmd`. В «ИИ-агенты» → «Торговый день» выберите «RL · обучение с подкреплением» и завершившуюся дату. Пункт «Начать с нуля» создаёт пустую таблицу Q.
2. Запустите эксперимент. Кнопка «Пауза» останавливает воспроизведение и обучение. Состояние сохраняется вместе с каждым обработанным шагом. Возобновить прогон можно через «Сохранённые дни».
3. Выберите более позднюю дату, тот же набор пар и интервал свечей. Укажите завершённый «День обучения». Режим обучения продолжит обновлять таблицу, а режим «RL · проверка сохранённой политики» применит её с нулём обновлений и без случайного исследования.

Чтобы провести ещё один проход по той же истории, откройте завершённый день RL и нажмите **«Повторить обучение»**. Новый проход получает Q-таблицу предыдущего, тот же сохранённый снимок свечей, издержки и стартовый бюджет. Номер прохода, предыдущий итог и разница после завершения показаны в секции RL. Каждый проход остаётся в списке сохранённых дней. Для проверки переноса выберите **«RL · проверка сохранённой политики»** и более позднюю дату.

Координатор выбирает, пропускать ли сигналы ансамбля на вход и ранний выход. Состояние учитывает баланс голосов по парам, число открытых позиций, знак их текущего результата и доступность действий. Таймер, закрытие в конце дня и лимиты капитала применяются при любом действии. Заявки исполняются на следующем открытии. Награда за предыдущий шаг равна изменению виртуального капитала к следующему закрытию в базисных пунктах стартового бюджета. В ней учитываются комиссии исполнений.

Таблица обновляется на CPU с долей исследования 15% при нескольких доступных действиях. Используются seed 42, скорость обучения 0,15 и коэффициент дисконтирования 0,95. При равных оценках приоритет у исходного ансамбля. Терминал показывает действие, награду, число обновлений за день и число изученных состояний.

Для эксперимента на пятиминутных свечах выберите **«RL · таймер 60 мин и поток продаж»**. Таймер выставляется на 12 свечей от открытия позиции, с закрытием до конца торгового дня. Для раннего выхода по сигналу «вниз» RL должен разрешить выход, а доля объёма сделок по инициативе продавцов за три закрытые свечи должна достигнуть 57,5%. Доля рассчитывается из оборота Binance Spot. Завершённый прогон этого режима можно повторить или выбрать как источник для **«RL · проверка политики с потоком продаж»** на более позднем дне. Для этого режима используются собственные контрольные точки.

Команда `python -m scripts.evaluate_rl_ensemble_precision` проверяет вклад обученных весов ансамбля и RL при одинаковом таймере и правилах выхода. Скрипт обучает веса на августовских датах, Q-таблицы на сентябрьских, подбирает порог на октябрьских и сравнивает режимы на двух ноябрьских периодах. Отчёт `.local/rl-ensemble-precision.json` содержит долю прибыльных сделок, их число, чистый результат и повторную проверку с увеличенным спредом и проскальзыванием. При нуле сделок доля прибыльных сделок не определена.

Команда `python -m scripts.evaluate_ranked_entry_rl` сравнивает исходное голосование и прямое ранжирование пар по ожидаемому результату после издержек. Для обеих структур измеряется вклад замороженного RL. Все варианты используют размер заявки 20% капитала и выход по таймеру на 12 свечей. Отчёт сохраняется в `.local/ranked-entry-rl.json`.

Команда `python -m scripts.evaluate_ranked_exit_rl` обучает отдельное решение о выходе и сравнивает его с 60-минутным таймером на сохранённых входах ранжирования. Пара, время, размер и стоимость входа одинаковы в каждом парном сравнении. Замороженный RL выбирает выход на следующем открытии или ожидание. Освобождённый при раннем выходе капитал здесь не переиспользуется. Отчёт `.local/ranked-exit-rl.json` включает сравнение при повышенных издержках.

Команда `python -m scripts.evaluate_ensemble_upgrade` строит три окна проверки входов на публичных свечах Binance Spot. Варианты используют контекст рынка, голоса, поток сделок и отдельную проверку без голосов паттернов. Пороги верхних 5%, 10% и 20% фиксируются на обучении. Порог допуска требует прогноза от +10 б.п. после издержек. Для оценки используются одинаковый 60-минутный таймер, размер заявки 20% капитала, случайные сигналы с совпадающими парами и часами и повтор при повышенных издержках. Блок «Проверка входов ансамбля» доступен в «ИИ-агенты» → «Исследования».

Для архива стакана используйте `python -m scripts.archive_depth --tardis-day 2026-01-01 --pair BTCUSDT --full-day`. Команда сохраняет по одному наблюдению за минуту в дневной Parquet с источником и временем поступления UTC. `python -m scripts.evaluate_ensemble_upgrade --book` сравнивает обе модели на одних и тех же доступных наблюдениях. Нужны первые UTC-дни января–декабря 2026 года для BTCUSDT, ETHUSDT и SOLUSDT. Данные и отчёты остаются в `.local`. Расчёт использует стакан за последние 60 секунд до решения и моделирует исполнение с заданными издержками.

В «ИИ-агенты» → «Исследования» → «Портфель после издержек» доступны непрерывные виртуальные портфели. `python -m scripts.evaluate_slow_trend` сравнивает часовые трендовые правила с голосованием, случайным контролем и пассивным портфелем. `python -m scripts.evaluate_carry` и та же команда с `--extended` проверяют спот–фьючерсный хедж на публичных свечах и выплатах фандинга. Пассивный хедж использует равное число единиц на каждой ноге и раздельное обеспечение шорта. Отчёт включает непрерывные прогоны, издержки обеих ног, принудительные закрытия и стресс-тест с повышенными издержками и сокращением положительных выплат на 25%. `python -m scripts.evaluate_delivery_basis` проверяет квартальные USDⓈ-M контракты по архиву Binance с контрольными суммами. Закрытие запланировано за 24 часа до экспирации, исполнение моделируется по часовой свече.

Команда `python -m scripts.evaluate_spot_vs_futures` сравнивает спотовый ансамбль, двусторонний фьючерсный ансамбль и два простых правила шорта на одинаковых датах и парах. Выходы по таймеру рассчитаны через 5, 30 и 60 минут. Небольшой дневной убыток ограничен 0,25% стартового бюджета. В отчёте отдельно видны дни со сделками, прибыльные дни, дни в пределах лимита и результат при повышенных издержках. Отчёт `.local/spot-vs-futures.json` открывается в «Исследования» → «Портфель после издержек» → «Спот и фьючерсы на одинаковых днях».

Команда `python -m scripts.evaluate_carry_combinations` подбирает доли хеджей на истории 2025 года и сравнивает их на январе–ноябре 2026 года. Каждый вес задаёт долю бюджета для одной ноги спот–фьючерсной пары. Сумма весов равна 45%, совокупно обе ноги резервируют до 90% бюджета плюс комиссии. Отчёт показывает равные веса, ограничения концентрации и квартальный пересмотр по прошедшим выплатам. Пункт «Комбинации спот–фьючерсных хеджей» находится в отчётах о портфеле.

Из корня проекта можно повторить сравнение на датах обучения и отложенной проверки. Отчёт содержит хеши свечных снимков и метрики замороженной политики, ансамбля, таймера и портфеля без сделок.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_day_rl
```

Для своих периодов передайте даты в формате `ГГГГ-ММ-ДД` через `--train` и `--test`. Все даты обучения должны предшествовать датам проверки. Нажмите Ctrl+C для остановки отдельного исследовательского прогона.

Флаг `--online-control` добавляет RL, который начинает обучение с нуля в каждый тестовый день. Это сравнение стратегии с обновлениями во время прогона. Замороженный режим использует одну политику, обученную на датах `--train`. Передайте `--spread-bps 4 --slippage-bps 3`, чтобы проверить все стратегии с теми же модельными издержками исполнения.

`python -m scripts.evaluate_rl_entries` сравнивает фактические входы обучаемого RL со случайной выборкой из входных сигналов ансамбля. Число входов совпадает по паре, дню и часу исполнения. Обе выборки оцениваются с таймером на шесть свечей и одинаковыми издержками. Каждый вход оценивается независимо от капитала портфеля.

`python -m scripts.evaluate_rl_replay_and_budget` проверяет повтор того же дня с таблицей, полученной на первом проходе. Это диагностика повторного обучения на знакомой истории. В том же отчёте сравниваются исходные лимиты, единый лимит 20% и снижение лимита до 10% при корреляции от 0,75 с другой открытой или уже выбранной парой. Корреляция использует последние 24 закрытые пятиминутные доходности. Если заявленные суммы альтернативного режима превышают остаток на закрытии, суммы пропорционально уменьшаются. В каждом портфельном сравнении сохраняются исходные пары, времена входа и выхода, порядок исполнения и модель издержек.

Передайте `--days` и список завершившихся дат через пробел, чтобы повторить проверку распределения капитала на другом периоде. Для сравнения при разном обороте отчёт показывает чистый результат в базисных пунктах на сумму покупок.

`python -m scripts.evaluate_rl_entry_exit` раздельно проверяет входы и выходы RL. Для входа сравниваются часовой тренд, диапазон последних 12 закрытых свечей относительно издержек и сочетание этих условий. Выходы сравниваются на тех же входах с таймерами на 3, 6, 12 и 24 свечи, фиксацией прибыли с ограничением убытка и выходом при сокращении прибыли. Выбор производится на датах мая 2025 года, затем правила замораживаются для июньской проверки. В портфельном прогоне каждая заявка на вход ограничена 20% текущего капитала и доступным остатком.

`python -m scripts.evaluate_rl_meta` сравнивает продолжение движения, отскок и вход по положительному прогнозу Meta-Agent. Случайный контроль выбирает столько же сигналов ансамбля в каждой группе пары, часа и рыночного режима. После подбора входа выходы сравниваются на одних сделках, включая контрольный таймер на шесть свечей. Отчёт `.local/rl-meta.json` содержит два отложенных периода, портфель с повышенными издержками и сравнение обычного RL с экспериментальным RL, который получает прогноз чистого результата.

`python -m scripts.evaluate_rl_entry_forecast` сравнивает допуск входов RL с прогнозом и без него при общем выходе через шесть свечей и лимите 20% капитала на позицию. Прогноз чистого результата и границы трёх уровней оценки обучаются на более ранних данных. Два тестовых периода показывают портфельный результат и результат на равном числе входов в пределах пары, дня и часа. В сравнение входят обучение внутри дня, замороженные политики и повышенные издержки. Отчёт сохраняется в `.local/rl-entry-forecast.json`.

`python -m scripts.evaluate_agent_weights` проверяет равные голоса, обучаемые веса с поправкой на рыночный режим и исключение каждого типа паттернов из ансамбля. Дополнительный вариант допускает вход при голосе вверх хотя бы одного агента паттернов и отсутствии встречного голоса второго. Веса Ridge обучаются на чистом результате 30-минутной позиции. На валидации выбирается активная версия, затем она проверяется на двух отложенных периодах, при повышенных издержках и на сопоставимом числе случайных сигналов. Отчёт сохраняется в `.local/agent-weights.json`.

### Проверка направлений на бессрочных фьючерсах

`python -m scripts.evaluate_futures_direction` сравнивает сигналы вверх и вниз, портфели лонгов, шортов и обоих направлений, а также два варианта RL. Исследование использует публичные пятиминутные свечи и историю фандинга Binance USDⓈ-M. Снимки хранятся отдельно в `.local/research/futures`. Сделки исполняются на следующем открытии, выход происходит через шесть свечей. Симулятор резервирует полный размер позиции в виртуальном капитале, начисляет фандинг по исторической расчётной цене и использует общие для всех вариантов модельные издержки. Исследовательский файл `.local/futures-direction.json` содержит два окна и повтор с повышенными издержками. [Binance USDⓈ-M Market Data](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)

Для сравнения коротких удержаний запустите `python -m scripts.evaluate_futures_direction --interval 1m --hold-minutes 1 5 30 --fee-bps 5 --output .local/futures-short-horizons.json`. Все горизонты получают одни минутные сигналы и общий запас времени до конца дня. Для признаков берутся до 96 закрытых свечей. Комиссия 5 б.п. на сторону соответствует ставке taker в примере Binance. Лимитное исполнение по ставке maker требует проверки очереди и вероятности исполнения. [Примеры расчёта комиссии Binance](https://www.binance.com/en/support/faq/detail/360033544231)

Команда `python -m scripts.evaluate_futures_ensemble_rl` проверяет перенос обученного спотового ансамбля и замороженной RL-политики на лонги бессрочных USDⓈ-M контрактов. Для первого запуска нужен `.local/rl-ensemble-precision.json`, который создаёт `python -m scripts.evaluate_rl_ensemble_precision`. Фьючерсный скрипт восстанавливает Q-таблицы по исходным спотовым снимкам, сверяет хеши и воспроизводит исходные итоги проверки. Веса, порог и таблицы сохраняются в `.local/futures-ensemble-rl-checkpoint.json`. В отчёте `.local/futures-ensemble-rl.json` есть итоги по датам и по двум окнам для обычного ансамбля, обученного фильтра, двух режимов RL и портфеля без сделок. Используются следующие открытия, таймер 60 минут, подтверждённый потоком досрочный выход, исторический фандинг и два набора издержек.

Команда `python -m scripts.evaluate_futures_slow_ensemble` сохраняет отчёт `.local/futures-slow-ensemble.json`. Она выбирает часовой ансамбль на двух половинах 2025 года и проверяет его на двух последующих окнах с фандингом, повышенными издержками и случайным контролем. В этом же отчёте проверяется непрерывный портфель спот–фьючерсных хеджей с весами по данным 2025 года. Раздел `intraday_attribution` заполняется при наличии отчёта `.local/futures-ensemble-rl.json`.

## Ансамбль на одной паре и отдельный виртуальный счёт

1. В «Портфеле» введите сумму и нажмите «Начислить виртуальные ₽». Счёт начинается с нуля, история начислений и исполнений хранится отдельно от результатов контрольных стратегий.
2. Создайте исторический эксперимент в «Симуляторе». В «ИИ-агентах» выберите этот эксперимент. Для логистической модели и CNN можно выбрать завершённый прогон той же пары и интервала, закончившийся до начала воспроизведения.
3. Нажмите «Запустить сессию». Продвигайтесь по одной свече либо запустите воспроизведение. Каждое решение сохраняется. Пауза сохраняет позицию. Команда завершения закрывает имеющуюся позицию на ближайшем открытии и завершает сессию.

Два согласованных направленных голоса и отсутствие встречных дают голос ансамбля. Оценщик проверяет последовательность закрытых свечей. Новостной модуль пропускает решение, пока у эксперимента нет текстов с проверенным временем публикации. Выходы моделей на экране показаны как исходные оценки.

Вход использует до 20% доступного виртуального остатка вместе с комиссией, соразмерно цене в USDT относительно первого открытия. Сессия держит одну общую позицию. Падение по согласованному сигналу, истечение горизонта или конец периода ставят продажу на следующее открытие. В этой фазе используются исторические сессии, а результативность сигналов предстоит проверить отдельно.

## Разработка

Сервер из корня проекта. Интерфейс запускается отдельной командой из `frontend`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn lab.main:app --host 127.0.0.1 --port 8765 --reload
```

```powershell
cd frontend
pnpm run dev
```

Адрес разработки интерфейса появится в терминале Vite. В этом режиме Vite перенаправляет `/api` на порт 8765.
