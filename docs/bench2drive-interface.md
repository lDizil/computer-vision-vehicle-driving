# Сенсорный шов MV для Bench2Drive

Текущий протокол A/B/C/D, запуск и сверка результатов — в [исследовании Bench2Drive](bench2drive-study.md). Ниже — проверка исходного сенсорного шва.

Шов под [Bench2Drive 0.0.4](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.4) и CARLA 0.9.15. Мы проверили формат входа и транспорт локально. Проверили запуск официального оценщика и передачу команд в CARLA диагностическим агентом. Этот проезд не входит в матрицу A/B/C/D.

- `scripts/bench2drive/carla_wire.py` принимает шесть RGB-камер upstream в формате BGRA 1600×900, точный номер кадра и `NavFix` из той же сессии/времени. Аннотированных акторов и карты нет в пакете. [Upstream callback](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/leaderboard/leaderboard/envs/sensor_interface.py#L144-L149) не передаёт раздельные отметки экспозиции: привязываем наблюдения к номеру кадра, не заявляем нулевой skew.
- `carla_adapter.py` переводит оси Unreal в систему задней оси и оптическую систему, пересчитывает intrinsics при уменьшении изображений. `SensorHistory` выбирает `n−10` на [официальной сетке 20 Гц](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/leaderboard/leaderboard/leaderboard_evaluator.py#L79-L82), не смешивает эпизоды. `pinhole_verified=True` означает, что вызывающая сторона реально проверила или исправила [искажение рендера](https://raw.githubusercontent.com/carla-simulator/carla/0.9.15/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/SceneCaptureCamera.cpp#L21-L25), а не что оно автоматически измерено.
- Локальные потоки без сетевого listener и без pickle, с жёстким пределом размера и SHA-256. Ответ переносит исходный хеш кадра. Команда работает только для актуального кинематически допустимого продольного кандидата. Просрочка, смена кадра или отказ дают отдельный статус и команду торможения *только для стенда*, не успешное прохождение.

Проверка из корня:

```sh
export PYTHONPATH="src:scripts/bench2drive" PYTHONDONTWRITEBYTECODE=1
python -Bs -m unittest -v test_carla_adapter
python -Bs scripts/bench2drive/pipe_roundtrip.py
```

10 тестов и локальный обмен двух процессов передали **34 560 308 B** с шестью синтетическими изображениями и вернули результат настоящего `SafetyArbiter` для скриптового кандидата. Это проверка интерфейса, не модели и не срока выполнения на стенде. Синтаксис wire-файла проверяли для Python 3.7; два процесса теста фактически были Python 3.13.

`carla_navfix.py` готовит оценку `NavFix` из разрешённых GNSS, компаса IMU и спидометра. Начало локальной системы — первая валидная точка GNSS с креплением на задней оси, не поза автомобиля из симулятора. Оценка требует подтверждённого плоского профиля без поперечного скольжения и сверяет номер кадра с часами 20 Гц. На первом замере, при пропуске или несогласованном датчике путь не оцениваем; после разрыва сбрасываем историю. Датчики и их частоту ещё нужно подтвердить на самом маршруте.

Проверка навигационного шва из корня:

```sh
export PYTHONPATH="src:scripts/bench2drive" PYTHONDONTWRITEBYTECODE=1
python -Bs -m unittest -v test_carla_navfix test_carla_adapter
python -Bs scripts/bench2drive/verify_navfix.py
```

20 тестов прошли. Синтетическая проверка реально передаёт два шестикамерных пакета через wire, восстанавливает историю с лагом 0,5 с и проверяет знак поперечного ускорения. Она не включает физический рендер CARLA, инференс или управление.

Дуговая команда в `carla_steering.py` — опциональный экспериментальный режим. Передаёт steering только из выбранной связанной траектории, если согласуются наблюдаемая геометрия, временной lookahead и калиброванный диапазон. Требует явный `SimulatorSteeringProfile` с измеренными колёсной базой, максимальным углом руля и диапазоном скоростей, а для кодирования/декодирования и приёма — явное разрешение руления с обеих сторон. Нормировка контролирует [семантику `carla.VehicleControl`](https://carla.readthedocs.io/en/0.9.15/python_api/#carlavehiclecontrol): наша положительная дуга влево передаётся отрицательной командой. Значения вне калибровки отвергаются, не молча насыщаются; продольный режим и формат пакета сохранены.

```sh
export PYTHONPATH="src:scripts/bench2drive" PYTHONDONTWRITEBYTECODE=1
python -Bs -m unittest -v test_carla_navfix test_carla_adapter test_carla_steering
python -Bs scripts/bench2drive/verify_steering_loop.py
```

28 тестов прошли. В идеальном замкнутом bicycle-стенде следующий сенсорный пакет после команды поворота показывал `y=+0,030 м`, а прямой — `0`. На идеальной дуге ошибка конца менее 1 см против 1,076 м при прямом управлении. Это подтверждение знака и обратной связи в фикстуре, не точность реального автомобиля и не результат CARLA.

`FrameSupervisor` держит один доверенный локальный процесс с существующим wire на stdio. `exchange` использует один фактический абсолютный deadline для записи и чтения. После тайм-аута или чужого/обрезанного ответа этот worker помечается непригодным и не обслуживает следующий кадр. Создание процесса и его ожидание при завершении — вне бюджета обработки. Для руления обе стороны по-прежнему явно разрешают режим.

```sh
export PYTHONPATH="src:scripts/bench2drive" PYTHONDONTWRITEBYTECODE=1
python -Bs -m unittest -v test_carla_frame_supervisor test_carla_navfix test_carla_adapter test_carla_steering
python -Bs scripts/bench2drive/verify_frame_supervisor.py
```

39 тестов, включая 11 новых. В локальном mock-обмене полный пакет 34,56 МБ не блокирует обработчик бесконечно: при бюджете 120 мс заблокированная запись возвращает `deadline_expired` примерно за 122 мс. Это измерение на этой ОС, а не утверждение, что отказ всегда успеет до заданной границы. Просроченный ответ не может превратиться в команду следующего кадра. [Реальная локальная проверка Fast/Slow](hybrid-live-timing.md) измерялась отдельно на моделях, без CARLA.

## Worker текущего кадра

`carla_live_worker.py` соединяет входной wire, `SensorHistory`, `LiveObjectTimeSession` и `translate_control`. Точка загрузки — доверенный локальный `--factory модуль:функция`, который возвращает `ObjectTimeHybrid`; сами кадры не указывают, что загружать. Нативные логи не попадают в бинарный stdout. У процесса есть локальный бюджет, но общий дедлайн обмена проверяет `FrameSupervisor` снаружи.

Обычный режим не ждёт Slow. `--same-frame-wait-s` включается только вместе с `--paused-simulator`, когда вызывающая сторона сама остановила игровые часы. Это опция для исследования текущего кадра, не гарантия авторефлексии на 20 Гц. Для экспериментов с дальними предупреждениями доступны [перепроверка трека](hybrid-forward-advice.md) и [перепроверка зоны](hybrid-forward-zone.md); оба режима не ждут Slow.

```sh
PYTHONPATH=src:scripts/bench2drive python -m pytest -q -p no:cacheprovider scripts/bench2drive
```

Локальный тест передал в отдельный процесс два настоящих по размеру шестикамерных пакета. Первый вернул отказ без истории, второй — привязанную к кадру команду торможения из штатного арбитра. Модели в этом тесте скриптовые; интервал между двумя наблюдениями — 0,5 с. Также проверены просрочка, отсутствие допустимого пути, перепутанный кадр и повреждённый пакет.

Чтобы запустить [Dev10 маршрут 3255](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/leaderboard/data/drivetransformer_bench2drive_dev10.xml#L86-L161) в `SENSORS`, нужны выделенный Linux GPU-стенд CARLA + AdditionalMaps, подтверждение частоты датчиков и измеренные задняя ось, оптика и steering curve, доверенная фабрика с реальными весами и проверка её worker через transport-supervisor и полноценный reactive замер. Виртуальные часы офлайн-сравнения в эту связь не переносим.

## Подключение evaluator

`scripts/bench2drive/mv_bench2drive_agent.py` реализует контракт [AutonomousAgent 0.0.4](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/leaderboard/leaderboard/autoagents/autonomous_agent.py): шесть RGB и три навигационных датчика из **одного** `GameTime`-кадра → `FrameSupervisor` → `VehicleControl`. Состояние мира, акторы и карта не читаются. Нечёткий номер кадра, чужой ответ и тайм-аут не превращаются в команду. Адаптер передаёт модельному планировщику цель из штатного GPS-плана. Повороты и завершение полного Dev10 на официальном стенде требуют отдельной проверки. Межкадровую связь, позу и вызов `tick` обеспечивает реальный evaluator, а не стендовый worker.

Первый валидный кадр прогревает навигацию; первые десять wire-пакетов собирают 0,5 с истории. Сетка 20 Гц учитывает накопленное округление 50 мс, опубликованных [CARLA через float32](https://raw.githubusercontent.com/carla-simulator/carla/0.9.15/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/WorldObserver.cpp#L254-L285), не меняя исходные отметки времени. Это рассчитанная погрешность, не разрешение пропускать тики.

На локальной фикстуре одного и того же 12-кадрового ряда отдельно проверили Fast-only (тяга и тормоз 0) и текущий Slow (тормоз 0,25). Тест реально поднимает subprocess и пересылает сенсорные пакеты, но **без CARLA, реальных весов и физики**. Проверена грамматика evaluator-части Python 3.7; исполняли тесты на 3.13.

Конфигурация задаётся доверенным локальным JSON (`--agent-config`, абсолютный путь без `+`). Поля:

- `project_root`, `worker_python`: абсолютные пути в рабочую копию и модельную среду Python ≥3.10.
- `factory`: проверенная локальная `module:function`; для фабрики вне репозитория указываем абсолютный `factory_import_root`. Тестовая фабрика **не** загружает модель.
- Вместо `worker_python`, `factory` и `factory_import_root` можно указать `worker_launch: {"launcher": "/abs/launcher", "manifest": "/abs/manifest.json"}`. Запускаем доверенный executable напрямую, без shell и наследования окружения evaluator. Договор запуска: `--worker --manifest …` и обычные параметры сессии, камер, контроллера и сроков; доверенный launcher сам закрепляет модельную фабрику. Не смешивать два способа запуска.
- `rear_axle_in_actor_ue_m`, `planar_verified`, `pinhole_verified`, `steering_calibration`: только после подтверждения геометрии камер, навигации и контроллера на реальном профиле стенда. Не включать калибровочные флаги вместо измерений. Прототип продольных коэффициентов тоже надо проверить на Lincoln MKZ.
- Опциональные `camera_profile` (`stock` или `near_stereo`) и `stereo_restart` описаны в [лабораторном допуске к возобновлению](hybrid-stereo-restart.md). По умолчанию профиль `stock`, допуск выключен. Для включения требуется текущий Slow с подтверждённым удержанием тика и отдельная проверка актуальной оптики.
- `startup_budget_s`, `frame_budget_s`, `slow_budget_s`: реальные часы, не время симуляции. Если проверена синхронная блокировка игрового тика, для исследования строго текущего ответа можно явно указать `synchronous_wait_verified: true` и `same_frame_wait_s`. Это замедляет физическую симуляцию относительно стены и **не подтверждает** 10/20 Гц в реальном времени. Режимы `fast`, `timed`, `forward`, `forward-zone` и их ограничения описаны в [реактивном тесте транспорта](hybrid-reactive-wire.md).
- `observation_stride_ticks: 10` при `synchronous_wait_verified: true` — отдельный **пошаговый** профиль, соответствующий траекториям с шагом `0,5 с`: проверяем все девять сенсоров и обновляем одометрию на каждом тике 20 Гц, но пересылаем изображения в модель на первом валидном `NavFix`, затем через каждые 10 тиков. Один проверенный управляющий шаг действует до следующего sample, но не становится новым решением и не переиздаёт Slow lease. Отказ даёт тормоз, повреждённый или пропущенный тик прекращает эпизод. По умолчанию остаётся `1`, отдельный обмен на каждом тике. Этот режим измеряет фиксированное *игровое* время, не независимый от Fast реальный такт.
- `limit_slow_forward_effort: true` — отдельный диагностический профиль для прямого случая: намеченный `timed` шаг Slow должен не увеличивать нормированную тягу и не выпускать тормоз по сравнению с проверенным на том же кадре Fast. Требует `observation_stride_ticks: 10`, намеренное синхронное ожидание, без руля и правил рестарта. Этот запрет не определяет свободную полосу и не является гарантией безопасности траектории.

На подготовленном Linux GPU стенде (команда пока **не запускалась**, нужен минимум CARLA 0.9.15 с AdditionalMaps и доверенная фабрика с реальными весами):

```sh
cd "$B2D_ROOT"
export CARLA_ROOT SCENARIO_RUNNER_ROOT="$B2D_ROOT/scenario_runner"
export PYTHONPATH="$CARLA_ROOT/PythonAPI/carla:$CARLA_EGG:$B2D_ROOT/leaderboard:$SCENARIO_RUNNER_ROOT:$MV_PROJECT_ROOT/scripts/bench2drive"
"$EVALUATOR_PY37" leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes leaderboard/data/drivetransformer_bench2drive_dev10.xml \
  --routes-subset 3255 --track SENSORS --repetitions 1 \
  --agent "$MV_PROJECT_ROOT/scripts/bench2drive/mv_bench2drive_agent.py" \
  --agent-config "$MV_VERIFIED_CONFIG" --traffic-manager-seed 0 --checkpoint "$MV_RESULTS_JSON"
```

Сохраняем не только итоговый JSON: нужны номера и времена сенсоров, реально применённые команды, новые RGB после `tick`, wall-time и исходы маршрута. Один smoke не проверяет целевые метрики Word и не эквивалентен NAVSIM/replay.

## Предварительная проверка официального маршрута

```sh
python3.7 scripts/bench2drive/preflight_carla_0915.py \
  --routes "$B2D_ROOT/leaderboard/data/drivetransformer_bench2drive_dev10.xml" \
  --carla-root "$CARLA_ROOT"
```

Проверяем точный XML версии `0.0.4` (Town13, `ParkingCrossingPedestrian`, 60 точек, 118,025 м по XY, подъём 1,6 м), архитектуру бинарника, платформу и версию Python. Можно добавить `--rpc-port` к своему уже запущенному серверу на loopback: сверяются версии клиента и сервера 0.9.15, доступность Town13 и запрет `no_rendering_mode`; карта и мир не меняются. Отсутствие проблем в метаданных ничего не говорит о полноте RGB, калибровке или достаточности производительности.

На проверенном Mac `Darwin/arm64` этот префлайт подтвердил маршрут, но выявил отсутствие подходящего локального серверного профиля. Официальный [тег контейнера](https://hub.docker.com/layers/carlasim/carla/0.9.15/images/sha256-1af47c314443f4a2d0869ac399c5b5eabde138a5bc39dd31dcbb1540e22f5588) — `linux/amd64`; возможность рендерить его на Mac не подтверждена. [Off-screen и no-rendering различаются](https://carla.readthedocs.io/en/0.9.15/adv_rendering_options/#off-screen-vs-no-rendering): во втором режиме камера не даёт нужного изображения. На Linux аппаратный off-screen рендер и AdditionalMaps проверили отдельно от модели.

Для первого фактического запуска нужны Linux `amd64` с проверенным Vulkan-рендером, карты и отдельная переносимая модельная среда. [Evaluator сам запускает CARLA](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/leaderboard/leaderboard/leaderboard_evaluator.py#L179-L225); одного удалённого `--host` недостаточно. Для неизменённого evaluator оставляем Python 3.7: [его парсер вызывает `Element.getchildren()`](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/leaderboard/leaderboard/utils/route_parser.py#L104-L124). Прежде чем запускать оба режима на маршруте, получить минимум 12 последовательных полных пакетов девяти датчиков и измерить оптику, заднюю ось, планарность и рулевую характеристику на фактическом автомобиле. Префлайт этот запуск не заменяет.

## Закреплённый запуск моделей

```sh
/absolute/repo/scripts/bench2drive/native_worker_launcher.py --inventory --manifest /absolute/model-profile.json
/absolute/repo/scripts/bench2drive/native_worker_launcher.py --preflight --manifest /absolute/model-profile.json
```

`--inventory` проверяет список исходников, SHA-256 исходных адаптеров и наличие явно разрешённых артефактов. Это не проверка содержимого весов и не инференс. `--preflight` отдельно загружает закреплённые DINO, прогнозные головы, Bridge/Pythia и независимый детектор, проверяет версии и веса. Фабрика и команда wire закреплены в launcher; произвольный `--factory` снаружи не принимается. Worker получает отдельный временный каталог, не наследует пользовательское окружение; в проверенном Darwin-профиле работает без сети и без доступа к аннотациям оценщика. Тот же executable подходит в `worker_launch`.

Текущий состав реальной фабрики проверен на `Darwin/arm64`. Linux явно отклоняется до квалификации другого модельного загрузчика. Разделение evaluator/worker снимает конфликт версий Python, но само по себе **не** решает перенос модели и рендер на Linux.

Результаты [прогонов по новому датчиковому шву](hybrid-sampled-wire.md): нативные модели и локальная реактивная физика через тот же callback, без отдельного CARLA-сервера.
