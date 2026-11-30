# Сенсорный шов MV для Bench2Drive

Шов под [Bench2Drive 0.0.4](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.4) и CARLA 0.9.15. Мы проверили формат входа и транспорт локально. Официальный симулятор пока не запускали.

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

Чтобы запустить [Dev10 маршрут 3255](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/leaderboard/data/drivetransformer_bench2drive_dev10.xml#L86-L161) в `SENSORS`, нужны выделенный Linux GPU-стенд CARLA + AdditionalMaps, подтверждение частоты датчиков и измеренные задняя ось, оптика и steering curve, подключение реального MV worker с весами к transport-supervisor и полноценный reactive замер. Виртуальные часы офлайн-сравнения в эту связь не переносим.
