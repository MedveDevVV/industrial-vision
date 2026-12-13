# Industrial Vision

Программный модуль технического зрения для мониторинга видеопотока с камеры или видеофайла на рабочих станциях (`x86_64`) и одноплатных компьютерах на базе RISC-V с аппаратным NPU (`TH1520` / `riscv64`, Sipeed Lichee Pi 4A под RevYOS).

## Реализованные возможности

* **Детекция объектов и трекинг:** обнаружение объектов (включая `person`, а также классы транспорта `0, 2, 3, 5, 7`) с отслеживанием треков (`bytetrack` или `botsort` через Ultralytics на CPU/GPU; `SimpleIoUTracker` для NPU-графов `.bm`).


* **Контроль запретных зон (ROI):** проверка попадания по нижней центральной точке bbox в нормализованный полигон ROI (`[0.0, 1.0]`) с подтверждением на нескольких кадрах (`ROIEventEngine`, по умолчанию `confirmation_frames=7`).


* **Контроль средств индивидуальной защиты (PPE):** двухэтапный анализ `person -> crop -> PPE` с фильтрацией по минимальной высоте человека (`min_person_height: 120`), оценкой статусов каски и жилета (`VIOLATION`, `COMPLIANT`, `UNKNOWN`) и временным подтверждением нарушений (`ppe_helmet_missing`, `ppe_vest_missing`).


* **Обнаружение дыма и огня:** детекция классов `smoke` и `fire` с шагом обработки кадров (`frame_step`) и скользящим окном подтверждения (`SmokeFireEventEngine`).


* **Детектор разливов:** сегментация по диапазонам HSV, морфологическая обработка (`MORPH_OPEN` / `MORPH_CLOSE`), фильтрация контуров по площади и опционально по ROI, подтверждение через `SpillEventEngine`.


* **События, артефакты, мониторинг и REST API:** регистрация событий с `cooldown` (`EventEngine`), запись логов в `logs/`, сохранение `event.json` и `snapshot.jpg` в `events/`, сбор системных метрик и latency (`SystemMonitor`, `LatencyTracker`) и HTTP API на FastAPI.



## Поддерживаемые платформы и модели

* **CPU / GPU (`x86_64` / `amd64`):** автовыбор по `resolve_model_path` с поддержкой `pt` и `onnx` (`runtime.backend: auto | pt | onnx`).


* **NPU TH1520 (`riscv64`):** автоматический подбор скомпилированных графов `.bm` (с проверкой валидности `shl.hhb.bm` и возможностью докомпиляции через `hhb_jit` / `model.params` при наличии) и fallback на `.onnx` при `backend: auto | onnx`.



## Установка и настройка

Клонируйте репозиторий и перейдите в каталог проекта:

```bash
git clone https://github.com/MedveDevVV/industrial-vision.git
cd industrial-vision

```

### Вариант 1. Скрипт `setup.sh` (рекомендуется для `x86_64` и `riscv64`)

```bash
./setup.sh

```

На `x86_64` скрипт создаёт `./venv` и устанавливает пакеты из `requirements.txt`. На `riscv64` создаётся `./venv --system-site-packages`, доустанавливаются недостающие пакеты и настраивается `onnxruntime` (включая локальный wheel или `hhb_onnxruntime` для `riscv64` при необходимости).

### Вариант 2. Ручная установка через `venv` и `requirements.txt`

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

```

## Структура проекта

```text
├── configs/
│   ├── configuration.yaml          # Основные параметры видео, моделей, детекторов, ROI и API
│   ├── dataset.yaml                # Пути к train/val/test
│   └── trackers/
│       ├── botsort.yaml            # Настройки BoT-SORT (с ReID)
│       └── bytetrack.yaml          # Настройки ByteTrack
├── docs/
│   ├── architecture.md             # Описание архитектуры
│   ├── architecture.mmd            # Диаграмма конвейера и компонентов (Mermaid)
│   ├── architecture.svg            # SVG-схема архитектуры
│   └── stage-4-training.md         # Отчёт по датасету и обучению PPE-модели
├── notebooks/
│   └── industrial_vision_stage_4.ipynb
├── scripts/
│   ├── benchmark_onnx.py           # Бенчмарк PyTorch vs ONNX Runtime на CPU
│   └── compile_npu_models.py       # Патч блоков YOLO11, экспорт в raw ONNX и компиляция через hhb (--board th1520)
├── src/
│   ├── analytics/                  # ROI, PPEAssessor и движки подтверждения событий
│   ├── api/                        # FastAPI приложение (app.py) и потокобезопасное состояние (state.py)
│   ├── app/                        # Разбор аргументов CLI (arguments.py) и главный цикл (application.py)
│   ├── capture/                    # VideoSource, FrameBuffer, CaptureWorker, FPSMeter
│   ├── inference/                  # Detector, NPUYoloRunner, PPEDetector, SmokeFireDetector, SpillDetector, types.py
│   ├── monitoring/                 # LatencyTracker и SystemMonitor
│   ├── utils/                      # model_resolver.py
│   ├── visualization/              # Отрисовка рамок, ROI, PPE, дыма/огня, разливов и FPS
│   ├── config.py                   # Загрузка configs/configuration.yaml
│   ├── logger.py                   # Ротация логов в logs/
│   └── main.py                     # Точка входа
├── requirements.txt
└── setup.sh

```

## Конфигурация

Основные настройки хранятся в `configs/configuration.yaml` (переопределяются частью аргументов CLI):

* `app` — `name`, `log_level` (`INFO` и др.).


* `runtime` — `backend` (`auto`, `pt`, `onnx`).


* `video` — `source` (по умолчанию `0`), `reconnect_sec` (`2.0`), `max_attempts` (`5`).


* `model` — базовый путь `path` (по умолчанию `models/person/yolo11n.pt`) и `confidence` (`0.3`).


* `tracking` — `tracker` (`bytetrack` или `botsort`, конфиги в `configs/trackers/`).


* `ppe` — `enabled`, `model_path` (`models/ppe/ppe_yolo11n_best.pt`), `confidence` (`0.25`), `imgsz` (`320`), `min_person_height` (`120`), `confirmation_frames` (`3`).


* `smoke_fire` — `enabled`, `model_path` (`models/smoke_fire/best.pt`), `confidence` (`0.3`), `confirmation_frames` (`3`), `confirmation_window` (`5`), `frame_step` (`5`).


* `roi` — `enabled` (`false`) и `points` (список нормализованных координат `[x, y]` в `[0.0, 1.0]`).


* `spill` — `enabled`, `hsv_ranges` (списки `lower` и `upper`), `min_area` (`2000`), `kernel_size` (`5`), `use_roi` (`false`), `confirmation_frames` (`3`), `confirmation_window` (`5`).


* `inference` — `update_interval_ms` (`200`).


* `api` — `enabled` (`true`), `host` (`0.0.0.0`), `port` (`8000`).



## Запуск приложения

Запуск из корня репозитория:

```bash
# Источник и интервал из configs/configuration.yaml
./venv/bin/python -m src.main

# Видеофайл и интервал обработки в миллисекундах
./venv/bin/python -m src.main --source "path/to/video.mp4" --update-interval 300

# Камера по индексу
./venv/bin/python -m src.main --source 0 --update-interval 200

```

При запуске по SSH без локального дисплея:

```bash
QT_QPA_PLATFORM=offscreen YOLO_AUTOINSTALL=False ./venv/bin/python -m src.main --source 0 --update-interval 200

```

Выход из окна просмотра — клавиша `q` (либо остановка процесса `Ctrl+C`).

## REST API, логи и артефакты

При включённом `api` сервис запускается на `host:port` из конфига (по умолчанию `0.0.0.0:8000`):

* `GET /health` — возвращает `{"status": "ok"}`.


* `GET /status` — статус камеры (`initializing`, `connected`, `error`), состояние загрузки модели (`loaded` / `not_loaded`), `capture_fps` и `fps` конвейера.


* `GET /events` и `GET /events/{event_id}` — список событий и получение события по `event_id` (или `404`).


* `GET /cameras` — информация о камере (`camera_id`, `status`).


* `POST /config/thresholds` — динамическое обновление `person_confidence`, `ppe_confidence`, `smoke_fire_confidence` (диапазон `[0.0, 1.0]`).


* `POST /config/zones` — динамическое включение/отключение ROI (`enabled`) и обновление точек полигона (`points`, минимум 3 точки с координатами в `[0.0, 1.0]`).



Каталоги вывода:

* `logs/` — `application.log`, `ai_events.log`, `camera_errors.log`, `system_monitoring.log` (ротация по `5 MB`, до `5` бэкапов).


* `events/` — каталоги событий с `event.json` и `snapshot.jpg` (создаются при сохранении доказательств через `save_evidence`).



## Вспомогательные скрипты и материалы

* `scripts/benchmark_onnx.py` — сравнение `models/person/yolo11n.pt` и `models/person/yolo11n.onnx` на синтетическом входе `640x480` (latency `Avg/P95/Max`, `FPS`, размер файла и `RSS RAM`).


* `scripts/compile_npu_models.py` — подготовка калибровочных изображений, патч блоков `C2f`, `C2PSA` и `Attention`, экспорт raw ONNX (`opset 12`) и компиляция через `hhb` под `--board th1520` (`int8_asym`).


* `docs/stage-4-training.md` и `notebooks/industrial_vision_stage_4.ipynb` — подготовка разделения `70/15/15` на базе `Ultralytics Construction-PPE` (`helmet`, `no_helmet`, `vest`, `no_vest`) и метрики обучения/теста.