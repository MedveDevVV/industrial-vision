#!/usr/bin/env bash
set -e

ARCH=$(uname -m)
PYPI_URL="https://pypi.org/simple"
echo "=== Архитектура: $ARCH ==="

if [ "$ARCH" = "x86_64" ] || [ "$ARCH" = "amd64" ]; then
    echo "=== 1. Создание виртуального окружения ($ARCH) ==="
    python3 -m venv venv
    ./venv/bin/pip install --upgrade pip --index-url "$PYPI_URL"

    echo "=== 2. Установка зависимостей из requirements.txt ==="
    ./venv/bin/pip install -r requirements.txt --index-url "$PYPI_URL"
else
    echo "=== 1. Создание изолированного venv ($ARCH) без sudo ==="
    python3 -m venv --system-site-packages venv
    ./venv/bin/pip install --upgrade pip --index-url "$PYPI_URL" || true

    install_if_missing() {
        local check_cmd="$1"
        local pip_pkg="$2"
        local extra_args="$3"
        if ! ./venv/bin/python -c "${check_cmd}" 2>/dev/null; then
            echo "Установка ${pip_pkg}..."
            ./venv/bin/pip install --index-url "$PYPI_URL" ${extra_args} "${pip_pkg}"
        else
            echo "[OK] ${pip_pkg} уже доступен"
        fi
    }

    echo "=== 2. Установка недостающих библиотек в локальный ./venv ==="
    install_if_missing "import yaml" "PyYAML" ""
    install_if_missing "import psutil" "psutil" ""
    install_if_missing "import requests" "requests" ""
    install_if_missing "import tqdm" "tqdm" ""
    install_if_missing "import cpuinfo" "py-cpuinfo" ""
    install_if_missing "import PIL" "pillow" ""
    install_if_missing "import numpy" "numpy" ""
    install_if_missing "import cv2" "opencv-python-headless" ""
    install_if_missing "import scipy" "scipy" ""
    install_if_missing "import matplotlib" "matplotlib" ""
    install_if_missing "import fastapi" "fastapi" ""
    install_if_missing "import uvicorn" "uvicorn" ""
    # Проверяем именно наличие ServerProtocol, чтобы перекрыть устаревший системный websockets
    install_if_missing "from websockets.server import ServerProtocol" "websockets" "--upgrade"
    install_if_missing "import torch" "torch" ""
    install_if_missing "import torchvision" "torchvision" "--no-deps"

    echo "=== 3. Настройка ONNX Runtime ($ARCH) ==="
    if ! ./venv/bin/python -c "import onnxruntime" 2>/dev/null; then
        ./venv/bin/pip install --index-url "$PYPI_URL" onnxruntime 2>/dev/null || true
    fi

    if ! ./venv/bin/python -c "import onnxruntime" 2>/dev/null; then
        LOCAL_WHL=$(find . /home /opt /tmp -maxdepth 5 -name "*onnxruntime*cp311*riscv64.whl" 2>/dev/null | head -n 1)
        if [ -n "$LOCAL_WHL" ]; then
            echo "Найден локальный wheel: $LOCAL_WHL"
            ./venv/bin/pip install --no-deps "$LOCAL_WHL"
        else
            echo "Скачивание hhb_onnxruntime для RISC-V..."
            TMP_WHL="/tmp/hhb_onnxruntime_c920-2.6.0-cp311-cp311-linux_riscv64.whl"
            curl -fL "https://github.com/zhangwm-pt/prebuilt_wheels/releases/download/20240122/hhb_onnxruntime_c920-2.6.0-cp311-cp311-linux_riscv64.whl" -o "$TMP_WHL" || true
            [ -f "$TMP_WHL" ] && ./venv/bin/pip install --no-deps "$TMP_WHL"
        fi
    else
        echo "[OK] onnxruntime уже доступен"
    fi

    echo "=== 4. Установка Ultralytics и трекера в локальный ./venv ==="
    install_if_missing "import ultralytics" "ultralytics" "--no-deps"
    install_if_missing "import lap" "lap>=0.5.12" "" || true
fi

echo "=== Готово! ==="
echo "Запуск на ноутбуке: ./venv/bin/python -m src.main --source <путь_к_видео>"
echo "Запуск на плате:    QT_QPA_PLATFORM=offscreen YOLO_AUTOINSTALL=False ./venv/bin/python -m src.main --source <путь_к_видео>"