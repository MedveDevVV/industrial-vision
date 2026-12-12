#!/usr/bin/env bash
set -e

echo "=== 1. Создание изолированного venv ==="
python3 -m venv --system-site-packages venv
./venv/bin/pip install --upgrade pip

echo "=== 2. Установка зависимостей в локальный venv ==="
./venv/bin/pip install -r requirements.txt

echo "=== Готово! Запуск: ==="
echo "QT_QPA_PLATFORM=offscreen ./venv/bin/python -m src.main --source <путь_к_видео>"