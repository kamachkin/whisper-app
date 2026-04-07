# WhisperApp

Локальное приложение для транскрибации аудио и видео файлов с помощью [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Всё работает офлайн, данные не покидают компьютер.

## Возможности

- Транскрибация видео и аудио (mp4, mkv, mp3, wav, flac и др.)
- Стриминг текста в реальном времени (SSE)
- 4 модели Whisper: tiny, base, small, medium
- 99+ языков с автоопределением
- История транскрибаций с поиском и превью
- Встроенный медиаплеер
- Тёмный интерфейс

## Быстрый старт (пользователь)

1. Скачайте `WhisperApp.exe`
2. Запустите — всё настроится автоматически
3. Скачайте нужную модель в **Настройках** (⚙) внутри приложения

При первом запуске:
- Создастся `Документы/WhisperApp/` с нужной структурой
- Откроется браузер с интерфейсом
- На рабочем столе появится ярлык

> **Модели не обязательно класть рядом с `.exe`** — их можно скачать прямо из интерфейса в разделе Настройки. Но если положить папку `models/` рядом с `.exe`, они скопируются автоматически при первом запуске:
>
> ```
> WhisperApp.exe
> models/           ← опционально
>   ├── models--Systran--faster-whisper-tiny/
>   ├── models--Systran--faster-whisper-base/
>   └── ...
> ```

## Структура данных

```
Документы/WhisperApp/
├── models/      ← модели Whisper
├── history/     ← транскрибации
├── temp/        ← исходные файлы
└── settings.json
```

## Разработка

### Требования

- Python 3.10+
- FFmpeg (должен быть в PATH, или положить `ffmpeg.exe` / `ffprobe.exe` в папку `ffmpeg/`)

FFmpeg можно скачать с [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) или установить через `winget install ffmpeg`.

### Установка

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Запуск

```bash
python app.py
```

Сервер поднимется на `http://localhost:8000` и откроет браузер.

### Сборка .exe

```bash
pip install pyinstaller
```

Для сборки нужны `ffmpeg.exe` и `ffprobe.exe` в папке `ffmpeg/`:

```bash
pyinstaller build.spec --noconfirm
```

Результат: `dist/WhisperApp.exe`

## Стек

- **Бэкенд:** FastAPI + Uvicorn
- **Фронтенд:** HTML/CSS/JS (один файл)
- **Транскрибация:** faster-whisper (CTranslate2)
- **Медиа:** FFmpeg
- **Сборка:** PyInstaller
