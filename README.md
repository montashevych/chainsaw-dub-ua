# VideoDub UA Studio

Локальна AI-студія для автоматичного перекладу й українського дубляжу/закадрової озвучки відео (японська, корейська, тайська, китайська, англійська → українська) **без перекодування відеоряду (`-c:v copy`)**.

> **Local-first AI video dubbing studio** powered by `faster-whisper` + Silero VAD, local LLMs (`LM Studio` / `Ollama` / `NLLB-200`) or Google Gemini API, `Demucs` vocal separation, `HolosTTS (StyleTTS2 v2)`, and `FFmpeg`.

---

## Можливості

- **Без втрати якості відео (`-c:v copy`):** витягує лише аудіодоріжку, зводить нову українську доріжку і вшиває назад у `.mp4` або `.mkv` разом з оригіналом і субтитрами `.srt`.
- **Точна синхронізація мовлення:** локальний Whisper GPU (`faster-whisper`) + **Silero VAD** із незалежним розпізнаванням кожного фрагмента мовлення *(плюс опційний хмарний Whisper API: **Groq / OpenAI**)*.
- **Local-first переклад:**
  - **LM Studio** (рекомендовано: `Gemma 4`, `Qwen 3.5` тощо) — безкоштовно, локально, без API-ключів, з автоматичним звільненням VRAM між етапами.
  - **NLLB-200** (600M / 1.3B) — офлайн seq2seq на GPU.
  - **Ollama** — локальний сервер.
  - **Google Gemini API** — опційний хмарний режим.
  - **OpenAI-сумісний API** — **OpenAI**, **OpenRouter**, **DeepSeek**, **Groq** тощо (єдиний адаптер через Base URL + ключ).
- **Природна українська озвучка та ролі:**
  - **HolosTTS (StyleTTS2 v2)** — 27 студійних українських голосів (16 чоловічих, 11 жіночих).
  - Розподіл до **4 ролей персонажів** (`Чол. 1`, `Чол. 2`, `Жін. 1`, `Жін. 2`).
  - Режим **автоклонування** (із пропуском логотипу студії `clone_skip_seconds`) та клонування з власного аудіозразка.
  - Альтернативи: **Edge TTS** (`Остап` / `Поліна`), **Azure AI Speech TTS** (`500K chars/mo` free), **Google Cloud TTS** (`1M chars/mo` free WaveNet), **Google Gemini TTS** (4 ролі), **OpenAI TTS API** (4 ролі) та **ElevenLabs TTS API** (автопідбір `premade`-голосів, 4 ролі).
- **Чистий фон / саундтрек:** опційне **потокове** відділення голосу від музики та ефектів через **Meta Demucs (`htdemucs`)** на CUDA (частинами по 5 хв — низьке споживання VRAM навіть на 2–3-годинних фільмах).
- **Автоматичні чекпоінти та продовження (resume):** усі етапи (`audio_48k.wav`, Demucs, Whisper та кожен пакет перекладу) зберігаються в `_cache/`, тому при збої або скасуванні обробка продовжується з місця зупинки (плюс авто-поділ проблемних JSON-пакетів у LM Studio).
- **3-вкладковий Gradio UI:**
  1. **Студія перекладу** — повний запуск (прямий шлях до великих файлів без копіювання, вибір тривалості тесту `60–300 с`, регулятори гучності озвучки й фону, єдиний прогрес-бар, живий лог і панель стану GPU).
  2. **Редактор і швидка переозвучка** — правка реплік/наголосів (`+`), зміна голосів і миттєва перезбірка з кешу без повторного Whisper/Demucs.
  3. **Історія та система** — список готових робіт та очищення кешу.

---

## Архітектура пайплайну

```mermaid
flowchart LR
    A["Відео (.mp4 / .mkv)"] --> B["FFmpeg: витяг аудіо"]
    B --> C["Demucs GPU (опційно)"]
    B --> D["ASR: Silero VAD + faster-whisper / Groq·OpenAI API"]
    D --> E["Переклад і ролі (LM Studio / NLLB / Ollama / Gemini / OpenAI-API)"]
    E --> F["TTS (HolosTTS / Edge / Azure / GCloud / Gemini / OpenAI / ElevenLabs)"]
    C --> G["Float32 Mixer (ducking + limiter)"]
    F --> G
    G --> H["FFmpeg (-c:v copy) + .srt"]
```

---

## Системні вимоги

- **OS:** Windows 10 / 11 (x64)
- **GPU:** NVIDIA з підтримкою CUDA 12.x (перевірено на **RTX 5070 12 GB VRAM**)
- **Python:** 3.12 (x64)
- **Місце на диску:** ~20 ГБ (`.venv` + локальні ваги моделей у `.cache/`, які завантажуються автоматично при першому запуску; у Git-репозиторій не потрапляють)
- **Опційно:** [LM Studio](https://lmstudio.ai/) для локального перекладу або API-ключ [Google AI Studio](https://aistudio.google.com/apikey)

---

## Швидкий старт

```bash
git clone https://github.com/montashevych/chainsaw-dub-ua.git
cd chainsaw-dub-ua
```

1. Двічі клікніть **`install.bat`** — скрипт створить `.venv`, встановить PyTorch CUDA 12.8 та всі залежності з `requirements.txt`.
2. *(Опційно)* Запустіть **LM Studio**, завантажте модель (наприклад, `gemma-4-12b-qat` або `qwen3.5-9b`) і увімкніть **Local Server** (`http://127.0.0.1:1234`).
3. Двічі клікніть **`start.bat`** — відкриється інтерфейс за адресою `http://127.0.0.1:7860`.

### Ручне встановлення

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

---

## Структура проєкту

```text
chainsaw-dub-ua/
├── app.py                   # Тонка точка входу (bootstrap + запуск Gradio)
├── src/
│   ├── config.py            # Шляхи, .cache/, .env-хелпер, Windows WMI bypass, очистка VRAM
│   ├── models.py            # Dataclasses (Segment, DubbingConfig, DubbingResult) та реєстри голосів
│   ├── pipeline.py          # Оркестрація повного дубляжу й швидкої переозвучки
│   ├── audio/               # Робота зі звуком і відео
│   │   ├── ffmpeg.py        # Витяг аудіо, обрізка, муксинг (-c:v copy)
│   │   ├── mixer.py         # Float32 стерео-мікшер (ducking, atempo, limiter)
│   │   └── separator.py     # Meta Demucs (lazy-loaded)
│   ├── asr/                 # Розпізнавання мовлення (lazy-loaded)
│   │   ├── common.py        # Спільні хелпери та об’єднання сегментів
│   │   ├── local_whisper.py # Silero VAD + faster-whisper GPU
│   │   └── cloud_whisper.py # Groq / OpenAI Whisper API
│   ├── translators/         # Переклад і розмітка 4 ролей (lazy-loaded)
│   │   ├── common.py        # Pydantic-схеми, промпт, JSON-парсер, write_srt
│   │   ├── lmstudio.py      # LM Studio HTTP + авто-вивантаження VRAM
│   │   ├── ollama.py        # Ollama HTTP (think: false, keep_alive: 0)
│   │   ├── openai_compat.py # OpenAI / OpenRouter / DeepSeek / Groq API
│   │   ├── nllb.py          # Локальний NLLB-200 на GPU
│   │   └── gemini.py        # Google Gemini / Vertex AI Express SDK
│   ├── tts/                 # Синтез мовлення (lazy-loaded)
│   │   ├── holos.py         # HolosTTS (StyleTTS2 v2), 27 голосів, автоклонування
│   │   ├── edge.py          # Microsoft Edge TTS
│   │   ├── gemini.py        # Google Gemini TTS (4 ролі)
│   │   └── cloud_api.py     # Azure AI Speech, Google Cloud, OpenAI та ElevenLabs TTS
│   └── ui/                  # Модульний Gradio-інтерфейс
│       ├── styles.py        # CSS, прогрес-бар, картки статусу й GPU-телеметрії
│       ├── handlers.py      # Обробники подій, пресети, стрімінг логів
│       └── tabs/            # Окремі вкладки: studio_tab, editor_tab, history_tab
├── scripts/                 # Автотести пайплайну та перевірка середовища
└── install.bat / start.bat / run_tests.bat
```

---

## Безпека та конфіденційність

- Усі локальні моделі й кеш зберігаються в `.cache/`, результати — в `outputs/`, ключі — лише локально у `.env` (усі ці шляхи додано до `.gitignore`).
- Gradio слухає виключно локальну адресу `127.0.0.1:7860` (`GRADIO_ANALYTICS_ENABLED=False`).

---

## Ліцензія

[MIT](LICENSE)
