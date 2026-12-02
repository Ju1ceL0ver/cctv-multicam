# cctv-multicam

Учёт посетителей магазина по камерам: **вход и выход каждого человека на камере у двери, роль (покупатель /
сотрудник), один ID на визит и карточка в CRM Refloor**. Плюс сырая запись обеих камер, сайт разметки для
владельца и конвейер визитов по залу (две камеры, план пола).

| что | где |
|---|---|
| живая дверь (сегментация doorseg_c, трекер, правила стороны) | `multicam/door_live_seg.py`, `multicam/door_seg_track.py`, `multicam/zone_lab/lab4.py` |
| роль покупатель / сотрудник | `multicam/door_role.py` |
| ID визитов | `multicam/door_event_feats.py`, `multicam/door_presence.py` |
| отправка в CRM | `multicam/door_crm.py` (через `retail_analytics/`) |
| сырая запись камер | `jobs/raw_recorder.py`, когда записывать — `multicam/customer_recording.py` |
| сайт разметки и проверки (порт 5070) | `multicam/label_pieces.py` |
| смотритель: запускает и поднимает всё по плану | `multicam/keeper.py`, план — `multicam/data/keeper_plan.json` |
| пути и настройки машины | `multicam/settings.py` (переменные `CCTV_*`) |
| камера и CRM (конфиг, отправитель карточек) | `retail_analytics/` |

Подробно о том, что работает сейчас и как мерить качество, — [docs/OPERATIONS.md](docs/OPERATIONS.md);
история всех опытов с цифрами — [docs/HISTORY.md](docs/HISTORY.md); конвейер визитов по залу —
[docs/PIPELINE_MULTICAM.md](docs/PIPELINE_MULTICAM.md).

## Версии и ветки

- **`main`** — только выпущенные, полностью рабочие версии. Каждая версия — тег `vX.Y.Z`, Docker-образ
  `ghcr.io/ju1cel0ver/cctv-multicam:X.Y.Z` и запись в [CHANGELOG.md](CHANGELOG.md). Забирать отсюда.
- **`dev`** — следующая версия: сюда сливаются готовые задачи, тесты обязаны проходить.
- **`feature/…`, `fix/…`** — работа над одной задачей, от `dev`, вливается в `dev` через pull request.
- **`archive/experiments`** — все прежние опыты (inout_lab, amodal_lab, одноразовые скрипты); только для чтения.

Как выпустить версию — [CONTRIBUTING.md](CONTRIBUTING.md).

## Запуск в Docker (любая машина с NVIDIA)

Нужно: Docker с NVIDIA Container Toolkit (на Windows — Docker Desktop на WSL2), видеокарта NVIDIA.

```bash
git clone https://github.com/Ju1ceL0ver/cctv-multicam.git && cd cctv-multicam
git checkout v1.0.0                 # нужная версия
cp .env.example .env                # камеры, токен CRM, папки
# положить данные: volumes/data (веса и разметка, см. ниже), volumes/models (yolo26x-seg.pt, osnet_*.pt, ext/)
docker compose pull                 # или: docker compose build
docker compose up -d
docker compose logs -f
```

Сайт — `http://<машина>:5070/?key=<ключ>`, ключ в `volumes/state/_labelers_key.txt`.

Что монтируется (всё — вне git):

| папка на машине | в контейнере | что там |
|---|---|---|
| `volumes/data` | `/app/multicam/data` | всё, что пишет система: события, клипы, разметка, логи; веса живых моделей (`quality_backups/doorseg_c_…`, модель роли), `keeper_plan.json` |
| `volumes/recordings` | `/app/retail_analytics/runs` | сырая запись камер (`raw/cam1`, `raw/cam2`) |
| `volumes/models` | `/models` | `yolo26x-seg.pt`, `osnet_*.pt`, `ext/` (TransReID, CSCI) |
| `volumes/state` | `/srv/cctv` | ключи сайта, pid-файлы рекордеров |

Обновление на новую версию: `CCTV_VERSION=1.1.0` в `.env`, затем `docker compose pull && docker compose up -d`.
Откат — вернуть прежний номер.

## Запуск без Docker (машина магазина, Windows)

Так система работает сейчас: три окружения Python (`venv_sam3` — видеокарта, `venv_rfdetr` — ReID и роль,
`cctv_base` — сайт, CRM, смотритель), смотритель стартует задачей Windows `cctv-keeper` (`keeper_launch.py`).
Пути по умолчанию в `multicam/settings.py` совпадают с машиной магазина; на другой машине их задают
переменными `CCTV_HOME`, `CCTV_PY_SEG`, `CCTV_PY_REID`, `CCTV_MODELS`, `CCTV_RETAIL` и т. д.

```bat
python -m venv .venv && .venv\Scripts\activate
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python multicam\keeper.py
```

## Тесты

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m pytest -q tests
```

Тесты гоняются автоматически на каждый pull request в `dev` и `main` (GitHub Actions, `.github/workflows/ci.yml`).

## Данные

В репозитории — только код, калибровка камер (`calibration/`) и небольшой ручной эталон (`ground_truth/`).
Видео, кадры, веса моделей, записи, ключи и `.env` в git не попадают никогда.
