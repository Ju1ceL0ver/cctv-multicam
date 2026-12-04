# Развернуть на новой машине

Что понадобится:

- **Видеокарта NVIDIA** с драйвером под CUDA 13 (проверено на RTX 3060 12 ГБ; дверь занимает 1–2 ГБ). Процессор от 8 потоков,
  память от 16 ГБ.
- **Сеть до камер** (RTSP, порт 554) и доступ в интернет к CRM.
- **Диск:**
  - сырая запись — около 1,8 ГБ в час на камеру, только пока внутри покупатель;
  - клипы и кадры событий — около 1 ГБ в день.
- **Пакет моделей** `cctv-models-<версия>.zip` (около 2 ГБ). Он лежит во вложениях выпуска на GitHub (и копией на git-сервере
  магазина). Это веса и файлы,
  которых нет в git: модель двери, модель роли, зоны двери, пустой зал, ReID.

Есть два способа: Docker (любая машина) или как на машине магазина (Windows без Docker).

## Способ 1. Docker

Нужно: Docker с NVIDIA Container Toolkit (Linux) или Docker Desktop на WSL2 (Windows). Проверка:
`docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi` — должна показать видеокарту.

```bash
# 1. код нужной версии
git clone https://github.com/Ju1ceL0ver/cctv-multicam.git && cd cctv-multicam
# в сети магазина то же самое есть на Gitea: http://100.98.109.32:3000/owner/cctv-multicam.git (через Tailscale)
git checkout v1.0.0

# 2. модели: распаковать пакет в volumes/ (data/ -> volumes/data, models/ -> volumes/models)
mkdir -p volumes && unzip cctv-models-1.0.0.zip -d volumes      # Windows: tar -xf cctv-models-1.0.0.zip -C volumes

# 3. настройки: пароль камеры, токен CRM и т. д. (каждая строка объяснена в файле).
#    Файл нужно создать ДО первого запуска: иначе Docker создаст на его месте папку.
cp config/cctv.env.example config/cctv.env
nano config/cctv.env

# 4. запуск
docker compose pull            # готовый образ ghcr.io/ju1cel0ver/cctv-multicam:1.0.0
docker compose up -d
docker compose logs -f         # смотритель пишет, что запустил
```

Если `docker compose pull` не может скачать образ (нет доступа к ghcr.io), его можно собрать на месте:
`docker compose build`. Это 15–20 минут, нужен интернет.

Частые ошибки:

- `config/cctv.env is a folder` — файл настроек не был создан до запуска. `docker compose down`, удалить папку
  `config/cctv.env`, сделать шаг 3, `docker compose up -d`.
- `denied` при `docker compose pull` — образ на ghcr.io закрыт. Владелец открывает его один раз: GitHub → Packages →
  cctv-multicam → Package settings → Change visibility → Public. Или собрать на месте (`docker compose build`).
- Время в событиях не местное — проверьте `TZ=` в `config/cctv.env`.

Проверка, что всё работает:

1. `docker compose ps` — контейнер `healthy`: смотритель жив.
2. Сайт: `http://<машина>:5070/?key=<ключ>`. Ключ — `CCTV_SITE_KEY` в настройках, а если он пустой, — файл
   `volumes/state/_labelers_key.txt`, который создаётся при первом запуске.
3. `/livestream` показывает камеру 1 с разметкой (только в часы `CCTV_DOOR_HOURS`).
4. Лог смотрителя — `volumes/data/logs/keeper.log`, лог двери — `volumes/data/live/live_seg.log`.

Где что лежит на машине:

| папка | что |
|---|---|
| `config/cctv.env` | все настройки и пароли |
| `volumes/data` | всё, что пишет система (события, клипы, ID визитов, журнал CRM, логи) и веса живых моделей |
| `volumes/models` | `yolo26s-seg.pt`, `yolo26x-seg.pt`, `ext/` (ReID) |
| `volumes/retail` | сырая запись камер (`runs/raw`) |
| `volumes/state` | ключ сайта, служебные файлы записи |

## Способ 2. Windows без Docker (как на машине магазина)

Раскладка по умолчанию:

| что | где |
|---|---|
| код | `<дом>\cctv_ai\<папка с кодом>\` |
| окружение для двери (видеокарта) | `<дом>\cctv_ai\venv_sam3` |
| окружение для роли и ID визитов | `<дом>\cctv_ai\venv_rfdetr` |
| сырая запись | `<дом>\cctv_ai\retail_analytics\runs` |
| ReID | `<дом>\cctv_ai\ext` |

Если раскладка другая, пути задаются в разделе «папки» файла `config/cctv.env`.

1. Python 3.11. Два окружения: `venv_sam3` для двери и `venv_rfdetr` для роли и ID. Смотрителю, сайту и CRM подходит любое
   из них или третье. В каждое ставится:
   ```bat
   pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
   pip install -r requirements.txt
   ```
2. Пакет моделей:
   - `data\` — в `multicam\data\`;
   - `models\ext\` — в `<дом>\cctv_ai\ext\`;
   - `models\*.pt` — в `<дом>\cctv_ai\retail_analytics\models\` (или в папку из `CCTV_MODELS`).
3. `copy config\cctv.env.example config\cctv.env` и заполнить.
4. Задача Windows, чтобы смотритель стартовал сам. Запускается от SYSTEM, при загрузке и каждые 15 минут
   (второй запуск сам выходит, если смотритель уже работает):
   ```bat
   schtasks /Create /TN cctv-keeper-boot /SC ONSTART /RU SYSTEM /TR "\"<python>\pythonw.exe\" \"<код>\multicam\keeper_launch.py\""
   schtasks /Create /TN cctv-keeper-watchdog /SC MINUTE /MO 15 /RU SYSTEM /TR "\"<python>\pythonw.exe\" \"<код>\multicam\keeper_launch.py\""
   schtasks /Run /TN cctv-keeper-watchdog
   ```
5. Проверка — как в Docker. Логи: `multicam\data\logs\keeper.log` и `keeper_startup.log`.

## Собрать пакет моделей (на машине, где система уже работает)

```bat
python tools\models_pack.py D:\cctv-models-1.0.0.zip
```

Внутри `MANIFEST.json` с размером и sha256 каждого файла. Пакет прикладывается к выпуску на GitHub и в Gitea (`CONTRIBUTING.md`, «Выпуск версии»). Новый пакет нужен,
только когда меняются сами модели.
