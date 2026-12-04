# cctv-multicam

Учёт посетителей магазина по камерам: **каждый вход и выход на камере у двери, роль (покупатель или сотрудник), один ID на
визит и карточка в CRM Refloor.** Плюс запись обеих камер, пока внутри покупатель, и сайт владельца для проверки.

- Как это работает и с каким качеством — [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)
- Развернуть на новой машине (Docker или Windows) — [docs/SETUP.md](docs/SETUP.md)
- Все настройки, пароли и адреса камер — один файл [config/cctv.env.example](config/cctv.env.example) → `config/cctv.env`
- Обслуживание: включить/выключить, перезапуск, логи, обновление — [docs/OPERATIONS.md](docs/OPERATIONS.md)
- Что изменилось в каждой версии — [CHANGELOG.md](CHANGELOG.md); как вести работу и выпускать версии — [CONTRIBUTING.md](CONTRIBUTING.md)

## Быстрый старт (Docker)

```bash
git clone https://github.com/Ju1ceL0ver/cctv-multicam.git && cd cctv-multicam && git checkout v1.0.0
mkdir -p volumes && unzip cctv-models-1.0.0.zip -d volumes        # пакет моделей из вложений выпуска
cp config/cctv.env.example config/cctv.env                         # заполнить ДО запуска: пароль камеры, токен CRM
docker compose up -d
```

Сайт — `http://<машина>:5070/?key=<ключ>`.

## Что где

| что | файл |
|---|---|
| живая дверь: модель doorseg_c, трекер, правила стороны | `multicam/door_live_seg.py`, `door_model.py`, `door_seg_track.py`, `zone_lab/` |
| камера | `multicam/camera.py` |
| роль покупатель / сотрудник | `multicam/door_role.py`, `staff_model.py`, `reid.py` |
| ID визитов | `multicam/door_event_feats.py`, `door_presence.py`, `door_identity.py` |
| отправка в CRM | `multicam/door_crm.py` + `retail_analytics/` (конфиг камеры, отправитель карточек) |
| запись камер | `jobs/raw_recorder.py`, когда записывать — `multicam/customer_recording.py` |
| смотритель | `multicam/keeper.py` |
| сайт владельца | `multicam/review_site.py` |
| настройки и пути | `config/cctv.env`, `multicam/settings.py` |
| Docker | `docker/Dockerfile`, `compose.yaml` |
| пакет моделей для новой машины | `tools/models_pack.py` |

## Ветки

- **`main`** — только выпущенные, полностью рабочие версии (тег `vX.Y.Z` на каждую). Брать отсюда.
- **`dev`** — следующая версия.
- **`feature/…`**, **`fix/…`** — одна задача; вливается в `dev` через pull request.
- **`research`** — опыты, обучение моделей, разметка, история всех экспериментов (`docs/HISTORY.md`); в выпуски не идёт.
- **`archive/experiments`** — старые опыты, только для чтения.

## Тесты

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m pytest -q tests retail_analytics/tests
```
