# Обслуживание

## Включить или выключить часть системы

- **Надолго:** строки `CCTV_DOOR`, `CCTV_CRM`, `CCTV_RAW`, `CCTV_IDENTITY`, `CCTV_DOOR_HOURS` в `config/cctv.env`, затем
  перезапуск (ниже).
- **Сразу, без перезапуска:** `data/keeper_plan.json`, смотритель читает его каждую минуту. Ключи: `door_seg`, `crm`, `raw`,
  `identity`, `door_hours`. Например, `{"crm": false}` останавливает отправку в CRM.
- **Счёт CRM:** `data/live/crm/count_mode.txt` = `visit` (по визитам) или `raw` (каждый проход), действует сразу.

## CRM: куда и что отправляется

Всё — в `config/cctv.env`, раздел «CRM Refloor»:

| строка | что |
|---|---|
| `CCTV_CRM` | 1 — слать карточки, 0 — нет. На машине магазина важнее `"crm"` в `data/keeper_plan.json` |
| `RA_CRM_URL` | адрес CRM; карточка уходит POST-запросом на `<адрес>/pub/api/camera-cards/add/` |
| `RA_CRM_TOKEN` | токен (заголовок `Authorization: Bearer …`); в CRM он в `/local/camera_cards/config.php` |
| `RA_CRM_TT`, `RA_CRM_CAMERA` | код торговой точки и код камеры, как их знает CRM. Для другого магазина — свои, иначе карточки попадут в чужую точку |
| `CCTV_CRM_COUNT` | `visit` — одна карточка на визит, `raw` — каждый проход. Файл `data/live/crm/count_mode.txt` важнее и действует сразу |

Что в карточке: вход (`detect`) или выход (`left`), роль (`guest` / `employee`), время прохода (местное), вероятность
роли, кадр и вырезка человека. Формат не менять без согласования с CRM (`retail_analytics/docs/CRM.md`).

**Проверить, ничего не отправляя** — адрес, коды, токен (последние 4 знака), режим, отвечает ли CRM, сколько карточек ушло:

```bash
docker compose exec cctv python door_crm.py --check          # Docker
python multicam\door_crm.py --check                          # Windows без Docker
```

Что уже отправлено: журнал `data/live/crm/door_crm.log` (`sent` / `retry` / `rejected` / `visit_skip`), точные поля и
снимки каждой карточки — `data/live/crm/crm_outbox/`. Карточка, которую CRM не принял из-за сети, повторяется раз в
минуту; отклонённая (ошибка 4xx) не повторяется — причина в логе. После изменения настроек — перезапуск (ниже).
Отправляются только события после первого запуска отправителя: старые дни в CRM не уходят.

## Перезапуск

**Docker:** `docker compose restart`.

**Windows без Docker:**

1. Взять PID смотрителя из `multicam\data\logs\keeper.heartbeat`. Проверить по Диспетчеру задач или `wmic`, что его
   командная строка — `keeper_launch.py`.
2. Завершить его: `taskkill /PID <pid> /F`.
3. Запустить снова: `schtasks /Run /TN cctv-keeper-watchdog`.

Службы смотритель поднимет сам за минуту. Чтобы перезапустить одну службу, достаточно завершить её процесс (по PID, не по
имени `python.exe`): смотритель запустит её заново.

## Где смотреть, что происходит

| что | файл (внутри `multicam/data`, в Docker — `volumes/data`) |
|---|---|
| смотритель | `logs/keeper.log` |
| дверь | `live/live_seg.log`, здоровье раз в минуту — `live/records/health_seg_<день>.jsonl` |
| события | `live/events_cam1.jsonl` |
| роли | `live/records/roles_<день>.jsonl` |
| ID визитов | `live/records/identity_<день>.json`, лог — `door_identity/event_feats_<день>.log` |
| CRM | `live/crm/door_crm.log`, что отдано — `live/crm/crm_outbox/` |
| запись | `<CCTV_HOME>/_raw_recorder_cam1.log`, `..._cam2.log` |
| сравнение счёта за день | `door_identity/<день>/compare.json` |
| адреса туннелей | `logs/urls.json` (и ntfy, если задан `CCTV_NTFY_TOPIC`) |

## Обновить на новую версию

- **Docker:**
  1. `git fetch --tags && git checkout vX.Y.Z`
  2. `docker compose pull && docker compose up -d`
  3. Если в `CHANGELOG.md` у версии сказано «новый пакет моделей», распаковать его в `volumes/`.
- **Windows без Docker:** `git fetch --tags && git checkout vX.Y.Z`, затем перезапуск смотрителя (выше).

Откат — то же самое с прежним номером версии. Данные (`data/`, записи) от версии не зависят.

## Диск

Когда свободно меньше `RA_FREE_GB`, смотритель удаляет самые старые дни сырой записи, но не моложе `RA_KEEP_DAYS`.
Клипы и кадры событий (`data/live/clips_seg`, `event_views`, `snapshots`) не удаляются: это около 1 ГБ в день, их чистят
вручную, когда они больше не нужны.

## Правила

- Процессы завершаются только по проверенному PID, никогда — по имени `python.exe`.
- Формат карточек CRM не меняется без согласования с CRM.
- Перед заменой файлов на работающей машине — копия того, что заменяется. Лучше всего ставить версию тегом.
