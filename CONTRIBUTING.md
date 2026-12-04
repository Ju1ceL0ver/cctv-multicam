# Как вести работу

## Где код

- Основной сервер — Gitea на машине магазина: `http://100.98.109.32:3000/owner/cctv-multicam` (через Tailscale).
- GitHub (`Ju1ceL0ver/cctv-multicam`, открытый) — для других машин: оттуда клонируют код, там собирается Docker-образ и
  лежит пакет моделей. Туда отправляются `main` и теги выпусков.

```bash
git clone http://100.98.109.32:3000/owner/cctv-multicam.git
git remote add github https://github.com/Ju1ceL0ver/cctv-multicam.git
```

## Ветки

```
feature/xyz ──PR──▶ dev ──PR (выпуск)──▶ main ──тег vX.Y.Z──▶ Docker-образ + выпуск с пакетом моделей
research: опыты и обучение; готовое переносится в dev отдельной feature-веткой, не слиянием всей research
```

1. Новая задача — ветка от `dev`: `git switch dev && git pull && git switch -c feature/коротко-о-чём`.
2. Коммиты небольшие, в сообщении — что изменилось и зачем. Тесты: `python -m pytest -q tests retail_analytics/tests`.
3. Готово — pull request в `dev`.
4. В `main` напрямую не пишут: ветка защищена, только pull request из `dev` при выпуске.

Срочная правка того, что уже работает в магазине: ветка `fix/…` от `main`, pull request в `main` (выпуск X.Y.Z+1), затем
`main` вливается обратно в `dev`.

В `main` и `dev` попадает только то, что работает в магазине, и документация к нему. Опыты, обучение и разметка живут в
`research`. Меняется качество — новая цифра на эталоне владельца в `docs/HOW_IT_WORKS.md`, раздел 8.

## Выпуск версии

Номер — `MAJOR.MINOR.PATCH`:

- PATCH — исправления;
- MINOR — новое без поломки старого;
- MAJOR — нужно перенастраивать (файл настроек, тома Docker, формат данных).

1. В `dev` поднять номер в трёх местах:
   - файл `VERSION`;
   - образ в `compose.yaml` (`…cctv-multicam:X.Y.Z`);
   - новый раздел в `CHANGELOG.md` (`## [X.Y.Z] — ГГГГ-ММ-ДД`). Если поменялись модели — так и написать: «новый пакет моделей».
2. Pull request `dev` → `main`, тесты зелёные, слить.
3. Тег:
   ```bash
   git switch main && git pull
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   git push github main vX.Y.Z      # GitHub Actions соберёт образ ghcr.io/ju1cel0ver/cctv-multicam:X.Y.Z
   ```
4. Выпуск на GitHub создаётся сам (текст из `CHANGELOG.md`). Пакет моделей (`python tools/models_pack.py`) — приложить к нему:
   `gh release upload vX.Y.Z cctv-models-X.Y.Z.zip` (предел GitHub — 2 ГиБ на файл), и тот же файл — к выпуску в Gitea.
   Первый выпуск: открыть образ на ghcr.io (Packages → cctv-multicam → Change visibility → Public), иначе другие машины
   не скачают его без входа.
5. На машине магазина: `git fetch --tags && git checkout vX.Y.Z` и перезапуск смотрителя (`docs/OPERATIONS.md`).

## Что не кладём в git

Видео, кадры, веса, `.npz/.npy/.pkl`, записи, `config/cctv.env` (пароли), ключи, логи. Всё это — в `multicam/data`,
в томах Docker и в пакете моделей.
