# Как вести работу

## Ветки

```
feature/xyz ──PR──▶ dev ──PR (релиз)──▶ main ──тег vX.Y.Z──▶ Docker-образ + GitHub Release
```

1. Новая задача — ветка от `dev`: `git switch dev && git pull && git switch -c feature/коротко-о-чём`.
2. Коммиты маленькие, сообщение — что изменилось и зачем. Тесты — `python -m pytest -q tests`.
3. Готово — pull request в `dev`. Проверки (GitHub Actions) должны быть зелёными.
4. В `main` напрямую не пишут: ветка защищена, только pull request с зелёными проверками.

Срочная правка того, что уже в бою: ветка `fix/…` от `main`, pull request в `main` (выпуск X.Y.Z+1),
затем `main` вливается обратно в `dev`.

## Выпуск версии

Номер — `MAJOR.MINOR.PATCH`: PATCH — исправления, MINOR — новые возможности без поломки старого,
MAJOR — меняется то, что нужно перенастраивать (формат данных, переменные, тома Docker).

1. В `dev`: поднять номер в `VERSION`, дописать раздел в `CHANGELOG.md` (`## [X.Y.Z] — ГГГГ-ММ-ДД`).
2. Pull request `dev` → `main`, проверки зелёные, слить.
3. Тег на `main`:
   ```bash
   git switch main && git pull
   git tag -a vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z
   ```
4. GitHub Actions (`.github/workflows/release.yml`) собирает образ `ghcr.io/ju1cel0ver/cctv-multicam:X.Y.Z`
   (и `:latest`) и пишет GitHub Release из `CHANGELOG.md`.
5. На машине магазина: `git fetch --tags && git checkout vX.Y.Z` (без Docker) или `CCTV_VERSION=X.Y.Z`
   в `.env` и `docker compose pull && docker compose up -d` (Docker).

## Что не кладём в git

Видео, кадры, веса, `.npz/.npy/.pkl`, записи, ключи (`*_key.txt`), `.env`, логи. Всё это — в `multicam/data`
и в томах Docker. Опыты — в своих ветках `exp/…`; в `dev` попадает только то, что пошло в работу.
