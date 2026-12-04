# Sending events to the Refloor CRM

> **Current system (v1.0+):** cards are sent by `multicam/door_crm.py`; every setting (address, token, point and camera
> codes, on/off, count mode) is in `config/cctv.env` — see `docs/OPERATIONS.md`, section «CRM». Check the setup without
> sending: `python multicam/door_crm.py --check`. This file is kept for the **card format** (fields, files, outbox);
> the parts about `.env`, `configs/default.yaml` and `run_live.py` describe the old counter.

Every time somebody crosses the door line, the pipeline can create a **camera
card** in the CRM: role, time, probability, plus the full frame and the person
crop as images.

Spec: <https://crm.refloor-nsk.ru/pub/docs/cam/>

---

## 1. Put the token in

The CRM keeps the token on the portal in `/local/camera_cards/config.php`.

**Preferred** — `.env` in the repo root (gitignored, so it never lands in a commit):

```
RA_CRM_TOKEN=paste-token-here
```

**Or** directly in `configs/default.yaml`:

```yaml
crm:
  token: "paste-token-here"     # >>> PASTE THE TOKEN HERE <<<
```

The environment always wins over the config file.

## 2. Set your codes

```yaml
crm:
  tt: NSK-01                 # trade point code, as the CRM knows it
  camera_code: cam-1         # camera code, as the CRM knows it
```

These are the CRM's own identifiers and have nothing to do with `camera.name`
(which is how *this* pipeline names the RTSP stream). Ask whoever runs the CRM
what the door camera's code is — a wrong `camera` value produces cards that
silently land against the wrong camera.

## 3. Test mode — collect everything, send nothing

```bash
python scripts/run_live.py --test-mode
```

```
========================================================================
  TEST MODE - nothing will be sent to the CRM
  collecting into : ...\runs\live\crm_outbox
  browse it at    : ...\runs\live\crm_outbox\index.html
  video recording : off  (off, so nothing bulky is written)
  keeping         : 14 days / 5000 cards / 2048 MB
========================================================================
```

Everything the CRM *would* have received is written to `crm_outbox/`:

```
crm_outbox/
├── cards.jsonl                                   ledger, one line per card
├── index.html                                    open this in a browser
└── 20260827/
    ├── 214125_940_detect_guest_idca83fe92.json          the exact form fields
    ├── 214125_940_detect_guest_idca83fe92_photo.jpg
    └── 214125_940_detect_guest_idca83fe92_crop.jpg
```

The `.json` is literally what would have gone into the multipart body:

```json
{
 "status": "dry_run",
 "fields": {"tt": "NSK-01", "camera": "cam-1", "role": "guest",
            "time": "2026-08-27 21:41:25", "probability": "0.9856", "event": "detect"},
 "files": {"photo": "..._photo.jpg", "crop": "..._crop.jpg"}
}
```

Open `crm_outbox/index.html` to page through the cards with their images, roles,
times and probabilities. Or from the terminal:

```bash
python scripts/show_outbox.py --list
```

**Live mode does the same thing plus sends.** `--crm` writes every card to the
outbox as well, with `status` recording what happened: `sent`, `failed`,
`spooled` — and a card that spooled during an outage has its status corrected to
`sent` once it lands.

### Disk

Test mode is designed not to fill the disk:

| what | size | kept? |
|---|---|---|
| session recordings | ~3 GB per recorded hour | **off in test mode** |
| card photo + crop | ~370 KB per card | yes — it is what we send |
| card JSON | ~800 B per card | yes |
| raw frames | — | never written |

The JPEGs in `crm_outbox/` are **hard links** to the ones in `snapshots/`, so
holding both costs one copy of the bytes. Verified on NTFS: the files report
`nlink=2`, and the outbox summary says how many were linked versus copied.

Retention runs on every write, oldest day first, and enforces all three limits:

```yaml
crm:
  outbox:
    max_days: 14
    max_cards: 5000
    max_megabytes: 2048     # 0 disables any individual limit
```

At ~370 KB per card, 2 GB is roughly 5000 cards. Today's cards are never pruned,
even if today alone exceeds a limit. To see where the disk actually went:

```bash
python scripts/show_outbox.py
```

```
cards    : 142
on disk  : 51.4 MB
status   : sent=139  spooled=3
  snapshots      51.2 MB   ...
uns\live\snapshots
  outbox         51.4 MB   ...
uns\live\crm_outbox      <- hard-linked, not doubled
  crm spool       1.2 KB   ...
uns\live\crm_spool
```

To keep the record but drop the images entirely:

```yaml
crm:
  outbox: {save_photo: false, save_crop: false}
```

## 4. Inspect a single payload without running anything

```bash
python scripts/test_crm.py --dry-run
```

Prints the endpoint, whether the token is set, and the exact multipart payload
that would be posted:

```
endpoint : https://crm.refloor-nsk.ru/pub/api/camera-cards/add/
token    : set (a1b2...9z8y)   [RA_CRM_TOKEN or crm.token]
tt       : NSK-01
camera   : cam-1
filters  : entry=True exit=True skip_unmatched_exits=True roles=[...]

1 event(s) to consider:
  SEND  tt=NSK-01  camera=cam-1  role=guest  time=2026-08-27 21:24:04
        probability=0.9809  event=detect
          photo ok      ...\snapshots\20260827\212404_580_entry_id2_customer_full.jpg
          crop  ok      ...\snapshots\20260827\212404_580_entry_id2_customer_crop.jpg
```

## 5. Try it against a local mock, not production

`scripts/mock_crm.py` implements the same contract — same Bearer auth, same
multipart fields, same `{"ok": ...}` envelope, same 400/401/405 errors — and
shows every card it receives in a browser.

```bash
# terminal 1
python scripts/mock_crm.py --port 8770 --token secret123

# terminal 2 -- one test card
python scripts/test_crm.py --url http://127.0.0.1:8770 --token secret123 --send

# terminal 2 -- the whole pipeline on a recording
python scripts/run_live.py --source recording.avi --snapshots both ^
    --crm-url http://127.0.0.1:8770 --crm-tt NSK-01 --crm-camera cam-door
```

Open <http://127.0.0.1:8770> to see the cards as they arrive — image, role,
event, time, probability — refreshing every 5 seconds. This is the fastest way
to check that events fire where you expect before pointing anything at the real
CRM.

## 6. Send real events from a finished run

```bash
python scripts/test_crm.py --replay runs/live --limit 5
```

Reads real crossings out of `runs/live/entrance_events.jsonl` and sends them with
their real snapshots — so the CRM receives cards identical to production ones,
without waiting for someone to walk through the door.

## 7. Go live

```bash
python scripts/run_live.py --crm
```

or set `crm.enabled: true` in the config and just run `python scripts/run_live.py`.

Every card is logged as it goes:

```
entry: global=2 track=1 role=customer p_staff=0.02
CRM ok id=2 role=guest event=detect time=2026-08-27 21:24:04 photo=https://.../full.jpg
```

---

## What gets sent

| API field | comes from | notes |
|---|---|---|
| `tt` | `crm.tt` | fixed per shop |
| `camera` | `crm.camera_code` | fixed per camera |
| `role` | the staff/customer classifier | `staff` → `employee`, everything else → `guest` |
| `time` | the moment of the crossing | `Y-m-d H:i:s` local |
| `probability` | role confidence | see below |
| `event` | the crossing direction | `entry` → `detect`, `exit` → `left` |
| `photo` | annotated full frame | the crossing person is highlighted |
| `crop` | tight crop of that person | from the untouched frame |

**`probability` is confidence in the role that was sent**, not the raw staff
probability. A guest sent with `staff_probability = 0.05` gets `0.95`, because
we are 95% sure they are a guest. Sending 0.05 there would read as "we are 5%
sure of this card", which is the opposite of what is true.

Both mappings are config, so change them if the CRM expects different codes:

```yaml
crm:
  role_map: {staff: employee, customer: guest, passerby: guest, unknown: guest}
  event_map: {entry: detect, exit: left}
```

## What does *not* get sent

**Every confirmed crossing is sent**, including an exit from a track that was
never seen entering. Those carry `unmatched` in the event log for diagnostics,
but they are not filtered out: the tracker loses identity far more often than
the crossing detector fires falsely, so discarding them would drop real exits
and let the in/out count drift upward. See `ARCHITECTURE.md`, "Counting is the
core".

If the CRM side would rather not see them:

```yaml
crm:
  skip_unmatched_exits: true      # default: false
```

You can also narrow what is sent:

```yaml
crm:
  send_entry: true
  send_exit: false                    # entries only
  send_roles: [customer]              # ignore staff movements
```

## When the CRM is unreachable

Cards are **never dropped**. A failed POST is written to
`runs/live/crm_spool/<date>.jsonl` and retried every 60 seconds, and again the
next time the pipeline starts. The spool stores the field values and the *paths*
of the two images, not the image bytes, so a long outage costs kilobytes rather
than gigabytes.

```
CRM sink: sent=142 failed=3 spooled=3 skipped=11
```

An empty `crm_spool/` means everything has been delivered.

Two caveats worth knowing:

* **`4xx` is never retried.** A rejected field or a bad token will not fix itself,
  and retrying a POST that may already have been applied would duplicate the card.
  The error is logged with the exact payload that was refused.
* **The API has no idempotency key.** If a POST succeeds but its response is lost
  (a timeout at exactly the wrong moment), the retry creates a second card. If
  that matters, dedup on the CRM side by `(tt, camera, time)`.

## Troubleshooting

| symptom | cause |
|---|---|
| `CRM enabled but no token` | `RA_CRM_TOKEN` not set and `crm.token` empty — cards spool, nothing sends |
| `401 Unauthorized` | wrong token, or it was rotated on the portal |
| `400 role must be employee or guest` | `role_map` was edited to a value outside the enum |
| `400 tt is required` | `crm.tt` is empty |
| `snapshot never appeared` | running with `--snapshots off`; cards send without images |
| cards arrive with no images | same, or the JPEG exceeded `max_file_bytes` (10 MB) |
| nothing sends, `skipped=N` in the summary | events are being filtered — check `skip_unmatched_exits`, `send_roles`, `send_entry/exit` |
| `crm_outbox/` is empty after a run | every event was filtered (see above), or `crm.outbox.enabled: false` |
| outbox grows faster than expected | each card is photo + crop ≈ 370 KB; lower `max_megabytes`, or set `save_photo: false` |
| `outbox: cannot hard-link ...; copying instead` | the outbox and `snapshots/` are on different volumes — images now cost two copies |
| disk filling despite test mode | check `recording.mode`; test mode sets it to `off` unless you passed `--record` |
