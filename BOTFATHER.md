# Background Remover — BotFather pack (ready, not set yet)

Prepared 1 Jan 2027 ~07:45 PKT. Nothing registered, nothing deployed, no token.
Use these exact texts when Faisal picks the handle — they match the bot's own
/start and /help wording in `bot.py`, so nothing promised here is missing in the bot.

## Display name (BotFather /newbot)
`Background Remover`

## Description (BotFather /setdescription — max 512 chars)
```
Send a photo and get a transparent PNG back — free, unlimited, no watermark.

Limits: images up to 20 MB in, results up to 50 MB out.
Privacy: your files are deleted from our server right after processing.
```

## About (BotFather /setabouttext — max 120 chars)
```
Free, unlimited background remover — send a photo, get a transparent PNG back.
```

## Commands (BotFather /setcommands)
```
start - Start the bot
menu - Show the menu
help - How it works
cancel - Cancel the current job
```

## Profile picture
`botpic.png` in this folder — 640×640 PNG, navy style matching PDF 247's botpic.
Rebuilt v2 (1 Jan 2027 ~08:28 PKT): NO text — v1's "BG REMOVER" text was
dropped because it turns to mush at 32px and Telegram's circle crop cuts it.
Instead: a white photo icon with a person silhouette, corner peeling to a
checkerboard, centred inside a checkerboard disc with navy/white concentric
rings, so the design survives the circle crop and stays readable at 32px.
Judge views in `judge-views/` (contact sheet + true-size 64/32 + circle crops
on dark/light). Check with the agents before setting it on BotFather,
per Faisal's standing rule that every picture is checked by the agents first.

## Handles checked likely free (1 Jan 2027, t.me fetch only — confirm in BotFather)
- @backgroundremoverfreebot
- @freeremovebgbot
Taken: @backgroundremoverbot, @bgremoverfreebot, @removebackgroundbot, @removebgfreebot.
