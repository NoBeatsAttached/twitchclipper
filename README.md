# twitchclipper

Give it a VOD link from Twitch, Kick or YouTube. Get vertical clips back. Runs free on GitHub Actions, so you don't need to install anything.

## What it does

1. Downloads the VOD's **audio** and **chat log**. It skips the full video, which makes this step fast even on a 10-hour stream.
2. Scores every second of the stream on chat speed, unique chatters, hype words (LUL, W, 🔥, "clip it"…), loudness, and bass drops.
3. Picks the best moments, spaced at least 75 seconds apart.
4. Transcribes around each moment with Whisper and moves the cut points so clips don't start or end mid-sentence.
5. Downloads **only those sections** in 1080p and renders 1080×1920 vertical clips with burned-in captions.

## Use it

1. Fork this repo, or click **Use this template**. Keep it **public**, because Actions minutes are free on public repos.
2. Go to the **Actions** tab → **Clip a VOD** → **Run workflow**.
3. Paste the VOD link, pick a layout, and hit **Run**.
4. Come back when it finishes (roughly 20–60 min for a 3-hour VOD). The run page shows a table of every clip with timestamps and the reason it was picked. The clips are under **Artifacts** at the bottom; tap to download the zip.

Works from the GitHub mobile site too.

### Options

| Field | What it does |
|---|---|
| **clips** | How many clips to make (default 10) |
| **length** | Target clip length in seconds. Real length flexes ±40% to land on sentence ends |
| **layout** | `grex` = the auto-editor: detects which scene is live (Ableton, full cam, framed cam), stacks cam over Ableton, zooms Ableton on whatever's changing, adds a live chat panel when chat pops off, and cuts between shots. `auto` = the same editor for any cam stream. `blur` / `center` = simple single-shot layouts. |
| **captions** | Burned-in word-by-word captions |
| **ranges** | Skip the auto-pick and render your own timestamps: `1:02:30-1:03:10, 2:15:00-2:15:45` |
| **window** | Only search part of the VOD: `0:30:00-3:00:00` |

### Your own layout

Take a screenshot of your stream. Measure your face cam and your main content as `[x, y, width, height]` in fractions of the frame (box left edge ÷ screenshot width, and so on). Add them to `presets.json`, then add the name to the `layout` options in `.github/workflows/clip.yml`.

## Kick, YouTube and other sites

Paste the VOD link the same way. Everything works except chat: chat history can only be downloaded from Twitch, so on other sites the moments are picked from the audio (loudness, drops, what's said). The **Other streamer** layout works for any cam stream; **G-REX** is measured off G-REX's OBS scenes.

## Limits

- A single run can last up to 6 hours, which covers VODs up to about 12 hours. For longer streams, run it twice with different **window** values.
- The VOD has to still be up on Twitch. Subscriber-only VODs won't download.
- If the chat download fails, it scores on audio alone.

## Subscriber-only VODs

Add your Twitch OAuth token as a repo secret named `TWITCH_OAUTH` (Settings → Secrets and variables → Actions). That lets TwitchDownloaderCLI grab VODs only subs can watch.
