# Ollie

Headphones on. Still connected.

Ollie is a Linux command-line prototype that recognizes short sounds you teach it.
Record a chime three times, then listen for similar sounds through your default microphone.
Alerts appear in the terminal and, with a running notification daemon, on your desktop.

## Arch Linux setup

From the repository root, with Python 3.11 or newer installed, run

```bash
sudo pacman -S --needed portaudio libnotify
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ollie --version
```

## Try a doorbell

```bash
ollie learn doorbell
ollie list
ollie listen
```

Trigger the bell once immediately after each “Now!” prompt. Each clip lasts two seconds.
Learning the same name again replaces the previous profile after three accepted examples.
Try the sound again while listening. Press Ctrl+C to stop. On Hyprland, run a notification
daemon such as Mako for pop-ups. Check it separately with `notify-send Ollie "Test"`.

If you get too many alerts, try `ollie listen --threshold 0.92`. Lower the default
of 0.85 for more sensitivity. A score is a similarity measure, not a probability.
Ollie can miss sounds or produce false positives. Use it only for convenience.

## Pretrained sound classification

Install the optional CPU runtime in your active virtual environment, then download
the model and class labels once (about 16 MB).

```bash
python -m pip install -e '.[dev,ai]'
ollie model install
ollie model status
ollie model verify
ollie classify clip.wav --top 5
```

Use a mono 16 kHz, 16-bit PCM WAV of up to 30 seconds. The results rank the mean
score across frames for each of 521 classes. Brief sounds may be diluted.
Only file classification uses YAMNet. Live listening still uses your learned profiles.

Ollie downloads the [Audio Magic ONNX export](https://huggingface.co/audiomagic/yamnet-onnx/tree/f25b741c2f0bdc6d7e6db24b5fddda23347dbafd)
of [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
(Apache 2.0). The export includes the waveform frontend. Ollie checks SHA-256
before installing and loading each asset. Files live under
`$XDG_DATA_HOME/ollie/models/yamnet` (default `~/.local/share/ollie/models/yamnet`).
Run `ollie model install` again to repair missing or damaged files.
`ollie model status` reports file integrity. `ollie model verify` also runs a local
silence test. `ollie model remove` deletes this version's model and labels only.

## How live listening works

- Capture mono audio at 16 kHz using sounddevice and PortAudio.
- Measure frequency patterns in four intervals after a sound begins.
- Compare a two-second rolling window with three examples every 200 ms.
- Alert when at least two examples match. Repeat alerts for that sound wait six seconds.

The microphone opens only during recording and listening. Ollie keeps raw audio in memory
and writes only feature arrays under `$XDG_DATA_HOME/ollie/profiles` (default
`~/.local/share/ollie/profiles`). Remove a profile's .npy file while stopped to forget it.
After installation, classification and listening work offline.

## Development

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

Run `OLLIE_TEST_YAMNET=1 python -m pytest -q` after installing the model to include
the offline inference test. Default tests never download a model.

Tests use synthesized audio and simulated microphone input. For a hardware check,
record a real chime, listen for a repeat, then check for unwanted alerts during normal use.

Licensed under Apache 2.0.
