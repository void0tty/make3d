# make3d

One picture in, a textured 3D object out. It takes shape live in a Blender window, and everything runs on your own Mac: no account, no cloud, no cost per model.

![An AI-made cup in three steps: rough shape, smooth shape, painted model](docs/steps.jpg)

*Made by AI from one picture. Rendered in Blender; stray paint specks were removed and the red was brightened by hand afterwards.*

## What you need

- A Mac with Apple silicon. Built and tested on an M5 Pro with 24 GB of memory; smaller machines are untested.
- [Blender](https://www.blender.org/download/) in Applications (tested with 5.3)
- [uv](https://docs.astral.sh/uv/): `brew install uv`
- About 30 GB of free disk space

## Setup

```sh
git clone https://github.com/void0tty/make3d.git
cd make3d
./setup.sh
```

This fetches the two engines, their Python packages and the AI models (about 26 GB). If it stops, run it again and it continues. DINOv3 needs a free Hugging Face account and Meta's approval; the script tells you what to do. Without it, make3d still works but skips the fine detail step.

After setup, making a model needs no internet.

## Use

```sh
./make3d picture.jpg
```

With no picture it opens a file picker. Results go to `~/make3d`: a `.blend` file and `model.glb`.

| Option | What it does |
|---|---|
| (none) | fine detail and colour, about 22 to 30 minutes |
| `--fast` | less detail, about 12 minutes |
| `--ultra` | the finest detail, much slower; not tested yet |
| `--no-detail` | skip the fine detail step |
| `--no-color` | shape only |
| `--no-photo` | for people: keep the painted face, not the one in the photo |
| `--best N` | make N versions, keep the one closest to the picture |
| `--seed N` | another guess at the sides the picture does not show |

A clear picture of one whole object, a little from the side, works best.

## How it works

| Step | Tool | Job |
|---|---|---|
| 1 | Apple Vision | cuts the object out of the picture |
| 2 | Hunyuan3D 2.1 | makes the 3D shape |
| 3 | DINOv3 | reads the picture for the detail step |
| 4 | Direct3D-V3 | carves the fine surface |
| 5 | Hunyuan3D 2.1 | paints the colour and material |
| 6 | Real-ESRGAN | sharpens the colours |
| 7 | Blender | presses the detail into the model and shows it live |

MLX runs the AI models on the Mac's GPU.

## Limits

- The hidden sides are a guess.
- Fine patterns are often painted on, not carved.
- Contents can go missing: the cup above was full of coffee in the picture.
- Faces of people are only roughly right.

## Licences

The code here is MIT, except `refine.py`, which is Apache 2.0 (see `NOTICE`). The engines and models are not in this repository. `setup.sh` downloads them from their makers, and their own terms apply:

- **Hunyuan3D 2.1**: Tencent Hunyuan 3D 2.1 Community License. It does **not** cover the European Union, the United Kingdom or South Korea, and it asks you to say that public results are machine-made.
- **Direct3D-V3**: MIT
- **DINOv3**: Meta's DINOv3 License

The MLX versions of both engines are by [dgrauet](https://github.com/dgrauet).
