# Doom But Bad Apple

**Doom and Bad Apple. What else?**

![Playing Doom, then zooming in until the monster turns out to be made of Bad Apple frames](docs/demo.gif)

People run Doom on everything. People play Bad Apple!! on everything. Sooner or later someone had to run Doom *on* Bad Apple.

This is [Chocolate Doom](https://www.chocolate-doom.org/) 3.1.1, except it has no pixels anymore. It has up to **307,200 tiny Bad Apple frames**, picked again for every picture, in real time. It is fully playable. You can absolutely die in it.

![Doom, made of Bad Apple](docs/game.png)

"That's just Doom in black and white." Sure. Press `Z`.

![The same scene, zoomed in](docs/zoom.png)

There she is. All of them.

## Controls

Everything Doom already had, plus:

| Key | What it does |
|---|---|
| `X` | Switch tile resolution: 160×100, 320×200, 480×360, 640×480 |
| `Z` | Freeze the game and zoom in. `Z` or `Esc` takes you back to being shot at |
| Wheel, `+`, `-` | Zoom further, while zoomed |
| Drag, arrow keys | Look around, while zoomed |
| `Alt`+`Enter` | Fullscreen |

- **640×480** if you want to see the demons.
- **160×100** if you want to see the apples.

Zooming is disabled in multiplayer, because your friends will not stand still while you admire a wall.

## Building it

### Ingredients

- 64-bit Windows 10 or later, and a graphics card with OpenGL 3.3
- `gcc` and `mingw32-make` from [MinGW-w64](https://www.mingw-w64.org/)
- The x64 [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
- Python 3, with `pip install opencv-python pillow numpy`
- One (1) Bad Apple!! video. 480×360 is plenty
- One (1) Doom IWAD. If you don't own Doom, [Freedoom](https://freedoom.github.io/) Phase 1 is free and works

The video and the IWAD are not in this repository. They are not ours to give away, and lawyers are harder than Nightmare.

### 1. Slice the apple

Put the video in this folder as `Bad_Apple.mp4`, then run:

```powershell
python frame.py
python resize.py
python make_bin.py
python make_frames.py
move badapple_*.bin chocolate-doom-chocolate-doom-3.1.1\src\
```

`make_frames.py` packs the full-size frames used for zooming. You can skip it, and the game still works, but up close you will be admiring 32×32 blobs.

### 2. Bake

```powershell
mingw32-make -j8
```

Copy your IWAD to `dist\doom.wad`, then:

```powershell
mingw32-make run
```

That opens a window. To go straight to fullscreen:

```powershell
cd dist
.\chocolate-doom.exe -iwad doom.wad -fullscreen
```

## How it works

1. Doom draws itself at 640×400, twice its original resolution, blissfully unaware of what is about to happen.
2. The picture is turned into brightness and scaled to the tile grid. Edges are exaggerated so you can still tell a demon from a door.
3. Every tile gets a frame.
   - **At 320×200 and up**, frames are picked by brightness. Each brightness level has a shortlist of 128 frames that look least noisy when shrunk, scattered in blue noise order so they don't clump. Edges get a stricter shortlist of 64 or 16.
   - **At 160×100**, each tile is compared as 2×2 blocks, so silhouettes follow the shapes in the game.
4. A shader draws all the tiles in one go. When you zoom in, the visible ones are swapped for full-size frames.

Most of the crime takes place in [`i_mosaic.c`](chocolate-doom-chocolate-doom-3.1.1/src/i_mosaic.c).

## FAQ

**Why?**
Doom and Bad Apple. What else?

**Does it play the song?**
No. You are already humming it.

**Can it run Doom?**
It *is* Doom. This may be the only project where the answer is that easy.

**Is there color?**
There is black. There is also white.

**What about Heretic, Hexen and Strife?**
Their source is still in the folder, but only Doom gets built. They have been spared.

## License

The code is under the GNU GPL, version 2 or later, same as Chocolate Doom. See [COPYING.md](COPYING.md). Modified source files say so in their headers. The bundled libraries keep their own licenses, listed in [third_party/README.md](third_party/README.md).

That covers the code only. Doom, and the Bad Apple!! video and music, belong to their respective owners. This project is not affiliated with or endorsed by any of them. They probably have questions.
