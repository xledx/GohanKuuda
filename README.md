# GohanKuuda (research, unfinished)

[日本語](README.ja.md)

**GohanKuuda is a resident menu bar app for experiments and research on CUDA with the GPU of an Intel iMac. It is still incomplete, and its pseudo VRAM is unfinished too.**

It runs computations written in the style of CUDA on a Mac's GPU (Metal) or CPU.
**This is not NVIDIA CUDA. It is not affiliated with, approved by or endorsed by NVIDIA.**

> **For research only. Every part of it is unfinished.**
> It is made to study and try out ideas; it is not a finished product.
> Results can be wrong, programs can fail or stop, and anything may change later.
> Do not rely on it for business, medical, safety or financial purposes. There is no warranty.

## Download

**[Download GohanKuuda 6.28 (app, zip, 7.5 MB)](https://github.com/xledx/GohanKuuda/releases/tag/v6.28)**: get `GohanKuuda-6.28.zip` under "Assets".

1. Unpack the file and double-click `GohanKuuda.app`. `README.txt` next to it has the full instructions.
2. The first time, macOS stops the app, because it is not notarized by Apple. Open it only if you trust this page:
   - macOS 15 or later: click "Done", then open System Settings > Privacy & Security and click "Open Anyway".
   - macOS 14 or earlier: right-click the app, choose "Open", and click "Open" again.
3. The app offers to install itself in the Applications folder. Then a window opens and a built-in computation (moving stars) starts.

The four built-in computations are ready to use. To run your own `.cu` files, you also need Apple's developer tools.
You can also [build the app yourself](#build) from the source on this page.

## What it does

- Converts `.cu` files for Metal and runs them.
- Runs the built-in computations and your own files with a button, from a window or from the menu bar.
- Shows in a small window whether a CUDA program is computing now, and checks a million answers when you ask for it.
- Time and memory limits set in the menu also apply to a job that is already running (stopping was tested mainly on the CPU).
- Checks once whether the GPU computes correctly, and switches to the CPU if it does not.
- **Pseudo VRAM (experimental, unfinished):** keeps what does not fit in GPU memory on a disk you choose. It is slower than real VRAM.

## Example pictures

![A Julia set, a reaction-diffusion pattern, and two passing galaxies](docs/test_images.png)

From left: a Julia set, a reaction-diffusion pattern, and two passing galaxies (320,000 stars).
All were computed from [examples/gallery.cu](examples/gallery.cu) on the built-in GPU (Intel Iris Pro 6200) of a 21.5-inch 2015 iMac. There is also a [15-second video](docs/test_video.mp4).
For the video, all 450 frames (3.7 GB) were kept in pseudo VRAM; this GPU has at most 1.5 GB of VRAM.
The video plays at normal playback speed, not at the speed of the computation. Computing the 450 frames took 9.6 seconds; with reading them back and encoding the video, it took 20.7 seconds.

### Demo videos

Click a picture to watch the video on YouTube.

**[Test No. 1: threads of light and an aurora (20 seconds)](https://www.youtube.com/watch?v=PjLACGl9nys)**

[![Threads of light: glowing curves in purple, blue and orange on a dark background](docs/demo_no1.jpg)](https://www.youtube.com/watch?v=PjLACGl9nys)

The music is a part of J.S. Bach's Prelude in C major, BWV 846; it is not a recording, but was computed from the score.

**[Test No. 2: a film in the style of old-school megademos (40 seconds)](https://www.youtube.com/watch?v=Pk28UInG_nE)**

[![Metaballs reflecting a red and white checkered floor, with a scrolling message below](docs/demo_no2.jpg)](https://www.youtube.com/watch?v=Pk28UInG_nE)

Copper bars, plasma, a rotozoomer, a tunnel and metaballs. Drawn at 480x270 and enlarged 4 times.

**[Test No. 3: polygons and acid house (92 seconds; flashing lights)](https://www.youtube.com/watch?v=E1iLCwgvUX0)**

[![A smiling rice bowl made of polygons, surrounded by shiny knots and colored blocks](docs/demo_no3.jpg)](https://www.youtube.com/watch?v=E1iLCwgvUX0)

Polygons, shaders, shadows, reflections, motion blur and 200,000 particles.

**[Test No. 4: FACTORY, a real-time megademo (2 minutes 53 seconds; flashing lights)](https://www.youtube.com/watch?v=rffAoymESNg)**

[![An old factory in sepia: two workers raising hammers at an anvil, a faint clock face, and machine code scrolling on the left](docs/demo_no4.jpg)](https://www.youtube.com/watch?v=rffAoymESNg)

Hammers, presses, gears and workers all follow the same musical score. The text on the left is the program's own machine code.

The pictures and the music of all four videos were computed by programs written in the style of CUDA, on the CPU of the same 2015 iMac (Intel Core i7-5775R). The GPU and pseudo VRAM were not used.
The programs for these videos are not included in this repository. The videos are not recordings of real-time playback. The No. 4 program also runs in real time in its own window, where it lowers the level of detail when the load is high; its video was exported from the same program at a fixed level of detail.

## Requirements

| Item | Details |
|---|---|
| OS | macOS 10.13 or later. The GPU is used on macOS 10.14 or later |
| Tools | Not needed for the built-in computations. To convert your own `.cu` files: Apple's Command Line Tools or Xcode (`xcode-select --install`) |
| GPU | A GPU with Metal. If there are several, you can choose one. Computations the GPU cannot run are done on the CPU |
| Memory | How much can be used depends on what is free on the machine |
| Disk | For pseudo VRAM: its size plus some room. External disks can be chosen; on macOS 10.14 or earlier, only external disks |

**Machines tested**

| Machine | GPU | State |
|---|---|---|
| iMac (21.5-inch, 2015, Intel Core i7, macOS 15.8.2 (24H225) on OCLP) | Intel Iris Pro 6200 | tested |
| MacBook (Intel, macOS 14.8.9) | AMD Radeon R9 M370X | tested |
| Macs with macOS 10.13 to 13 | — | **not tested** |
| Apple silicon Macs | — | **not tested** (expected to run through Rosetta) |
| Windows, Linux | — | **not supported** |

OCLP (OpenCore Legacy Patcher) is separate third-party software that runs newer macOS versions on Macs that Apple no longer supports.
It is not included here. Apple does not support this combination, so results may differ on other machines.

## What works and what does not

**Works (some of it only in part)**
- Kernels in `.cu` files, shared memory, barriers, atomics, basic textures
- Random numbers, FFTs, matrix computations, sorting and reductions (independent rewrites of parts of cuRAND, cuFFT, cuBLAS, cuSPARSE, Thrust and CUB)
- `double`: the tested GPUs do not support it, so it is computed with 32-bit integer operations or on the CPU, and is slow
- Launching kernels from kernels and allocating memory in kernels: may run on the CPU

**Does not work**
- NVIDIA GPU machine code, or CUDA programs that are already compiled
- Anything that needs Windows, Linux, Vulkan or Direct3D
- NVIDIA's own components (OptiX, cuDNN, TensorRT and so on)
- Making other apps or games believe there is an NVIDIA GPU
- Using pseudo VRAM as VRAM for other apps (only computations run by GohanKuuda use it)

**Test results (December 2026, the author's development version)**
- Of 169 public NVIDIA samples, 145 passed on the CPU. The other 24 do not pass.
- On the GPU, 128 samples and 604 small tests passed. Samples that might hang the GPU were not run there.
- The development version has special components for a few matrix samples. They are not in this repository, so results may differ.
- A pass means the results of that test were correct. It does not guarantee that other programs work.

## Build

Needed only if you want to build the app yourself. It takes Apple's Command Line Tools or Xcode and a few minutes.

```bash
bash build.sh
```

This makes `dist/GohanKuuda.app` and `dist/GohanKuuda-6.28.zip`, the same kind of file as the download.

```bash
open dist/GohanKuuda.app
```

One file, without the app:
```bash
dist/engine/build/s2cc examples/small.cu -o small && ./small
```

| Folder | Content |
|---|---|
| [app](app) | The menu bar app, the resident service, the built-in computations and the documents shown in the app |
| [engine](engine) | The converter, the runtime and the headers |
| [examples](examples) | Example programs for Terminal |
| [tests](tests) | A test of the menu. How to run it is written at the top of the file |
| [tools](tools) | A small tool that `build.sh` uses |

Comments in the source contain the author's work notes, such as the numbers `w14` or `v25` and the names of the test machines. Some are in Japanese.

The example programs:

| File | Content |
|---|---|
| [examples/small.cu](examples/small.cu) | A short check of one kernel |
| [examples/gallery.cu](examples/gallery.cu) | The pictures and the video above |
| [examples/pseudo_vram_32g.cu](examples/pseudo_vram_32g.cu) | A check of 32 GiB of pseudo VRAM. It needs a disk with enough free space; how to run it is written at the top of the file |

## Use from the menu bar

When the app is open, a GohanKuuda item is in the menu bar.

1. Choose "Run with a button…" for the built-in computations. "Add a .cu file…" in that window gives your own file a button.
2. You can also choose "Run a file on the GPU…" or "Run a file on the CPU…" and select a `.cu` file, for example `examples/small.cu`. The file is copied; the original does not change.
3. When it has finished, "Open the last result" shows the result. All results are kept in `~/Library/Application Support/GohanKuuda/app/outbox`.
4. "Stop the running job" stops a computation.
5. "Uninstall GohanKuuda…" puts the app and its parts in the Trash.

The menu is in Japanese on a Mac set to Japanese and in English otherwise. The language can be changed in "Settings".

## Please note
- Check important results in another way as well.
- Not all of CUDA works. When something cannot run, the reason is shown.
- No NVIDIA software or samples are included.
- A `.cu` file is a program. Do not run one that you do not know or trust.
- A computation that never ends can freeze the Mac's screen when it runs on the GPU.

## Specification
Details of the converter, the available functions, pseudo VRAM and the resident service are in [SPECIFICATION.md](SPECIFICATION.md) ([Japanese](SPECIFICATION.ja.md)).

## Support this work

GohanKuuda is independent research and art by one person, xledx.
If you enjoy it, you can support the work through PayPal.
Support goes toward the cost of continuing the experiments, such as equipment and electricity.

**[Support with PayPal](https://paypal.me/mototaro777)**

Any amount is welcome. Everything here stays free to use, whether or not you support it.
Support does not buy goods, personal help or a promise that the project will be finished.
Watching, sharing your thoughts and reporting problems help a great deal too.

## License
Apache License 2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The papers this work builds on are in [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

CUDA and NVIDIA are trademarks of NVIDIA Corporation.

xledx
