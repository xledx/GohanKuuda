# GohanKuuda (research, unfinished)

[日本語](README.ja.md)

**GohanKuuda is a resident menu bar app for experiments and research on CUDA with the GPU of an Intel iMac. It is still incomplete, and its pseudo VRAM is unfinished too.**

It runs computations written in the style of CUDA on a Mac's GPU (Metal) or CPU.
**This is not NVIDIA CUDA. It is not affiliated with, approved by or endorsed by NVIDIA.**

> **For research only. Every part of it is unfinished.**
> It is made to study and try out ideas; it is not a finished product.
> Results can be wrong, programs can fail or stop, and anything may change later.
> Do not rely on it for business, medical, safety or financial purposes. There is no warranty.

- Rewrites `.cu` files for Metal and runs them.
- Runs files from the menu bar.
- Time and memory limits set in the menu also stop a job that is already running (tested on the CPU only).
- **Pseudo VRAM (experimental, unfinished):** keeps what does not fit in GPU memory on a disk you choose. It is slower than real VRAM.

## Example pictures

![A Julia set, a reaction-diffusion pattern, and two passing galaxies](docs/test_images.png)

From left: a Julia set, a reaction-diffusion pattern, and two passing galaxies (320,000 stars).
All were computed from [examples/gallery.cu](examples/gallery.cu) on the built-in GPU (Intel Iris Pro 6200) of a 21.5-inch 2015 iMac. There is also a [15-second video](docs/test_video.mp4).
For the video, all 450 frames (3.7 GB) were kept in pseudo VRAM; this GPU has at most 1.5 GB of VRAM.
The video shows playback speed. Computing the 450 frames took 9.6 seconds, 20.7 seconds with reading them back and encoding.

## Requirements

| Item | Details |
|---|---|
| OS | macOS 14 or later (menu bar app). The compute part is built for macOS 10.15 or later, but old versions are not fully checked |
| Tools | Apple's Command Line Tools or Xcode (`xcode-select --install`), also needed when running a computation |
| GPU | A GPU with Metal. If there are several, you can choose. What the GPU cannot run goes to the CPU |
| Memory | How much can be used depends on what is free on the machine |
| Disk | For pseudo VRAM: its size plus some room. External disks can be chosen |

**Machines actually tried**

| Machine | GPU | State |
|---|---|---|
| iMac (21.5-inch, 2015, Intel Core i7, macOS 15.8.2 (24H225) on OCLP) | Intel Iris Pro 6200 | tried |
| MacBook (Intel) | AMD Radeon R9 M370X | tried |
| Apple silicon Macs | — | **not tried** |
| Windows, Linux | — | **not supported** |

OCLP (OpenCore Legacy Patcher) is separate software by other people that runs newer macOS versions on Macs Apple no longer supports.
It is not included here. Apple does not support this combination, so results may differ on other machines.

## What works and what does not

**Works (some of it only in part)**
- Kernels in `.cu` files, shared memory, barriers, atomics, basic textures
- Random numbers, FFTs, matrix computations, sorting and reductions (independent rewrites of parts of cuRAND, cuFFT, cuBLAS, cuSPARSE, Thrust and CUB)
- `double`: the GPUs tried have none, so it is computed from smaller parts or on the CPU, and is slow
- Launching kernels from kernels and allocating memory in kernels: may run on the CPU

**Does not work**
- NVIDIA GPU machine code, or CUDA programs that are already compiled
- Anything that needs Windows, Linux, Vulkan or Direct3D
- NVIDIA's own components (OptiX, cuDNN, TensorRT and so on)
- Making other apps or games see an NVIDIA GPU
- Using pseudo VRAM as VRAM for other apps (only computations run by GohanKuuda use it)

**Test results (December 2026, the author's development version)**
- Of 169 public NVIDIA samples, 145 passed on the CPU. The other 24 do not pass.
- On the GPU, 128 samples and 604 small tests passed. Samples that might hang the GPU were not run there.
- The development version has special parts for a few matrix samples. They are not in this repository, so results may differ.
- A pass means the answers of that test were right. It does not guarantee that other programs work.

## Build
```bash
bash build.sh
```

```bash
open dist/GohanKuuda.app
```

One file, without the menu bar:
```bash
dist/engine/build/s2cc examples/small.cu -o small && ./small
```

## Please note
- Check important results in another way as well.
- Not all of CUDA works. When something cannot run, the reason is shown.
- No NVIDIA software or samples are included.
- A computation that never ends can freeze the Mac's screen when it runs on the GPU.

## Specification
See [SPECIFICATION.md](SPECIFICATION.md) ([Japanese](SPECIFICATION.ja.md)).

## License
Apache License 2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The papers this work builds on are in [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

CUDA and NVIDIA are trademarks of NVIDIA Corporation.

xledx
