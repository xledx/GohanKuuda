# About GohanKuuda

**GohanKuuda is a resident app that runs computations written in the style of CUDA (`.cu` files) on a Mac's GPU or CPU.**
It is made for experiments and research on CUDA with the GPU of an Intel iMac.

**This is not NVIDIA CUDA. It is not affiliated with, approved by or endorsed by NVIDIA.**

> **For research only. Every part of it is unfinished.**
> Results can be wrong, programs can fail or stop, and anything may change later.
> Do not rely on it for business, medical, safety or financial purposes. There is no warranty.

## Try it now

1. Choose "Run with a button…" from GohanKuuda in the menu bar.
2. Press "Run GohanKuuda". 8,192 stars that pull on each other are computed for 30 seconds.
3. Switch between GPU and CPU to compare their speeds.

The four built-in computations also run on a Mac without Apple's developer tools.

| Button | What it does |
|---|---|
| 8,192 stars | Shows a moving picture and the number of computations per second |
| Small computation | Checks about a million answers one by one |
| Draw a picture | Makes one picture of a Julia set |
| Use pseudo VRAM | Allocates 1 GB and checks the values written to it |

## Run your own .cu file

Converting your own program needs Apple's developer tools (Xcode or the Command Line Tools).

- In the "Run with a button…" window, press "Add a .cu file…" to give the file a button.
- You can also use "Run a file on the GPU…" or "Run a file on the CPU…" in the menu.
- "Open the last result" shows the result.

**A `.cu` file is a program. Do not run one that you do not know or trust.**

## How to see what it is doing

Four steps are shown at the top of the window and of the menu.

1. **Receive**: accepts a `.cu` file
2. **Convert**: turns it into a form that runs on this Mac
3. **Compute**: runs it on the GPU or the CPU
4. **Save**: keeps the result in a folder

Green means working (blue when the CPU computes), orange means waiting or stopped by you, and red marks the step that failed.

## How to see that CUDA really runs

While GohanKuuda is there, a small window, "GohanKuuda at work", is shown. It hides while the window with buttons is open.

- The colored parts of the graph are the times when a CUDA program computed (green: GPU, blue: CPU). The line is the GPU use of the whole Mac.
- While it computes, the name of the CUDA function at work is shown.
- Without a `.cu` file nothing is computed, and it says "Ready".
- "Test CUDA with a Million Numbers" runs a CUDA program (`sample_small.cu`) at once. It multiplies about a million numbers by 3, adds the index of each, compares every answer with the one from the CPU, and tells whether all are the same.
- Once closed, it stays closed. Choose "Show the small window" from the menu to see it again.

## Pseudo VRAM

An experimental feature that keeps what does not fit in GPU memory on a disk you choose. It is slower than real VRAM.

- It is off at first. Set the amount with "Amount to keep on disk" in the menu.
- Only computations that allocate 256 MB or more at once use it. The amount in use stays 0 for the others.
- It does not add VRAM for other apps.

## Requirements

| Item | Details |
|---|---|
| OS | macOS 10.13 or later. The GPU is used on macOS 10.14 or later |
| GPU | A GPU with Metal. If it cannot be used, GohanKuuda switches to the CPU by itself |
| Tools | Not needed for the built-in computations. Needed to convert your own `.cu` files |
| Pseudo VRAM | Its size plus some room on the disk. On macOS 10.14 or earlier, an external disk only |

| Machine | State |
|---|---|
| iMac (21.5-inch, 2015, Intel Iris Pro 6200, macOS 15.8.2 on OCLP) | tested (up to v6.27) |
| MacBook (Intel, AMD Radeon R9 M370X, macOS 14.8.9) | tested |
| macOS 10.13 to 13 | **not tested** |
| Apple silicon Macs | **not tested** (expected to run through Rosetta) |

OCLP (OpenCore Legacy Patcher) is separate third-party software that runs newer macOS versions on Macs that Apple no longer supports. It is not included in GohanKuuda.

## What works and what does not

**Works (some of it only in part)**

- Kernels, shared memory, barriers, atomics, basic textures
- Random numbers, FFTs, matrix computations, sorting and reductions
- `double`, which is slow because it is computed with 32-bit integer operations or on the CPU

**Does not work**

- NVIDIA GPU machine code, or CUDA programs that are already compiled
- Anything that needs Windows, Linux, Vulkan or Direct3D
- NVIDIA's own components, such as OptiX, cuDNN and TensorRT
- Making other apps or games believe there is an NVIDIA GPU

The [specification](SPECIFICATION.md) has the details.

## How to quit and remove it

- To quit, choose "Quit GohanKuuda" from its menu.
- To remove it, choose "Uninstall GohanKuuda…" from its menu. If you just put the app in the Trash, it asks whether to clean up the rest.

## Where this comes from, and how to support it

The documents and pictures here are the ones published on GitHub, adapted to this app.
The version on that page can differ from this app.

[Open the GitHub page](https://github.com/xledx/GohanKuuda) (it also says how to support this work)

## License

Apache License 2.0. See [License](TERMS.md) and [Acknowledgments](ACKNOWLEDGMENTS.md).

xledx
