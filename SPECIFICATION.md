# GohanKuuda specification

[日本語](SPECIFICATION.ja.md)

- Covers: GohanKuuda v6.28 (version of 30 December 2026)
- State: **experimental and for research. Every part is unfinished, including pseudo VRAM.** This specification can change without notice.
- Purpose: experiments and research on running CUDA-style computations on the GPU of an Intel iMac.
- GohanKuuda is not NVIDIA CUDA. It is not affiliated with, approved by or endorsed by NVIDIA.

This document describes how the program behaves now. It is not a goal or a plan.
Where the document and the program differ, the document is wrong.

## Contents

1. [Overview](#1-overview)
2. [Converter](#2-converter)
3. [Available functions](#3-available-functions)
4. [Choosing GPU or CPU](#4-choosing-gpu-or-cpu)
5. [Pseudo VRAM](#5-pseudo-vram)
6. [Resident service](#6-resident-service)
7. [Menu](#7-menu)
8. [Environment variables](#8-environment-variables)
9. [Safety rules](#9-safety-rules)
10. [Limits and what is not checked](#10-limits-and-what-is-not-checked)
11. [Thanks to the sources](#11-thanks-to-the-sources)

## 1. Overview

| Part | Role | Name |
|---|---|---|
| Menu and window | Start the service from the menu bar, change settings, show results | `GohanKuuda.app` |
| Resident service | Watches the inbox folder, converts and runs one job at a time | `gohankuuda_resident` |
| Converter | Reads a `.cu` file and makes a program that runs on a Mac | `engine/build/s2cc` |
| Runtime | Memory, kernel launches, synchronization, pseudo VRAM | `engine/cuda/runtime/` |
| Headers | Independent rewrites that stand in for `cuda_runtime.h` and others | `engine/cuda/include/` |
| Built-in computations | Converted programs, which run without developer tools | `programs/` |
| GPU check | Finds out with a small computation whether the GPU computes correctly | `gohankuuda_gpucheck` |
| Memory probe | Asks Metal how much GPU memory there is | `gohankuuda_memprobe` |
| Cleanup helper | Asks whether to clean up the rest after the app was put in the Trash | `gohankuuda_tidy` |

When the app starts, it copies every part except the menu to the folder below and uses them there. The app itself does not change when it is used.
This document calls that folder the parts folder.

```text
~/Library/Application Support/GohanKuuda/app
```

```text
Menu ── settings ──> Service ──> Converter ──> Built program ──> GPU (Metal) or CPU
  ^                     |                           |
  └────── status ───────┘                           └──> Pseudo VRAM (chosen disk)
```

The converter and the programs it builds also work on their own, without the service and the menu.

The `engine` folder also holds the source of the converter, the runtime and the headers. Its comments contain the author's work notes, which are not needed to use the program.

## 2. Converter

### Usage

Usually you run a `.cu` file from the menu or the window. This chapter says how to use the converter itself in Terminal.
After the app has been started once, the converter is `engine/build/s2cc` in the parts folder. It is not installed as a command, so give its path. The examples below need this line first:

```bash
S2CC="$HOME/Library/Application Support/GohanKuuda/app/engine/build/s2cc"
```

```text
"$S2CC" file.cu [more .cu / .cpp / .c] [-o program] [-Idir] [-DNAME] [-O2] [-cpu-only] [-devices=N]
```

Build one file and run it:

```bash
"$S2CC" small.cu -o small
./small
```

Run the same program on the CPU:

```bash
SSD2CUDA_DEVICE=cpu ./small
```

Several files, with a folder for headers and a macro:

```text
"$S2CC" main.cu helper.cpp -Iinclude -DCOUNT=10 -O2 -o program
```

| Option | Meaning |
|---|---|
| `-o program` | Name of the program to build. Without it, the name of the first file without its extension, in the current folder (`small.cu` gives `small`) |
| `-Idir` | Folder to search for included files |
| `-DNAME`, `-DNAME=value` | Macro definition |
| `-O2` and so on | Passed on to the C++ compiler |
| `-cpu-only` | Builds a CPU program without Metal. It runs on the CPU even with `SSD2CUDA_DEVICE=gpu` |
| `-devices=N` | 1 to 8. CPU only: shows N devices to the program. It does not make it faster |
| `-h`, `--help` | Shows the usage |

- Inputs are `.cu`, `.cpp`, `.cc`, `.cxx` and `.c`. Unknown options and other file types are refused.
- Apple's developer tools (Xcode or the Command Line Tools) are required. The programs run on macOS 10.15 or later. When they are converted on a Mac with macOS 10.13 or 10.14, they are made for 10.13 or later.
- clang is required. Other C++ compilers are refused because the results of number conversions differ.
- Short names such as `-DN=10` work. A name that GohanKuuda's own headers use is defined after those headers, so it does not change them. This does not apply to `.c` files, where all names are defined first.
- **Known issue with `#define`:** in a `.cu` file, write `#define N 10` after the `#include` lines. Before them, it breaks the build with some headers (`cufft.h`, `cooperative_groups.h` and `mma.h` were found to fail with `N`).
- The converter finds its headers and runtime from its own place, so do not move `s2cc` out of its folder.
- The input `.cu` file is not changed. Intermediate files stay in `engine/build/s2c/`. While the service runs, it deletes old ones (chapter 6).
- If a program names a `.fatbin`, `.cubin` or `.ptx` file, a stand-in file may be written next to the input. It does not contain NVIDIA machine code.

### How CUDA is expressed in Metal

| CUDA | In Metal |
|---|---|
| `kernel<<<grid, block, shmem>>>(...)` | The launch shape is stored, then a function of the same name is called |
| Template kernels | Made at run time for the types that are used |
| `threadIdx`, `blockIdx` and so on | Thread position values |
| `__shared__`, `__syncthreads()` | Threadgroup memory and barrier |
| `__constant__`, `__device__` variables | Extra buffers |
| Atomics | Metal atomics. Floating-point addition and others use a compare-and-swap loop |
| Warp operations | SIMD-group operations with 32 lanes. Emulated in threadgroup memory on GPUs with another width |
| `double` | Stored as 8 bytes and computed as double precision with 32-bit integers |
| `grid.sync()` | Split into two launches, before and after the sync, for simple kernels only |

Floating point favors correctness over speed by default (Metal fast math is off).

### The device a program sees

| Item | GPU | CPU |
|---|---|---|
| Compute capability | 5.3 | 6.0 |
| Warp size | 32 | 32 |
| Maximum threads per block | As reported by Metal | 1024 |
| Shared memory | As reported by Metal | 48 KiB |
| Device memory | Metal's recommended working set size | Based on main memory |

Programs that include `mma.h` see a compute capability of 8.0.
These values do not stand for the model or the speed of any NVIDIA GPU.

## 3. Available functions

That a name exists does not mean that every use of it gives the same result as CUDA. Functions that are missing stop the build.

| Kind | Range | Runs on |
|---|---|---|
| CUDA Runtime | Memory, copies, streams, events, graphs, textures, surfaces, memory pools and others | — |
| CUDA Driver (`cuda.h`) | In part. Kernels are looked up by name inside the program | — |
| cuBLAS | Single and double axpy, dot, scal, copy, swap, nrm2, asum, amax, amin, gemv, gemm. No complex numbers | Single precision on the GPU when the GPU is selected, except swap, amax and amin. Those and double precision run on the CPU |
| cuFFT | 1D, 2D, 3D and PlanMany. C2C, R2C, C2R, Z2Z, D2Z, Z2D | GPU for single precision when all lengths are powers of two, otherwise CPU |
| cuRAND | Pseudorandom numbers and Sobol sequences (up to 16 dimensions, no scrambled Sobol) | Host calls on the CPU. Random numbers inside kernels also work on the GPU |
| cuSPARSE | Product of a CSR matrix and a vector (SpMV) | GPU for single precision, 32-bit indices, no transpose. Otherwise CPU |
| Thrust | Part of sort, reduce, scan, gather, scatter, transform and others | CPU |
| CUB | BlockReduce in kernels (sum, max, min). Device-wide Transform, Find, SegmentedScan | BlockReduce on the GPU, device-wide ones on the CPU |
| NVRTC, nvJitLink | Building at run time by converting the original source on the spot | Depends on the converted code |
| OpenGL interop | Buffers only, by copying. No image textures | — |
| Matrix operations (`mma.h`), CUDA Tile | In part | CUDA Tile on the CPU only |

About the results:

- **Random numbers:** all pseudorandom generator types of cuRAND use XORWOW. The same seed does not give the same sequence as NVIDIA cuRAND.
- **Matrices and FFTs:** results are close to NVIDIA's but not always equal down to the last digit.
- **NVRTC:** real PTX and machine code are neither produced nor loaded.
- **Sharing memory between devices or processes:** CPU setting only. It is refused with the GPU setting.

## 4. Choosing GPU or CPU

### For the whole program

1. `SSD2CUDA_DEVICE=cpu` selects the CPU, `gpu` the GPU.
2. If nothing or another value is set, the GPU is used when there is a Metal GPU, otherwise the CPU.
3. With two or more GPUs, set `SSD2CUDA_GPU` to a number or part of a name. `list` shows them. If nothing matches, a message is shown and the usual GPU is used.

### Kernels that run on the CPU even with the GPU setting

A kernel with any of the following runs on the CPU, and the reason is shown once.

- Functions whose error is too large in single precision (error functions, gamma functions, `log1p`, `expm1`, `sinpi` and others) and Bessel functions
- Allocating memory inside a kernel (`malloc`, `new` and others)
- Launching kernels from a kernel
- `grid.sync()` that cannot be split into two launches, and cooperative groups over several GPUs
- Virtual functions, and pointers to structures that contain pointers
- Mipmapped textures, texture gather, cubemap surfaces
- CUB other than BlockReduce, `cuda::barrier` and pipelines shared by several threads, CUDA Tile
- `__threadfence_system()` and inline PTX. Inline PTX may not work on the CPU either
- Kernels that Metal fails to compile, or does not compile within the time limit

The limit for waiting for compilation is 30 seconds from the service, and none when a program runs on its own.
With `SSD2CUDA_NO_CPU_FALLBACK=1` an error is returned instead of using the CPU.
A kernel that cannot run on the CPU either shows the reason and returns `cudaErrorNotSupported`.

### GPU check

Before its first job on the GPU, the service runs one small computation with known answers there.

- It covers whole numbers, fractions, shared memory with a barrier, and atomics. It may take up to 90 seconds.
- If an answer is wrong, if it does not run or if it does not end, later jobs run on the CPU, including jobs for which the GPU was chosen.
- The result is kept until the GPU, macOS or the check program changes. When the GPU was found not to be usable, "Advanced" in the menu can check it again.
- On a Mac without a Metal GPU, and on macOS 10.13, jobs run on the CPU.

Passing this check does not guarantee that every computation is correct.

## 5. Pseudo VRAM

**This feature is experimental and unfinished.** It places large memory requested with `cudaMalloc` on a disk you choose.
It is not real VRAM and is slower. It does not increase the VRAM of other apps.

### How it works

1. A single request of 256 MiB or more is placed in pseudo VRAM. Smaller ones stay in ordinary memory.
2. A work file is created on the disk and its name is removed at once, so it is not visible in the folder.
3. Its space is reserved first, then it is mapped into memory and handed to both GPU and CPU.
4. When memory is freed, the file is cut to length 0 and closed. If the program ends suddenly, macOS frees the space, because the file has no name.

One request cannot be larger than the GPU's largest buffer. Large amounts have to be split into several requests.

### Where it can be placed

- A writable APFS or HFS disk attached to this Mac, internal or external. On macOS 10.14 or earlier, only an external disk can be chosen.
- Network locations, cloud-synced folders, read-only disks, disk images and disks of unknown type are not used.
- When a program runs on its own, an internal disk is used only with `SSD2CUDA_DISK_ALLOW_INTERNAL=1`.
- The chosen disk is remembered by its unique ID as well as its location. Another disk with the same name is not written to.
- A program keeps the disk that was chosen when it started. If another disk is chosen while it runs, the next program uses the new one.
- The record is `~/Library/Application Support/GohanKuuda/disk_selection`. If there is none yet, a program that runs on its own records the disk it uses first.

### Safe maximum

The amount is worked out from the free space of each Mac. The menu and the service use the same formula.

```text
room to keep = the larger of 10 GiB and 1/10 of the disk, but at most 20 GiB
               on the disk macOS swaps to, also keep as much as main memory
maximum      = the smaller of (free space - room to keep) and (4 x main memory)
suggested    = the smaller of (maximum / 2) and main memory
```

Results are rounded down to 1 GiB, or to 256 MiB when below 1 GiB.

Example: on a Mac with 16 GiB of main memory, the maximum is at most 64 GiB and the suggestion at most 16 GiB, however much space is free.

### When it refuses

In these cases no memory is given and `cudaErrorMemoryAllocation` is returned. It never moves to another location silently.
When the disk itself cannot be used (all rows except `low-space`), small requests outside pseudo VRAM are refused too.

| State | Reason |
|---|---|
| `missing` | The folder or the disk is not found |
| `changed` | A different disk from the one recorded, or it was reconnected during the run |
| `read-only` | It cannot be written to |
| `unknown` | Unknown disk type, a cloud-synced folder or network location, an internal disk that is not allowed, an invalid setting, or a size beyond the limit |
| `low-space` | Over the chosen amount, or it would use the room to keep |
| `io-error` | Creating, reserving, reading or writing the work file failed. Later requests in the same run are refused too |

If reading or writing fails during a computation, for example because the disk was unplugged, `exit=fault` is written to the status file and the program ends. Do not use the results of that computation.

## 6. Resident service

```bash
gohankuuda_resident ROOT ENGINE
```

Usually the menu starts the service. `ROOT` is the parts folder and `ENGINE` is the `engine` folder in it.
The memory probe and the GPU check are in `ROOT`. Without the memory probe, the GPU amounts are shown as 0.

### Folders and files

| Name | Content |
|---|---|
| `inbox/` | Put a `.cu` file, or a folder with `.cu` files, here |
| `work/` | Work in progress |
| `outbox/date_time_name/` | Results |
| `programs/` | Programs that were converted before |
| `buttons/` | Copies of the `.cu` files added to the window |
| `settings.txt` | Settings written by the menu |
| `status.txt` | Current state, rewritten about every 2 seconds during a job |
| `service.log` | Log of the service |
| `stop_job` | Written by the menu to ask for a job to be stopped |
| `clean_now` | Written by the menu to ask for old intermediate files to be deleted now |
| `clean.txt` | Result of the last cleanup |
| `gpu_check.txt` | Result of the GPU check |

A result folder holds `build.log` (build log), `run.log` (program output), `result.txt` (summary), `ssd2cuda.status` (program state), `src/` (the received source) and `program` (the built program). Some are missing when a job ended early or does not use CUDA functions.

### Inbox rules

- One job at a time, in order of name.
- Names ending in `.cpu.cu` or `.cpu` run on the CPU, `.gpu.cu` or `.gpu` on the GPU, others as set.
- From a folder, the `.cu` and `.cpp` files directly in it are built together into one program. Files in folders below it and `.cc`, `.cxx` and `.c` files are not built, but headers can be included from there.
- Files changed less than 3 seconds ago are taken as still being copied and wait. Files from the menu and the window are taken at once.
- Names starting with a dot, and single files other than `.cu`, are ignored and stay in the inbox.
- Accepted files move from the inbox to the result folder.

### Time and priority

| Item | Value |
|---|---|
| Waiting when busy | While the 1-minute load average is 6 or more, for up to 10 minutes. The load of GohanKuuda's own last jobs does not count |
| Programs converted before | They wait only when the load reaches the larger of 6 and the number of CPU threads, and even then they start if at least 40% of the CPU is free |
| Priority of the computation | Low (nice 10) |
| Build limit | 300 seconds |
| Run limit | 60 seconds by default, 1 to 86400 seconds |

### Main memory

```text
usable = free memory - the larger of 2 GiB and 1/8 of main memory (but at most 1/4 of main memory)
cap    = the smaller of usable and the room on the disk
budget = the smaller of the chosen amount and the cap
```

- The room on the disk is its free space minus the room to keep (the larger of 10 GiB and 1/10 of the disk, but at most 20 GiB). It is taken from the disk macOS swaps to and, if one is chosen, the disk for pseudo VRAM. The smaller one counts.
- Free memory counts what macOS reports as free or inactive.
- When the cap is below 256 MiB, the service waits up to 10 minutes and does not run the job if that is still too little.
- During a job, the memory used by the program and by any programs it starts is checked about 20 times a second. Over the budget, the job is stopped.
- Memory that grows all at once between checks can exceed the budget for a short time until the job stops.
- The GPU share is only reported to the program. On Macs where GPU and main memory are the same memory, GPU use counts toward the budget above.

### Settings file

| Name | Value | Meaning |
|---|---|---|
| `device` | `gpu`, `cpu` | Where jobs normally run |
| `run_limit` | 1 to 86400 | Run limit in seconds |
| `mem_limit_mib` | 0 or MiB | Main memory budget. 0 is automatic |
| `mem_fraction` | 10 to 100 | Older form of the budget, in percent. Used only when `mem_limit_mib` is missing |
| `disk_limit` | `off`, MiB, `max` | Amount of pseudo VRAM |
| `disk_dir` | Folder | Location of pseudo VRAM |
| `clean_days` | `auto`, 0 to 3650 | Deletion of intermediate files: by free disk space, or older than this many days. 0 never deletes them automatically |

Without a settings file, jobs run on the GPU for up to 60 seconds, the main memory budget is automatic, pseudo VRAM is off and `clean_days` is `auto`.

### Using a converted program again

Converting takes about 10 seconds, so finished programs are kept in `programs/` and used the next time the same `.cu` file runs.

- A kept program is used only if the content and name of the `.cu` file, the converter, the runtime and the headers all have the same hash values (SHA-256). If any of them has changed, the file is converted again.
- The hash value of the kept program itself is checked before it is used.
- This covers programs made of one `.cu` file. Programs that include other files with `"…"`, or that use `__DATE__` and the like, are converted every time.
- At most 24 programs are kept; the ones not used for the longest time are deleted first. The built-in computations are put back when the app starts.
- When a kept program was used, `result.txt` says `build_kept=1`.

### Cleanup of intermediate files

Building a job leaves intermediate files in the converter's `build/s2c/`. Finished programs do not need them. Between jobs, the service deletes old ones.

```text
limit = the smaller of (free space - room to keep) / 50 and 2 GiB
        0 when the free space is not more than the room to keep
```

The room to keep is the larger of 10 GiB and 1/10 of the disk, but at most 20 GiB.

| Setting | What is deleted | When |
|---|---|---|
| `auto` (default) | Files older than 1 day. If the rest is over the limit, the oldest files as well, until 4/5 of the limit is left | 1 minute after the start, after each job and every hour |
| 1 to 3650 | Files older than this many days | 1 minute after the start and every 6 hours |
| 0 | Nothing | Never |

- "Delete now" in the menu deletes files older than 1 hour with any setting. During a job, it waits until the job has finished.
- Files from the last hour are never deleted, so the total can be over the limit for a while.
- Only files that the converter made are deleted. Files of a build that is still running, the `.lock` files, and other files in that folder stay.
- The inbox, results, settings and logs are not touched.
- Time while the Mac sleeps does not count toward the 1 hour or 6 hours between checks.

### Live guard for a running job

Limits set in the menu also apply to the job that is running.

| Change | Effect on the running job |
|---|---|
| Run limit | Applies when made shorter or longer. Stops the job if already exceeded |
| Main memory budget | Stops the job if set below what it uses. Can be raised up to the cap at its start |
| Pseudo VRAM amount | Stops the job if set below what it uses, or turned off. A larger amount applies from the next job |
| Device, location of pseudo VRAM | From the next job |

- A new value counts after it has stayed the same for 2 seconds. Small values passed while dragging a slider do not stop the job.
- If the settings file cannot be read, the previous values stay in force.
- "Stop the running job" in the menu works while a job is waiting, building or running. The job's name is written to `stop_job`, and only that job is stopped.
- To stop, the program is asked to end, and is killed after a while: about 3 seconds when stopped from the menu, about 5 seconds for the run limit and when the service quits, and about 1 second when it is over the memory budget or the pseudo VRAM amount.
- **Work already handed to the GPU cannot be taken back.** The GPU stays busy until the running kernel ends. Stopping a job was tested mainly on the CPU. On the GPU, only ending the built-in star computation early was tested.
- Changed values, and the values when a job was stopped, are kept in `result.txt`.
- When a job for the GPU ran on the CPU, `device_asked` and `device_why` in `result.txt` say what was chosen and why.

### Verdicts

Written to `verdict` in `result.txt`.

| Text | Meaning |
|---|---|
| `finished (exit 0)` | Ran to the end. It does not mean the result is correct |
| `build failed (…)` | The build failed |
| `run ended with exit N` | The program ended with code N. 128 or more usually means it was ended by a signal, for example a crash (128 + the signal's number) |
| `run ended with over the time limit` | Over the run limit |
| `run ended with over the memory budget` | Over the memory budget |
| `run ended with over the pseudo VRAM limit` | Over the amount of pseudo VRAM |
| `run ended with stopped from the menu` | Stopped from the menu. Before it ran: `stopped from the menu before run` |
| `run ended with stopped` | Stopped because the service quit |
| `no .cu file` | There was no `.cu` file |
| `insufficient memory …`, `insufficient disk room …` | Not run, because there was still too little after waiting |
| `interrupted …` | The previous service ended suddenly and the job did not finish |

### How the service ends

A service started from the menu ends with the menu. A second one does not run in the same place.

| Code | Meaning |
|---|---|
| 0 | Ended normally |
| 2 | Wrong usage, or the place does not exist |
| 3 | Already running in the same place |
| 4 | The converter is missing |

## 7. Menu

| Group | What it does |
|---|---|
| Activity display | Four steps: Receive, Convert, Compute, Save |
| Compute | The small window, test CUDA with a million numbers, the window with buttons, choose a file and run it, stop the running job, open the last result |
| VRAM and pseudo VRAM (experimental) | Amount slider, location, suggested amount |
| Details | Use of GPU, memory and disk |
| Logs and folders | Opens the inbox, results and logs |
| Settings | Start at login, run limit (60 seconds, 5 minutes, 10 minutes), automatic deletion of unneeded files, language (Japanese, English), advanced |
| Troubleshooting | Check the files, rebuild status and settings, show the version |
| Documents | This specification, how to use the app, examples, acknowledgments, license |

- Pause (stop taking jobs), Uninstall and Quit are at the bottom.
- The menu bar shows the used and the chosen amount of pseudo VRAM.
- The file check compares files with their fingerprints (SHA-256) from the build.
- The location of pseudo VRAM can be changed during a job. The running job keeps the location it started with, so do not disconnect that disk until the job has finished.
- When a location is chosen, its write speed is measured with up to 128 MiB for about 2 seconds.
- Pseudo VRAM is off at first.
- Until a language is chosen, the menu is in Japanese on a Mac set to Japanese and in English otherwise.

### The window with buttons

It appears when the app's icon is opened. It does not appear when the app starts at login.

- Buttons run the four built-in computations and the `.cu` files you add. The output and the picture appear in the same window.
- The star computation shows a moving picture and the number of pulls computed per second, with the values of the GPU and the CPU side by side. It ends after 30 seconds.
- When you add a `.cu` file, its name, its place and a warning are shown once. A copy that has changed since then is not run.
- The service goes on after the window is closed.

### Small window

While the service is there, a small window called "GohanKuuda at work" is shown. It hides while the window with buttons is open.

- The text at the top is the present state and, during a computation, the name of the CUDA function (kernel) at work.
- The graph is the GPU use of the whole Mac in the last two minutes. The times when a CUDA program computed are colored (green: GPU, blue: CPU). Computations shorter than a second are colored from the time in their result.
- "Test CUDA with a Million Numbers" runs the built-in `sample_small.cu`. It multiplies each of 1,048,576 numbers by 3, adds its index, and compares every answer with the one from the CPU.
- Once closed, it stays closed. Choose "Show the small window" from the menu to see it again.

### Activity display

Four steps are shown at the top of the window and of the menu.

| Step | Content |
|---|---|
| 1 Receive | Accepts a `.cu` file. While the service is ready, this step is lit faintly |
| 2 Convert | Makes a program that runs on a Mac. Waiting until the Mac is less busy is shown here too |
| 3 Compute | Runs on the GPU or the CPU. The GPU check is shown here too |
| 4 Save | Keeps the result in a folder. Shown for about 6 seconds after the end |

Green means working, blue the CPU, orange waiting or stopped by you, and red the step that failed.

### Opening a .cu file

When a `.cu` file is opened with GohanKuuda in the Finder, it asks whether to run it on the GPU, to run it on the CPU, or to cancel. Nothing runs before you answer.

### Putting the app in the Applications folder

- When the app is opened from another place, it offers once for each version to install itself in the Applications folder. The unpacked app stays where it is.
- An earlier version goes to the Trash after you confirm. The settings and results stay.
- If an administrator installed the earlier version, macOS asks for a password. GohanKuuda does not receive it.

### Uninstalling

"Uninstall GohanKuuda…" moves these to the Trash in one folder.

| Item | What happens |
|---|---|
| The app, its parts, converted programs, login items, caches | Moved to the Trash |
| Results, settings, added `.cu` files | Moved to the Trash only if you check the box |
| Copies of the app in other places, files that GohanKuuda did not make | Stay |

When the app has been put in the Trash, the cleanup helper waits about 20 seconds and then asks once whether to clean up the rest.

- The helper runs when something changes at the app's place and when you log in, and ends after it has looked. It is not running all the time.
- It does not ask when another version was put in, when the app was moved elsewhere, or when the disk with the app was disconnected.

## 8. Environment variables

For running programs on their own. For its jobs, the service sets the device, the status file and pseudo VRAM.

| Name | Default | Meaning |
|---|---|---|
| `SSD2CUDA_DEVICE` | automatic | `gpu` or `cpu` |
| `SSD2CUDA_GPU` | automatic | GPU number, part of its name, or `list` |
| `SSD2CUDA_REPORT_DEVICE` | none | `1` shows the name of the GPU used. Nothing is shown on the CPU |
| `SSD2CUDA_CPU_THREADS` | automatic | Number of threads for computing on the CPU |
| `SSD2CUDA_NO_CPU_FALLBACK` | none | `1` does not fall back to the CPU |
| `SSD2CUDA_FAST_MATH` | none | `1` uses Metal fast math. Results can change |
| `SSD2CUDA_COMPILE_LIMIT` | 30 from the service, otherwise 0 | Seconds to wait for GPU compilation. 0 is no limit |
| `SSD2CUDA_STATUS` | `/tmp/ssd2cuda.status` | Path of the status file |
| `S2C_LOOP_LIMIT` | 16777216 | Limit for loops that may never end. When it is set, it also applies to loops with a fixed count. 0 is practically no limit |
| `SSD2CUDA_DISK` | none | Folder of pseudo VRAM |
| `SSD2CUDA_DISK_MIN` | 268435456 (256 MiB) | Smallest request placed in pseudo VRAM |
| `SSD2CUDA_DISK_RESERVE` | 10737418240 (10 GiB) | Free space to keep on the disk |
| `SSD2CUDA_DISK_CAP` | none | Limit for all pseudo VRAM together |
| `SSD2CUDA_DISK_ALLOW_INTERNAL` | none | `1` allows an internal disk |
| `SSD2CUDA_DISK_CHOSEN` | automatic | Unique ID and location of the disk chosen at the start. GohanKuuda sets it; do not set it by hand |
| `CXX` | `clang++` | The C++ compiler. It has to be clang |
| `S2CC_VERBOSE` | none | `1` shows the commands the converter runs |

`SSD2CUDA` was the name during development.

## 9. Safety rules

- **Endless computations:** loops on the GPU that may never end are counted per thread, stopped at a limit, and return `cudaErrorLaunchTimeout`. Long loops with a fixed count are not stopped. Long GPU work can freeze the screen.
- **Amounts and time:** limits also apply to the running job and stop it when exceeded (chapter 6). This covers only jobs run by the service.
- **Disk:** the chosen amount, the room to keep and the chosen disk are checked at every pseudo VRAM request.
- **User settings:** the record of the chosen disk is kept in a folder only the user can write to.
- **Inbox files:** names are never read as commands. However, a `.cu` file put in the inbox is built and run. **Do not put in files you do not know.** Computations are not sandboxed.
- **Added buttons:** a `.cu` file whose hash value has changed since it was added is not run.
- **Network:** the parts of GohanKuuda do not send computations anywhere. Links in "Documents" open in your usual browser, and only when you choose them. What a program you run does is up to that program.

## 10. Limits and what is not checked

**Not possible**

- Running NVIDIA GPU machine code, or CUDA programs that are already compiled
- Using the GPU on Windows or Linux
- Making other apps or games believe there is an NVIDIA GPU
- OptiX, cuDNN, TensorRT and other libraries not listed here
- Making a disk as fast as real VRAM

**Known issues**

- `#define` of a short name such as `N` before the `#include` lines can break the build (chapter 2)

**Results so far (December 2026, the author's development version)**

| Test | Result |
|---|---|
| 169 public NVIDIA samples (CPU) | 145 passed, 24 do not pass |
| 128 of those samples (GPU) | Passed. Samples that might hang the GPU were not run |
| 604 small tests (GPU) | Passed |
| The four built-in computations (MacBook CPU and GPU) | Finished correctly, also without developer tools |
| 1 GiB of pseudo VRAM (MacBook CPU and GPU) | Four blocks of 256 MiB were used, and all values were correct |
| 32 GiB of pseudo VRAM (iMac GPU) | 64 blocks of 512 MiB were allocated, the 65th was refused, and part of the data was read back. Writing to all of it was not tested |
| Choosing another location during a run (iMac CPU and GPU) | The running program kept its location and finished correctly. It used two blocks of 300 MB |
| Cleanup during builds (CPU, two Macs) | 22 builds finished correctly while 132 intermediate files were deleted |

The machines were an iMac (21.5-inch, 2015, Intel Iris Pro 6200, macOS 15.8.2 (24H225) on OCLP) and a MacBook (AMD Radeon R9 M370X, macOS 14.8.9).

**Not checked**

- Macs with macOS 10.13 to 13, and Apple silicon Macs
- The 169 samples with the exact converter in this app
- Stopping a long-running kernel while it computes on the GPU
- Every use and every value of the functions listed above
- Every combination of the options and environment variables

Do not use it for business, medical, safety, financial or other purposes where mistakes matter.

## 11. Thanks to the sources

GohanKuuda could be made only because many people published their work. Thank you very much.

| Area | Sources and the people to thank |
|---|---|
| CUDA rules | NVIDIA's public documentation and cuda-samples |
| Using Metal | Apple's metal-cpp and public documentation |
| Random numbers | Marsaglia (XORWOW), Box and Muller (normal distribution), Salmon et al. (Philox), O'Neill (PCG), Steele et al. (seed mixing), Joe and Kuo (Sobol tables) |
| FFT | Govindaraju et al., Bluestein |
| Math functions | Sun Microsystems' fdlibm, FreeBSD, musl, Payne and Hanek, Wichura |
| Running kernels on a CPU | Stratton et al. (MCUDA), Han et al. (COX, CuPBoP) |
| Synchronization inside the GPU | ElTantawy and Aamodt, Sorensen et al. |
| Launching from kernels | El Hajj et al. (KLAP), Olabi et al. |
| Checking results and errors | Donaldson et al., Zahid et al., Ogita, Rump and Oishi, Ootomo et al., Neal |
| Example pictures | Julia (Julia sets), Gray and Scott, Pearson (reaction-diffusion), Toomre and Toomre (passing galaxies) |
| Test environment | The people who make OpenCore Legacy Patcher |

Titles, years and places of the papers are in [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md), license terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Being named here does not mean that a person or group endorses GohanKuuda. All mistakes are the author's.

CUDA and NVIDIA are trademarks of NVIDIA Corporation. Metal and Mac are trademarks of Apple Inc.

xledx
