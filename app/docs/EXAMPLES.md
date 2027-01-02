# Examples and videos

## Computed pictures

![A Julia set, a reaction-diffusion pattern, and two passing galaxies](test_images.png)

From left: a Julia set, a reaction-diffusion pattern, and two passing galaxies (320,000 stars).
All were computed from [gallery.cu](examples/gallery.cu) on the built-in GPU (Intel Iris Pro 6200) of a 21.5-inch 2015 iMac.

The same program also made a 15-second video.
For the video, all 450 frames (3.7 GB) were kept in pseudo VRAM; this GPU has at most 1.5 GB of VRAM.
Computing the 450 frames took 9.6 seconds; with reading them back and encoding the video, it took 20.7 seconds.

[Watch the 15-second video on GitHub](https://github.com/xledx/GohanKuuda/blob/main/docs/test_video.mp4)

## Example programs

Choose a name to read the program. "Save This Document…" saves it where you like.

| File | Content | How to run it |
|---|---|---|
| [sample_small.cu](samples/sample_small.cu) | A short check of one kernel | "Run with a button…", Small computation |
| [sample_picture.cu](samples/sample_picture.cu) | Makes one picture of a Julia set | "Run with a button…", Draw a picture |
| [sample_stars.cu](samples/sample_stars.cu) | Computes how 8,192 stars pull on each other | "Run GohanKuuda" |
| [sample_vram.cu](samples/sample_vram.cu) | Uses 1 GB of pseudo VRAM and checks the values | "Run with a button…", Use pseudo VRAM |
| [gallery.cu](examples/gallery.cu) | Makes the three pictures above and the video | Terminal; how to run it is written at the top of the file |
| [pseudo_vram_32g.cu](examples/pseudo_vram_32g.cu) | Checks 32 GiB of pseudo VRAM | Terminal. It needs an external disk with at least 45 GiB free; how to run it is written at the top of the file |

[Chapter 2 of the specification](SPECIFICATION.md#2-converter) says how to convert a program in Terminal.

## Demo videos

Choose a picture to open YouTube in your browser.

### Test No. 1: threads of light and an aurora (20 seconds)

[![Threads of light: glowing curves in purple, blue and orange on a dark background](demo_no1.jpg)](https://www.youtube.com/watch?v=PjLACGl9nys)

The music is a part of J.S. Bach's Prelude in C major, BWV 846; it is not a recording, but was computed from the score.

### Test No. 2: a film in the style of old-school megademos (40 seconds)

[![Metaballs reflecting a red and white checkered floor, with a scrolling message below](demo_no2.jpg)](https://www.youtube.com/watch?v=Pk28UInG_nE)

Copper bars, plasma, a rotozoomer, a tunnel and metaballs. Drawn at 480x270 and enlarged 4 times.

### Test No. 3: polygons and acid house (92 seconds; flashing lights)

[![A smiling rice bowl made of polygons, surrounded by shiny knots and colored blocks](demo_no3.jpg)](https://www.youtube.com/watch?v=E1iLCwgvUX0)

Polygons, shaders, shadows, reflections, motion blur and 200,000 particles.

### Test No. 4: FACTORY, a real-time megademo (2 minutes 53 seconds; flashing lights)

[![An old factory in sepia: two workers raising hammers at an anvil, a faint clock face, and machine code scrolling on the left](demo_no4.jpg)](https://www.youtube.com/watch?v=rffAoymESNg)

Hammers, presses, gears and workers all follow the same musical score. The text on the left is the program's own machine code.

The pictures and the music of all four videos were computed by programs written in the style of CUDA, on the CPU of the same iMac (Intel Core i7-5775R). The GPU and pseudo VRAM were not used.
The programs for these videos are not included in this app.
