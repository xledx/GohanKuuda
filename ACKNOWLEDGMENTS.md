# Acknowledgments

GohanKuuda is unfinished research software that runs computations written in the style of CUDA on a Mac.
It was possible only because many researchers and developers made their work public. Thank you.

GohanKuuda is an independent experiment. It is not made, approved or endorsed by NVIDIA, and nothing here means
that the people and organizations below endorse it. Any mistakes are the author's own.

## Papers whose methods are used in the code

We thank the authors of these papers.

- George Marsaglia (2003). *Xorshift RNGs*. Journal of Statistical Software 8(14). <https://doi.org/10.18637/jss.v008.i14>  
  Used for: XORWOW random numbers
- G. E. P. Box, Mervin E. Muller (1958). *A Note on the Generation of Random Normal Deviates*. Annals of Mathematical Statistics 29(2), 610–611. <https://doi.org/10.1214/aoms/1177706645>  
  Used for: normally distributed random numbers
- Guy L. Steele Jr., Doug Lea, Christine H. Flood (2014). *Fast splittable pseudorandom number generators*. OOPSLA 2014, 453–472. <https://doi.org/10.1145/2660193.2660195>  
  Used for: seed mixing (SplitMix64)
- John K. Salmon, Mark A. Moraes, Ron O. Dror, David E. Shaw (2011). *Parallel random numbers: as easy as 1, 2, 3*. SC '11. <https://doi.org/10.1145/2063384.2063405>  
  Used for: Philox random numbers
- Melissa E. O'Neill (2014). *PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation*. Harvey Mudd College, HMC-CS-2014-0905. <https://www.pcg-random.org/paper.html>  
  Used for: PCG64 random numbers
- Stephen Joe, Frances Y. Kuo (2008). *Constructing Sobol Sequences with Better Two-Dimensional Projections*. SIAM Journal on Scientific Computing 30(5), 2635–2654. <https://doi.org/10.1137/070709359>  
  Used for: Sobol sequences and their direction numbers
- Naga K. Govindaraju, Brandon Lloyd, Yuri Dotsenko, Burton Smith, John Manferdelli (2008). *High performance discrete Fourier transforms on graphics processors*. SC 2008. <https://doi.org/10.1109/SC.2008.5213922>  
  Used for: Stockham FFT on the GPU
- Leo I. Bluestein (1970). *A linear filtering approach to the computation of discrete Fourier transform*. IEEE Transactions on Audio and Electroacoustics 18(4), 451–455. <https://doi.org/10.1109/TAU.1970.1162132>  
  Used for: FFTs of any length
- Michael J. Wichura (1988). *Algorithm AS 241: The Percentage Points of the Normal Distribution*. Applied Statistics 37(3), 477. <https://doi.org/10.2307/2347330>  
  Used for: inverse error functions
- Mary H. Payne, Robert N. Hanek (1983). *Radian reduction for trigonometric functions*. ACM SIGNUM Newsletter 18(1), 19–24. <https://doi.org/10.1145/1057600.1057602>  
  Used for: trigonometric functions of large arguments
- Ahmed ElTantawy, Tor M. Aamodt (2016). *MIMD synchronization on SIMT architectures*. MICRO 2016. <https://doi.org/10.1109/MICRO.2016.7783714>  
  Used for: avoiding deadlock while threads wait for each other on the GPU

The code also uses the Mix13 mixing constants published by David Stafford.

## Papers that informed the design and the testing

These are not implemented here as such, but we learned from them.

- John A. Stratton, Sam S. Stone, Wen-mei W. Hwu (2008). *MCUDA: An Efficient Implementation of CUDA Kernels for Multi-core CPUs*. LCPC 2008, 16–30. <https://doi.org/10.1007/978-3-540-89740-8_2>
- Ruobing Han, Jaewon Lee, Jaewoong Sim, Hyesoon Kim (2021). *COX: CUDA on X86 by Exposing Warp-Level Functions to CPUs*. arXiv. <https://arxiv.org/abs/2112.10034>
- Ruobing Han et al. (2022). *CuPBoP: CUDA for Parallelized and Broad-range Processors*. arXiv. <https://arxiv.org/abs/2206.07896>
- Izzat El Hajj et al. (2016). *KLAP: Kernel launch aggregation and promotion for optimizing dynamic parallelism*. MICRO 2016. <https://doi.org/10.1109/MICRO.2016.7783716>
- Mhd Ghaith Olabi, Juan Gómez Luna, Onur Mutlu, Wen-mei Hwu, Izzat El Hajj (2022). *A Compiler Framework for Optimizing Dynamic Parallelism on GPUs*. arXiv. <https://arxiv.org/abs/2201.02789>
- Tyler Sorensen et al. (2021). *Specifying and Testing GPU Workgroup Progress Models*. OOPSLA 2021. <https://arxiv.org/abs/2109.06132>
- Michael D. Ernst, Greg J. Badros, David Notkin (2002). *An empirical analysis of C preprocessor use*. IEEE Transactions on Software Engineering 28(12), 1146–1170. <https://doi.org/10.1109/TSE.2002.1158288>
- Sebastian Erdweg, Tijs van der Storm, Yi Dai (2014). *Capture-Avoiding and Hygienic Program Transformations*. ECOOP 2014. <https://arxiv.org/abs/1404.5770>
- Alastair F. Donaldson, Hugues Evrard, Andrei Lascu, Paul Thomson (2017). *Automated testing of graphics shader compilers*. OOPSLA 2017. <https://doi.org/10.1145/3133917>
- Anwar Hossain Zahid, Ignacio Laguna, Wei Le (2024). *Testing GPU Numerics: Finding Numerical Differences Between NVIDIA and AMD GPUs*. arXiv. <https://arxiv.org/abs/2410.09172>
- Thomas Faingnaert, Tim Besard, Bjorn De Sutter (2020). *Flexible Performant GEMM Kernels on GPUs*. arXiv. <https://arxiv.org/abs/2009.12263>
- Hiroyuki Ootomo, Katsuhisa Ozaki, Rio Yokota (2023). *DGEMM on Integer Matrix Multiplication Unit*. IJHPCA. <https://arxiv.org/abs/2306.11975>
- Takeshi Ogita, Siegfried M. Rump, Shin'ichi Oishi (2005). *Accurate Sum and Dot Product*. SIAM Journal on Scientific Computing 26(6), 1955–1988. <https://doi.org/10.1137/030601818>
- Radford M. Neal (2015). *Fast exact summation using small and large superaccumulators*. arXiv. <https://arxiv.org/abs/1505.05571>

## Research behind the example pictures and video

- P. Gray, S. K. Scott (1984). *Autocatalytic reactions in the isothermal, continuous stirred tank reactor*. Chemical Engineering Science 39(6), 1087–1097. <https://doi.org/10.1016/0009-2509(84)87017-7>  
  The reaction-diffusion equations
- John E. Pearson (1993). *Complex Patterns in a Simple System*. Science 261(5118), 189–192. <https://doi.org/10.1126/science.261.5118.189>  
  Showed the variety of patterns these equations make
- Alar Toomre, Juri Toomre (1972). *Galactic Bridges and Tails*. The Astrophysical Journal 178, 623. <https://doi.org/10.1086/151823>  
  Earlier work that moved stars by the pull of two galaxy centers only
- Gaston Julia, for the work behind Julia sets

## Software and documentation

- **metal-cpp** (Apple): the C++ interface to Metal.
- **fdlibm** (Sun Microsystems) and the **FreeBSD math library**: the double-precision math functions follow their procedures.
- **musl**: the procedure for scaling by powers of two.
- **NVIDIA's public documentation and cuda-samples**: used to learn how functions must behave and to check results.
- The people behind **OpenCore Legacy Patcher**: it let us run and test on a recent macOS on an iMac that Apple no longer supports. It is not part of GohanKuuda.

Their terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citing

If you use GohanKuuda in research, please also cite the original papers above.
If something is missing or wrong, please open an issue and we will fix it.

xledx
