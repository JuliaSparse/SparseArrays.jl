MIT License

Copyright (c) 2018-2024 SparseArrays.jl contributors:
https://github.com/JuliaSparse/SparseArrays.jl/contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The functions of `src/symbolic.jl` that its header names (the elimination tree of a
symmetric pattern, the children and the postorder of a tree, the column counts of a
Cholesky factor, and the patterns of `A + Aᵀ` and of a symmetric permutation) are derived
from `src/SupernodalLU/symbolic.jl` and `src/SupernodalLU/ordering.jl` of LinearSolve.jl
(https://github.com/SciML/LinearSolve.jl), released under the MIT license above. Those
files carry the notice:

Copyright (c) 2026 Chris Rackauckas and contributors

and the license of LinearSolve.jl the notice:

Copyright (c) 2021 SciML and contributors
