---
name: manual-page
description: Edit the package's manual page, its developer page and the docstrings they list without breaking Julia's own docs build. Use when adding, moving or changing documentation or a docstring that a page lists.
---

# The manual pages

Julia's manual includes this package's manual page and the docstrings it lists, and
nothing else. Julia's docs build, not this repository's, is the one that has to pass.

- The manual page is for users. What only the author of a package that extends this one
  needs goes on the developer page, which says at its top what on it is experimental.
- A fact is stated once: in the docstring of the function it is about, or else on one
  page. A page points to a docstring, and does not restate it.
- Julia's manual includes the manual page only; the developer page is built by this
  repository alone. So nothing on the manual page, and no docstring that it lists, links
  with `@ref` to the developer page or to a docstring that only the developer page lists:
  name it in code, or link to this repository's built docs.
- Julia's build counts the public docstrings missing from its manual, and fails when the
  count changes. A docstring that moves between the two pages changes it, and the version
  bump updates the count that Julia expects.
- Julia expects the same count from a build without GPL libraries, which leaves the page
  of the solvers' package out. So a public docstring of this package is listed on one of
  its own pages, even when that page covers it. CI builds the manual both ways and keeps
  the list of the docstrings it leaves out.
- An `@ref` to anything outside the manual page breaks Julia's build.
- A `@docs` entry for a function that LinearAlgebra's page also lists (`lu`, `cholesky`)
  breaks it unless the entry carries the exact method signature of the sparse docstring.
  Write that signature with the solver's own index-type alias, which is `Int32` alone on a
  32-bit build, so the entry matches on every platform.
- The page's `@contents` block names the page both by its file name here and by its file
  name in Julia's manual. Under any other name the table of contents is empty.
- Internal helpers get no entry.
- Build the docs and run the doctests locally before a PR.
- A documentation-only PR body needs just the source of the material.
