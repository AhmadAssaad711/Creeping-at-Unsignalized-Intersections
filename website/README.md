# Project page

A static single page: `index.html` plus `media/` (MP4 clips, posters, `manifest.json`) and `figures/` (PNG graphs copied from `reports/publication_figures/academic/`). No build step and no external libraries.

- **Preview:** open `index.html` in a browser, or run `python -m http.server` in this folder.
- **Videos:** `cd scripts && python make_videos.py`. The selection rules are fixed at the top of that file. Seeds and outcomes go to `media/manifest.json`.
- **Publish on GitHub Pages:** GitHub Pages serves a repository root or `/docs`, so either
  1. copy this folder's contents to the root of a separate repository and enable Pages there (as for the safeRL page); or
  2. add a Pages workflow that uploads `research/creeping/website` as the artifact.
