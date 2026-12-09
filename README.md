# Bronco Lost & Found — presentation and live demo

**Slides:** https://raresanju.github.io/bronco-lost-found/ · **Live matching demo:** https://raresanju.github.io/bronco-lost-found/demo/

Static build of the CS 6821 final-presentation deck, served with GitHub Pages.

Open `index.html` (or the Pages URL). Keys: arrows to move, **F** fullscreen, **S** speaker notes, **O** overview, **Esc** back.

Built with reveal.js 5.1 from a CDN; fonts from Google Fonts. The source deck lives in Claude.

## Live matching demo

`demo/` is a static build of the matching engine (`pages/demo/` on `br2-fixes`, built with
`scripts/build_pages.py`): it runs the `lfir` Python code in the browser via Pyodide, so it needs no server.
Open `demo/` (or the Pages URL + `/demo/`).
