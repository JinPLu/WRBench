# WRBench Project Page

Static project site for **Current World Models Lack a Persistent State Core** (WRBench, AAAI 2027 Main Track), served by **GitHub Pages** from this `docs/` folder at <https://jinplu.github.io/WRBench/>.

## Files

- `index.html` — semantic HTML5 shell and warm-paper design system (light and dark themes, Geist typography).
- `data.js` — canonical AAAI-27 benchmark metadata, Table 1 to Table 4 numbers, Finding 1 to Finding 4 diagnostics, and showcase definitions (`window.WRBENCH_DATA`).
- `app.js` — zero-dependency runtime (`window.WRB`), interactive Hero Cat Triad, Protocol verification drawer, sortable 23-model Flagship Leaderboard, 6-suite Multi-Model Video Arena (Grid, Focus, Wipe, and 6-Frame Strip), Findings workbench controller, and copyable CLI/BibTeX helpers.
- `figs.js` — paper-anchored SVG-first dynamic Teaser (`#gapProof`, AAAI-27 Fig. 1) and Overview (`#protoFig`, AAAI-27 Fig. 2), linked 2D diagnostic frontier scatter (`#pareto`), and four interactive Finding charts (`#f1Chart` to `#f4Chart`).
- `assets/` — geometric SVG favicon (`favicon.svg`), video posters (`posters/`), 6-frame video filmstrips (`strips/`), AAAI-27 Fig. 1 & Fig. 2 schematic source frames (`teaser/`, `overview/`), README overview image (`overview.png`), and institution logos (`logos/`).
- `videos/` — 27 authentic web-optimized H.264 server clips covering all 6 AAAI-27 qualitative comparison suites and all 4 Fig. 1 re-observation failure modes.
- `.nojekyll` — disables Jekyll so static files and underscores are served verbatim.
- `robots.txt` — permits standard crawler indexing.

## Local Preview

```bash
cd docs
python3 -m http.server 8080
# open http://localhost:8080/
```

## Publish (GitHub Pages)

The site requires no build step and deploys automatically from `main` branch `/docs`:

1. Push to the canonical `wrbench` remote (`https://github.com/JinPLu/WRBench`).
2. Under repository **Settings → Pages → Build and deployment**:
   - **Source**: *Deploy from a branch*
   - **Branch**: `main` / `/docs`
3. Verify the live site at <https://jinplu.github.io/WRBench/>.

## Canonical Public Artifact Links

- Project Page: <https://jinplu.github.io/WRBench/>
- Paper (arXiv): <https://arxiv.org/abs/2606.20545>
- Paper PDF: <https://arxiv.org/pdf/2606.20545>
- GitHub Repository: <https://github.com/JinPLu/WRBench>
- Hugging Face Paper: <https://huggingface.co/papers/2606.20545>
- Hugging Face Collection: <https://huggingface.co/collections/WRBench/wrbench-current-world-models-lack-a-persistent-state-core>
- Hugging Face Leaderboard: <https://huggingface.co/spaces/WRBench/wrbench-leaderboard>
- Natural-25 Inputs: <https://huggingface.co/datasets/WRBench/wrbench-natural25>
- Benchmark Results: <https://huggingface.co/datasets/WRBench/wrbench-results>
- Generated Videos and Scores: <https://huggingface.co/datasets/WRBench/wrbench-videos>
- Human Annotations: <https://huggingface.co/datasets/WRBench/wrbench-human-annotations>

## Scope Notes

- The project page preserves the frozen **23-configuration / 9,600-video** AAAI-27 paper benchmark (2,073 judgeable re-observation clips, calibrated with 4,302 human judgments over 1,741 video pairs).
- Subsequent community releases are tracked externally on the linked Hugging Face Leaderboard Space and Results dataset.
