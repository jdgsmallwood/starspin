# Fixed two-buffer adaptive beamforming benchmark assets

This bundle archives the fixed two-GPU-buffer throughput comparison across
weights-only, coarse, and fine adaptive beamforming modes (32-bin PFB with 28
retained bins per coarse channel, 1,120 fine channels):

- `throughput.pdf` / `.svg` / `.png`: publication figure and previews.
- `throughput.tex` / `.md` / `.csv`: LaTeX (`booktabs`), Markdown, and CSV
  summary tables.
- `trials.csv`: all 30 anonymized trial records (two GPU buffers per trial).
- `paper_results.md`: methods, results, figure caption, and scope notes.
- `build_publication.py`: verifies the `trials.csv` SHA-256 hash against
  `input_provenance.json` and regenerates the tables, figures, and
  `MANIFEST.sha256` using NumPy and Matplotlib.

Regenerate from the repository root with:

```bash
python3 docs/benchmarks/two-buffers/build_publication.py
```
