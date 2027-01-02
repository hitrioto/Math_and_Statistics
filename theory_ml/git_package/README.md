# Machine learning notes

- `course_bg_notes/exercises_cluster.tex` combines 13 Bulgarian exercise chapters from `chapters_cluster/` and uses `References.bib`.
- `tex_notes/` contains six standalone lecture summaries and the current cheat sheet.

## Build the exercise notes

Use a TeX distribution with pdfLaTeX, Bulgarian language support, biblatex and Biber.
Run these commands from the repository root in PowerShell.

```powershell
Set-Location course_bg_notes
pdflatex exercises_cluster.tex
biber exercises_cluster
pdflatex exercises_cluster.tex
pdflatex exercises_cluster.tex
Set-Location ..
```

## Build a summary or the cheat sheet

From the repository root, run pdfLaTeX twice on the selected file. Replace
`MFMLAI_1_summary.tex` with any of the other five summaries or `cheat_sheet.tex`.

```powershell
Set-Location tex_notes
pdflatex MFMLAI_1_summary.tex
pdflatex MFMLAI_1_summary.tex
Set-Location ..
```

Git ignores generated PDFs and auxiliary files. The repository tracks LaTeX
sources, bibliography files, the root README and the root Git ignore file.
