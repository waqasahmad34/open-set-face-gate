# Submission checklist

The course requires the project to be submitted to **one** conference or
journal; acceptance is not required, but proof of submission is (confirmation
e-mail or submission ID).

## 1. Course deliverables

- [ ] Push the repository to your GitHub account (see the README; the repo has
      no datasets, model weights or caches, by design).
- [ ] E-mail the instructor the URL of your **GitHub profile** (requirement 1).
- [ ] Hand in the project report: `docs/report.pdf` (requirement 2).
- [ ] Submit the paper to one venue and keep the confirmation (requirement 3).

## 2. Target venue: SİU 2027 (checked 19 Dec 2026)

Source: https://siu2027.medipol.edu.tr/ and its author page.

| Rule | Status in this paper |
|---|---|
| Full paper deadline **1 February 2027**, 23:59 Turkish time | — |
| At most **4 pages**, IEEE two-column A4 template, unchanged margins and fonts | `paper/main.pdf` is 4 pages, `IEEEtran` with `a4paper` |
| **Double-blind**: no author names or affiliations in the submitted PDF | `paper/main.pdf` shows your name, so for SİU build `main_anonymous.tex` and upload that PDF |
| Language: Turkish; **English only if no author is a native Turkish speaker** | English. Confirm this rule applies to you. |
| PDF upload through Microsoft CMT only (`cmt3.research.microsoft.com/SIU2027`) | — |
| IEEE rules on generative-AI use apply | Disclosure in the Acknowledgment; adjust the wording to match what you actually did |
| No parallel submission of substantially the same paper elsewhere | Submit to **one** venue only |

Before uploading:

- [ ] Re-read the author page for any change (template, page limit, keywords).
- [ ] Compare `paper/main.tex` with the official SİU LaTeX template and move
      the content into it if the template has its own class or header.
- [ ] Check PDF fonts are embedded (`pdffonts paper/main.pdf`); IEEE PDF eXpress
      may be required at camera-ready time.
- [ ] Make sure the GitHub repository does not reveal your identity while the
      paper is under review, or leave the link out (as done now). An anonymous
      mirror such as anonymous.4open.science is an option.

## 3. Named version (course hand-in, non-blind venues)

`paper/main.pdf` is the paper with the author name (Waqas Ahmad) and no
affiliation. `main_anonymous.tex` builds the same paper without the name. To rebuild:

```bash
cd paper && latexmk -pdf main.tex main_anonymous.tex
```

The acknowledgment names Claude Code as the AI tool used, as IEEE asks.

## 4. Other Turkish IEEE venues (dates must be checked: the 2027 calls were not yet published when this was written)

| Venue | Typical timing | Format | Notes |
|---|---|---|---|
| IEEE ASYU (Innovations in Intelligent Systems and Applications) | September; deadline usually mid-year | up to 6 pages, IEEE template, double-blind | Turkish or English; topics include biometric systems and image processing |
| IEEE UBMK (International Conference on Computer Science and Engineering) | September–October; deadline usually June–August | IEEE template | AI and data science are central themes |
| IEEE SİU | July; deadline around 1 February | 4 pages | First choice: earliest deadline that fits the course |

A 6-page venue (e.g. ASYU) leaves room for the MobileFaceNet columns, the
reject-rate sweep and the cue-importance table from the report.

## 5. Things to fill in yourself

- Optional: add your affiliation or e-mail under the name in `paper/main.tex`
  if a venue requires it.
- The exact wording of the AI-use disclosure, so that it is accurate for you.
