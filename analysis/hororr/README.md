# HORORR data analysis assignment

`hororr_report.Rmd` → `hororr_report.pdf`. The data is in `data/` (copied unchanged from the course
handout).

## Compile

In RStudio: open `hororr_report.Rmd` and click **Knit** (it knits to PDF).

From a terminal:

```r
rmarkdown::render("hororr_report.Rmd")
```

Packages needed: `tidyverse`, `knitr`, `rmarkdown`, `gridExtra`. Everything else uses base R
(`stats`). A LaTeX install (MiKTeX or TinyTeX) is also needed.

If compiling fails in front of the examiner:

| Error | Fix |
|---|---|
| `there is no package called 'gridExtra'` | `install.packages("gridExtra")` |
| `cannot open file 'data/dataset1.csv'` | The working directory is wrong. Knit from RStudio, or `setwd()` to this folder. |
| MiKTeX "GUI framework cannot be initialized" / missing `.sty` | Run `initexmf --set-config-value="[MPM]AutoInstall=1"` once, or use MiKTeX Console → Settings → "Always install missing packages". |
| `pandoc not found` (terminal only) | `Sys.setenv(RSTUDIO_PANDOC = "C:/Program Files/RStudio/resources/app/bin/quarto/bin/tools")` |

## Walk-through (about 2 minutes)

1. **RQs.** RQ1 and RQ2 use Experiment 2, the within-subjects study with non-normal data (this
   is the "complex data" required for an A). RQ3 uses Experiment 1 (between-subjects).
2. **Descriptives.** Tables 1-3 and Figures 1-8 cover more than 4 variables. Numeric variables
   are shown with boxplots, histograms and scatterplots. Categorical variables are shown with
   barplots of counts or proportions.
3. **Choosing tests (Section 3.1).** Shapiro-Wilk tests show that trust, agency and interaction
   length are non-normal, and the ratings are ordinal Likert data. So we use Friedman tests and
   Wilcoxon signed-rank tests. The 2x2 interaction is tested as a Wilcoxon test on the
   difference scores. Distance in Experiment 1 meets the assumptions (normal residuals,
   Brown-Forsythe test), so it gets a 3x2 ANOVA with Tukey post-hoc tests. The yes/no outcome
   gets a chi-square test and a logistic regression.
4. **Counterbalancing check.** There is no effect of position (1st-4th interaction).
5. **Results.** All statistics are computed in the R chunks and inserted with inline R, so
   none of the numbers are typed by hand. They are reported in APA format with effect sizes
   (r, Kendall's W, partial eta squared, Cramér's V, Cohen's d, OR). Holm correction is used
   for follow-up tests.
6. **Conclusions.** Errors hurt trust only in the competency task. Errors shorten interactions
   but increase perceived agency. Appearance drives distance. A mechanomorphic robot that makes
   errors is rejected by most participants.
