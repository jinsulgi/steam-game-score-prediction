# Can we predict a video game's score from its Steam page?

Steam shows, for every game, the share of players who left a positive review. We tried to predict that score from everything else on the page (tags, genres, languages, release date, playtime, number of reviews) with linear, LASSO and Ridge regressions.

A joint project by Morgane Ahmed Ali and Arno De Sousa-Kornhauser (October 2025).

## Data

The [Steam Games Dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) from Kaggle, collected in March 2025: **53,199 games** described by 47 features. The target is the percentage of positive reviews, from 0 to 100.

Most games are well rated, and badly rated games are rare:

![Distribution of the percentage of positive reviews](figures/score-distribution.png)

## Method

**Feature engineering**
- One-hot encoding of the 100 most frequent tags and the 20 most frequent languages.
- Tags, genres and categories overlap, so we also encoded the 10 most frequent genres and categories that were not already among the top 100 tags.
- 13 new variables: release year, release month and days since release, number of supported languages, logarithms of playtime and number of reviews, whether the game has an age restriction, and which operating systems it runs on.

**Models**
- Features standardized, then split into a training set (75%) and a test set (25%).
- Three regression models compared with the RMSE: linear regression, LASSO (L1, α = 0.1) and Ridge (L2, α = 0.1).

## Results

| Model | RMSE train | RMSE test |
|---|---|---|
| Linear regression | 15.49 | **15.40** |
| LASSO (α = 0.1) | 15.68 | 15.55 |
| Ridge (α = 0.1) | 15.49 | **15.40** |

- **Linear and Ridge regressions are the best models**: they predict a game's score with an error of about 15 percentage points.
- **Low variance**: training and test errors are almost identical, so the models do not overfit.
- **High bias**: they rarely predict low scores, because badly rated games are rare in the data. Duplicating the badly rated games did not help: the RMSE rose to about 30 and the models still missed them.

## Next steps

Collecting more badly rated games, or trying non-linear models, could help predict the bottom of the distribution.

## Files

| File | Content |
|---|---|
| `predicting_game_score_Morgane_Arno.ipynb` | Feature engineering, the three models and their evaluation |
| `predicting_game_score_Morgane_Arno.pdf` | Written report (English) |

## Run it

Download `games_march2025_cleaned.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) and put it next to the notebook, then:

```bash
pip install pandas numpy seaborn matplotlib scikit-learn jupyter
jupyter notebook predicting_game_score_Morgane_Arno.ipynb
```
