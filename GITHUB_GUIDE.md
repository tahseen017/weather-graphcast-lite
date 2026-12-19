# GitHub Guide — From Local Folder to Public Portfolio

## 1. Create the repo

1. Go to github.com → **New repository**
2. Name: `weather-graphcast-lite`
3. Public, **do NOT** initialise with README (you already have one)
4. Create → copy the `git push` commands

## 2. First push (from this folder)

```bash
cd project1-weather-graphcast-lite
git init
git add .
git commit -m "feat: GraphCast-Lite starter — data, GNN model, training loop"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/weather-graphcast-lite.git
git push -u origin main
```

## 3. Commit discipline (recruiters read this!)

- Commit **weekly**, not once at the end. Good messages:
  - `feat: download Open-Meteo data for 20 cities`
  - `feat: persistence + ridge baselines (RMSE 3.2C)`
  - `feat: GraphCast-Lite GNN, beats persistence by 12%`
  - `docs: fill results table + forecast plot`
- Bad: `final`, `fix`, `asdf`, `upload`

## 4. The 5 repos (create in order)

| Order | Repo name | Start when |
|---|---|---|
| 1 | `weather-graphcast-lite` | Now |
| 2 | `heart-ecg-ai` | After Project 1 |
| 3 | `stock-exchange-trading-bot` | After Project 2 |
| 4 | `bitcoin-aml-gnn` | After Project 3 |
| 5 | `robot-rl-walker` | After Project 4 |
| 6 | `ml-portfolio` (index) | At the end — links all 5 |

## 5. Portfolio index repo

Create `ml-portfolio` with a README that has one section per project:
**Problem → Data → Architecture (diagram) → Results table → Demo GIF → Live demo link (if any)**

Pin all 5 repos on your GitHub profile (github.com/YOUR-USERNAME → Customize → Pin).

## 6. Free extras that make you stand out

- **GitHub Actions CI:** copy `.github/workflows/ci.yml` from Project 1 to every repo
- **Blog posts:** one per project on dev.to — title like "I rebuilt GraphCast on a laptop"
- **Colab demo:** "Open in Colab" badge in each README so recruiters can run it in 1 click
- **LinkedIn:** post the demo GIF + results table when each project ships
