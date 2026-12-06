# 🔋 PV + BESS Optimizer : combien vaut une batterie à côté d'une centrale solaire ?

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pv-bess-optimizer-hatim.streamlit.app/)

**👉 Tester l'application en ligne : https://pv-bess-optimizer-hatim.streamlit.app/** (si elle est en veille, cliquer sur « Wake up » et attendre ~30 s)

> **Question :** pour une centrale PV de 10 MWc raccordée à 7 MW, sur un marché où les prix de midi tombent à 0 €/MWh, quelle batterie ajouter et est-ce rentable ?

Modèle d'optimisation horaire (8 760 h) d'une centrale **PV + batterie** vendant sur le marché **day-ahead ibérique (OMIE)**. La production vient de **PVGIS** et les prix sont réels. Le projet compare un pilotage avec **information parfaite** et un pilotage basé sur une **prévision XGBoost**, puis évalue la batterie (**VAN, TRI, LCOS**) pour 15 dimensionnements.

![Semaine de dispatch](results/fig_semaine_dispatch.png)

## Résultats clés

Données réelles 2023 (Espagne, OMIE) : prix moyen 87 €/MWh et 108 heures à prix ≤ 0. Le PV seul ne capte que **70 €/MWh** (effet « cannibalisation »).

| Batterie 5 MW / 10 MWh, raccordement 7 MW | Information parfaite | Prévision XGBoost |
|---|---|---|
| Revenu ajouté par la batterie | **+178 k€/an** (+16 %) | **+147 k€/an** |
| Cycles équivalents | 299 /an | 304 /an |
| Écrêtage évité | 563 MWh | 675 MWh |
| VAN sur 15 ans (CAPEX 220 €/kWh) | −1,05 M€ | −1,30 M€ |
| **CAPEX d'équilibre** (VAN = 0) | **128 €/kWh** | **105 €/kWh** |

**Ce qu'on retient**
1. **L'arbitrage day-ahead seul ne suffit pas** en 2023 : il faudrait une batterie à environ **105 à 130 €/kWh tout compris**, contre environ 220 €/kWh supposés. Les projets réels empilent les revenus (aFRR/FCR, capacité, intraday).
2. **Une prévision imparfaite garde 83 % de la valeur** de l'information parfaite, alors que la MAE de XGBoost (19,7 €/MWh) bat à peine le modèle naïf « J-1 » (20,6 €/MWh). Pour l'arbitrage, il compte davantage de bien prévoir la *forme* journalière des prix que leur niveau exact.
3. **Petite et courte, c'est mieux** : 1 MW × 1 h tolère jusqu'à 176 €/kWh, contre 92 €/kWh pour 10 MW × 4 h. Chaque MWh ajouté capte un écart de prix plus faible.

![CAPEX d'équilibre](results/fig_capex_equilibre.png)

Détail complet : [`results/summary.md`](results/summary.md).

| | |
|---|---|
| ![VAN](results/fig_van_dimensionnement.png) | ![Mensuel](results/fig_valeur_mensuelle.png) |
| ![Profil de prix](results/fig_profil_prix.png) | |

## Méthode

1. **Données.** Production horaire PVGIS 5.3 (10 MWc, 30°, plein sud, 14 % de pertes) et prix marginal day-ahead Espagne (fichiers `marginalpdbc` d'OMIE). Tout est aligné en UTC et le changement d'heure est géré.
2. **Dispatch (Pyomo + HiGHS).** Programme linéaire sur l'année : équilibre au point de raccordement, dynamique du SOC (rendement aller-retour 88 %, SOC 5 à 95 %), limite d'injection, écrêtage possible, coût d'usure de 5 €/MWh déchargé, SOC final ≥ SOC initial. Si la charge depuis le réseau est autorisée, une variable binaire interdit charge et décharge simultanées (MILP).
3. **Prévision (XGBoost).** Les variables sont celles connues au moment de l'offre (avant 12 h la veille) : calendrier, prix décalés de 24 h ou plus, profil PV du jour. Le planning est optimisé sur les prix *prévus* puis réglé aux prix *réels*.
4. **Économie.** La batterie est jugée sur le revenu qu'elle *ajoute* au PV seul. Hypothèses : CAPEX 180 €/kWh + 80 €/kW, OPEX 1,5 %/an, 15 ans, taux d'actualisation 7 %, perte de capacité 2 %/an.
5. **Dimensionnement.** 5 puissances × 3 durées, VAN de chaque configuration.

## Limites (à lire)
- **Information parfaite** = borne haute. Le cas prévision est plus réaliste.
- **Validation croisée par mois** : la prévision d'un mois est faite par un modèle entraîné sur les 11 autres. Cela donne un an complet hors échantillon, mais le modèle « connaît » un peu la saisonnalité de l'année. Avec plusieurs années de données, il faudrait un entraînement glissant.
- Le profil PV réel est utilisé comme prévision solaire (prévision météo parfaite).
- Day-ahead seul : pas de services système (aFRR/FCR), pas d'intraday, pas de tarifs réseau. Ce sont des pistes de v2.
- Le site est en Andalousie pour rester cohérent avec les prix OMIE. Le site (ex. Tanger) se change dans `config.py`, mais le marché électrique marocain n'est pas un marché spot.

## Lancer le projet

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
python scripts/run_analysis.py          # télécharge les données (une fois), calcule, génère results/
streamlit run app.py                    # application interactive
pytest -q                               # tests du modèle
```
`--offline` utilise des données synthétiques (sans Internet).

## Structure
```
src/pvbess/
  config.py     hypothèses (site, PV, réseau, batterie, économie)
  data.py       PVGIS + OMIE, cache local, repli synthétique
  model.py      modèle Pyomo de dispatch
  forecast.py   prévision XGBoost des prix J+1
  economics.py  VAN, TRI, LCOS, temps de retour
  analysis.py   cas de base, comparaison, balayage de dimensionnement
scripts/run_analysis.py   étude complète → results/
app.py                    tableau de bord Streamlit
tests/                    tests unitaires (bilan d'énergie, bornes SOC, finance)
```

**Outils :** Python · Pyomo · HiGHS · XGBoost · pandas · Plotly · Streamlit · PVGIS · OMIE
