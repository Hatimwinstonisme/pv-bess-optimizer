# Résultats : PV 10 MWc + BESS, Andalousie (proche détroit), 2023

Sources : PV = PVGIS 5.3 (JRC) ; prix = OMIE day-ahead Espagne

## Marché
- Prix moyen : 87.1 €/MWh ; heures à prix ≤ 0 : 108
- Prix capté par le PV seul : 70.4 €/MWh

## Cas de base : batterie 5 MW / 10 MWh, limite réseau 7 MW
| | Information parfaite | Prévision XGBoost |
|---|---|---|
| Revenu PV seul (€/an) | 1 146 204 | 1 146 204 |
| Revenu PV + BESS (€/an) | 1 324 480 | 1 293 444 |
| Revenu ajouté par la batterie (€/an) | 178 275 | 147 240 |
| Cycles équivalents / an | 299 | 304 |
| Écrêtage évité (MWh) | 563 | 675 |
| CAPEX batterie (€) | 2 200 000 | 2 200 000 |
| VAN batterie (€) | -1 049 978 | -1 302 507 |
| TRI | -2.3% | -5.2% |
| LCOS (€/MWh) | 103 | 101 |
| CAPEX d'équilibre (VAN = 0), €/kWh tout compris | 128 | 105 |

CAPEX supposé : 220 €/kWh tout compris.

La prévision capte **83%** de la valeur obtenue avec une information parfaite.
Prévision des prix : MAE 19.7 €/MWh (XGBoost) contre 20.6 €/MWh (naïf « même heure J-1 »).

## Dimensionnement (information parfaite)
Meilleure VAN : **1 MW × 1 h** → VAN -95 570 €, TRI 0.1%.

Temps de calcul : 54 s
