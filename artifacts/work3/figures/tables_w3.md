| Change | Accuracy drop (pp), min-max over 6 domains | Labels changed (%) |
|---|---|---|
| truck to car (P1/P2) | -0.6 to 0.4 | 1 to 4 |
| S1 pedestrian-truck | 0.7 to 11.4 | 2 to 17 |
| S2 light-sign | 15.1 to 32.3 | 20 to 38 |
| S3 car-truck | 39.2 to 74.2 | 52 to 78 |

| Policy | no change acc. | S1 (pedestrian-truck) acc. | S2 (light-sign) acc. | Uploads (S2) |
|---|---|---|---|---|
| never adapt | 72.7 | 60.6 | 53.1 | 0 |
| standard FL | 73.9 | 58.8 | 57.2 | 52738 |
| always retrain | 71.4 | 65.7 | 67.1 | 52738 |
| Flash | 71.5 | 64.7 | 67.0 | 52738 |
| on FedAlert alarms | 71.6 | 63.3 | 63.5 | 3873 |
| on context alarms | 71.7 | 63.3 | 63.1 | 1610 |
| on RSU alarms | 72.7 | 63.8 | 63.0 | 1000 |
| oracle | - | 63.6 | 63.4 | 1010 |

P3 frozen verdict: ADAPTS, BUT FALSE ADAPTATION COSTS: D1c-triggered beats never adapting at S2 but loses more than the margin when nothing changes
